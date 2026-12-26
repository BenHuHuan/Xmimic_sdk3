"""SDK-A TO 30k state; exact exported policy sensor/action/history contract."""
from pathlib import Path
import json,os,sys,numpy as np,onnxruntime as ort
import yaml
from scipy.spatial.transform import Rotation
from FSM.fsm_base import FSMState,FSMStateName
from common.control_timing import TickDecimator
from common.fsm_transition import JointWarmStartBlender, latch_handoff_state
from common.torque_limiter import clamp_pd_target_by_torque

DEFAULT_NUM_REF_FRAMES = 6574


def detect_onnx_num_ref_frames(onnx_path, meta=None, default=DEFAULT_NUM_REF_FRAMES):
    """Detect embedded reference timeline length from ONNX initializers or manifest."""
    path = Path(onnx_path)
    if path.is_file():
        try:
            import onnx

            model = onnx.load(str(path), load_external_data=False)
            for tensor in model.graph.initializer:
                if tensor.name == 'reference_q' and len(tensor.dims) >= 2 and int(tensor.dims[0]) > 0:
                    return int(tensor.dims[0])
            for tensor in model.graph.initializer:
                if len(tensor.dims) == 2 and int(tensor.dims[1]) == 29 and int(tensor.dims[0]) >= 100:
                    return int(tensor.dims[0])
            for node in model.graph.node:
                if node.op_type == 'Constant':
                    for attr in node.attribute:
                        if (
                            attr.name == 'value'
                            and len(attr.t.dims) == 2
                            and int(attr.t.dims[1]) == 29
                            and int(attr.t.dims[0]) >= 100
                        ):
                            return int(attr.t.dims[0])
        except Exception:
            pass
    if isinstance(meta, dict):
        candidates = (
            meta.get('reference_frames'),
            meta.get('num_ref_frames'),
            (meta.get('reference_prefix') or {}).get('total_frames') if isinstance(meta.get('reference_prefix'), dict) else None,
            (meta.get('model') or {}).get('reference_frames') if isinstance(meta.get('model'), dict) else None,
            (meta.get('reference') or {}).get('num_frames') if isinstance(meta.get('reference'), dict) else None,
        )
        for val in candidates:
            if isinstance(val, (int, np.integer)) and int(val) > 0:
                return int(val)
    return int(default)


class FSMStateSDKA(FSMState):
    def __init__(self,robot_data):
        super().__init__(robot_data)
        root=Path(__file__).resolve().parent
        if str(root) not in sys.path:sys.path.insert(0,str(root))
        self.meta=json.loads((root/'manifest.json').read_text())
        self.contract=json.loads((root/'deploy.json').read_text())
        self.kp=np.asarray(self.contract['kp'],dtype=np.float64)
        self.kd=np.asarray(self.contract['kd'],dtype=np.float64)
        self.effort=np.asarray(self.contract['effort'],dtype=np.float64)
        if any(x.shape!=(29,) or not np.isfinite(x).all() for x in (self.kp,self.kd,self.effort)) or np.any(self.kp<=0) or np.any(self.kd<0) or np.any(self.effort<=0):
            raise ValueError('Invalid 29-DOF kp/kd/effort in SDK-A deploy.json')
        config_path=getattr(robot_data,'config_file_','')
        cfg=yaml.safe_load(Path(config_path).read_text()) if config_path else {}
        self.hardware=cfg.get('sdk_a_hardware',False)
        self.settings=dict(cfg.get('sdk_a',{}))
        self.require_fix_from_scalebfm=bool(self.settings.get('require_fix_from_scalebfm',True))
        self.last_block_reason=''
        self._wrote_pelvis_imu=False
        self._prev_state=None
        default_ws=0.35 if self.hardware else 0.0
        default_upper_ws=0.80 if self.hardware else 0.0
        self.entry_warm_start_s=float(self.settings.get('entry_warm_start_s',default_ws))
        self.entry_upper_warm_start_s=float(self.settings.get('entry_upper_warm_start_s',max(self.entry_warm_start_s,default_upper_ws)))
        self._warm_blender=JointWarmStartBlender(motor_num=29,leg_count=12)
        self.ref_name=self.settings.get('ref_name','STAND')
        self.torque_limit_enabled=bool(self.settings.get('torque_limit_enabled',True))
        self.torque_limit_scale=float(self.settings.get('torque_limit_scale',1.0))
        _tl_env=os.environ.get('XMIGCS_TORQUE_LIMIT_SCALE')
        if _tl_env is not None and _tl_env.strip()!='':
            self.torque_limit_enabled=True
            self.torque_limit_scale=float(_tl_env.strip())
        if not np.isfinite(self.torque_limit_scale) or self.torque_limit_scale<=0.0 or (self.hardware and self.torque_limit_scale>1.0):
            raise ValueError(f'Invalid sdk_a.torque_limit_scale={self.torque_limit_scale}')
        self.torque_limits=self.effort*self.torque_limit_scale
        self.torque_limit_telemetry=None
        self.action_filter_enabled=bool(self.settings.get('action_filter_enabled',False))
        self.action_filter_alpha=float(self.settings.get('action_filter_alpha',0.35))
        if not np.isfinite(self.action_filter_alpha) or not (0.0<self.action_filter_alpha<=1.0):
            raise ValueError(f'Invalid sdk_a.action_filter_alpha={self.action_filter_alpha}; expected (0, 1]')
        self.policy_dt=float(self.contract.get('policy_dt',0.02))
        control_dt=getattr(robot_data,'control_dt_',None)
        if control_dt is None:
            control_dt=float(cfg.get('dt',0.01))
        else:
            control_dt=float(control_dt)
        decimation_cfg=self.settings.get('decimation')
        if decimation_cfg is None:
            ratio=self.policy_dt/control_dt
            decimation=max(1,int(round(ratio)))
        else:
            decimation=int(decimation_cfg)
        if not np.isclose(decimation*control_dt,self.policy_dt,rtol=1e-9,atol=1e-12):
            raise ValueError(f'SDK-A requires {1.0/self.policy_dt:g}Hz inference: decimation={decimation} * control_dt={control_dt} != {self.policy_dt}')
        self.control_dt=control_dt
        self.decimation=decimation
        self._inference_clock=TickDecimator(self.decimation,self.control_dt,getattr(robot_data,'control_dt_',None))
        self.unclamped_target=np.asarray(self.contract['offset'],dtype=np.float64).copy()
        self._filtered_target=self.unclamped_target.copy()
        self.output_raw=np.zeros(29,dtype=np.float32)
        self.target=self.unclamped_target.astype(np.float32)
        if self.hardware and self.settings.get('imu_input_frame') != 'sdk_body_euler' and not self.settings.get('imu_mount_verified',False):
            raise ValueError('Set the measured IMU-to-pelvis mounting quaternion and verify it before hardware deployment')
        opt=ort.SessionOptions();opt.intra_op_num_threads=1;opt.inter_op_num_threads=1
        self.onnx_path=root/'policy.onnx'
        self.num_ref_frames=detect_onnx_num_ref_frames(self.onnx_path,self.meta)
        self._default_ref_stand=min(int(self.settings.get('ref_start',184)),self.num_ref_frames-1)
        self.session=ort.InferenceSession(str(self.onnx_path),opt,providers=['CPUExecutionProvider'])
        def _resolve_bundle(path_val):
            if not path_val:
                return None
            p=Path(path_val)
            if p.is_absolute() or p.exists():
                return str(p)
            for base in (root,root.parents[1],root.parents[2],root.parents[3]):
                cand=base/p
                if cand.exists():
                    return str(cand)
            return str(p)
        bplus_dir=_resolve_bundle(self.settings.get('bplus_bundle') or os.environ.get('XROBOT_BPLUS_BUNDLE'))
        bridge_dir=_resolve_bundle(self.settings.get('ground_bridge_bundle') or os.environ.get('XROBOT_GROUND_BRIDGE_BUNDLE'))
        safefall_v2_dir=_resolve_bundle(self.settings.get('safefall_v2_bundle') or os.environ.get('XROBOT_SAFEFALL_V2_BUNDLE'))
        safefall_dir=_resolve_bundle(self.settings.get('safefall_bundle') or os.environ.get('XROBOT_SAFEFALL_BUNDLE'))
        if safefall_dir and (bplus_dir or bridge_dir or safefall_v2_dir):
            raise ValueError('Choose standalone SafeFall or the B_PLUS/GroundBridge stack')
        if bridge_dir and not bplus_dir:
            raise ValueError('GroundBridge requires B_PLUS protection bundle')
        if safefall_v2_dir and not bplus_dir:
            raise ValueError('safefall_v2_bundle requires B_PLUS protection bundle')
        self.protection=None
        self.protection_telemetry=None
        self.standalone_safefall=bool(safefall_dir)
        self.is_v2_protection=False
        self.active_kp=self.kp.copy()
        self.active_kd=self.kd.copy()
        if safefall_dir:
            if not cfg.get('sim',False):
                raise ValueError('Standalone SafeFall currently requires the Xrobot3 simulation configuration')
            manifest = json.loads((Path(safefall_dir) / 'manifest.json').read_text())
            if 'protection_schedule' in manifest:
                from safefall_scheduled_runtime import SafeFallRuntime
            else:
                from safefall_runtime import SafeFallRuntime
            self.protection=SafeFallRuntime(safefall_dir,self.contract,self.meta['checkpoint_sha256'],
                allow_diagnostic=bool(self.settings.get('safefall_allow_diagnostic',False)))
        elif bplus_dir and safefall_v2_dir:
            from protection_runtime_v2 import ProtectionStackV2Runtime
            clamp_ankles=bool(self.settings.get('clamp_parallel_ankles',self.hardware))
            ramp_steps=int(self.settings.get('handoff_ramp_steps',os.environ.get('XROBOT_HANDOFF_RAMP_STEPS',6)))
            self.protection=ProtectionStackV2Runtime(
                bplus_bundle=bplus_dir,
                safefall_v2_bundle=safefall_v2_dir,
                sdk_contract=self.contract,
                ground_bridge_bundle=bridge_dir,
                handoff_ramp_steps=ramp_steps,
                clamp_parallel_ankles=clamp_ankles,
            )
            self.is_v2_protection=True
            br_desc=(f"{Path(bridge_dir).name} (dec={self.protection.bridge.clock.decision}, trans={self.protection.bridge.clock.transition})"
                     if self.protection.bridge is not None else "disabled")
            print(f"[SDK-A] 4-component V2.2 Soft-PD protection stack ready: B_PLUS={Path(bplus_dir).name} | SafeFallV2={Path(safefall_v2_dir).name} (ramp={ramp_steps}) | GroundBridge={br_desc}",flush=True)
        elif bplus_dir:
            from protection_runtime import ProtectionStackRuntime
            clamp_ankles=bool(self.settings.get('clamp_parallel_ankles',self.hardware))
            self.protection=ProtectionStackRuntime(
                self.contract,
                bplus_bundle=bplus_dir,
                ground_bridge_bundle=bridge_dir,
                clamp_parallel_ankles=clamp_ankles,
            )
            br_desc=(f"{Path(bridge_dir).name} (dec={self.protection.bridge.clock.decision}, trans={self.protection.bridge.clock.transition})"
                     if self.protection.bridge is not None else "disabled")
            print(f"[SDK-A] 4-component protection stack ready: B_PLUS={Path(bplus_dir).name} | GroundBridge={br_desc}",flush=True)
        self.on_enter()
    def set_action_filter(self,enabled=None,alpha=None):
        if alpha is not None:
            alpha=float(alpha)
            if not np.isfinite(alpha) or not (0.0<alpha<=1.0):
                raise ValueError('Filter alpha must satisfy 0 < alpha <= 1.0')
            self.action_filter_alpha=alpha
            if alpha>=1.0 and enabled is None:
                enabled=False
        if enabled is None:
            self.action_filter_enabled=not self.action_filter_enabled
        else:
            self.action_filter_enabled=bool(enabled)
        self.settings['action_filter_enabled']=self.action_filter_enabled
        self.settings['action_filter_alpha']=self.action_filter_alpha
        return self.action_filter_enabled,self.action_filter_alpha
    def action_filter_cutoff_hz(self):
        if not self.action_filter_enabled or self.action_filter_alpha>=1.0:
            return None
        tau=self.control_dt*(1.0-self.action_filter_alpha)/self.action_filter_alpha
        return float(1.0/(2.0*np.pi*max(tau,1e-9)))
    def ref_presets(self):
        n = int(self.num_ref_frames)
        prefix = 0
        ref_prefix_meta = self.meta.get('reference_prefix') if isinstance(self.meta, dict) else None
        if isinstance(ref_prefix_meta, dict):
            if isinstance(ref_prefix_meta.get('prefix_frames'), (int, np.integer)):
                prefix = max(0, int(ref_prefix_meta['prefix_frames']))
            elif isinstance(ref_prefix_meta.get('hold_frames'), (int, np.integer)) or isinstance(ref_prefix_meta.get('transition_frames'), (int, np.integer)):
                prefix = max(0, int(ref_prefix_meta.get('hold_frames', 0)) + int(ref_prefix_meta.get('transition_frames', 0)))
        elif n > DEFAULT_NUM_REF_FRAMES:
            prefix = n - DEFAULT_NUM_REF_FRAMES
        stand_idx = min(max(0, int(self._default_ref_stand)), n - 1)
        dance_start = min(prefix + 250, n - 1)
        dance_end = min(prefix + 430, n - 1)
        return {
            'STAND': (stand_idx, stand_idx, 'STAND'),
            'DANCE': (dance_start, dance_end, 'DANCE'),
            'FULL': (0, n - 1, 'FULL'),
        }
    def set_reference_window(self,start,end,name=None):
        start=int(start);end=int(end)
        if start<0 or end<start or end>=self.num_ref_frames:
            raise ValueError(f'Reference frame range must satisfy 0 <= start <= end < {self.num_ref_frames}')
        self.settings['ref_start']=start;self.settings['ref_end']=end
        self.ref_name=name or f'{start}..{end}'
        self.counter=0
    def set_reference_preset(self,preset_name):
        key=str(preset_name).strip().upper()
        presets=self.ref_presets()
        if key not in presets:
            raise ValueError(f'Unknown reference preset {preset_name!r}; expected one of {tuple(presets)}')
        start,end,label=presets[key]
        self.set_reference_window(start,end,label)
        return start,end,label
    def prepare_transition(self,prev_state,flag=None):
        self._prev_state=prev_state
    def on_enter(self):
        self._inference_clock.reset()
        self.history=np.zeros((1,884),np.float32);self.raw=np.zeros((1,29),np.float32);self.reset=True
        self.counter=0;self.phase=int(self.settings.get('reference_phase_offset',0));self.running=self.hardware;self.heading=np.array([[1,0,0,0]],np.float32);self.weights=np.array([1.,0.])
        ref_start=int(self.settings.get('ref_start',184))
        ref_end=int(self.settings.get('ref_end',184))
        if ref_start<0 or ref_end<ref_start or ref_end>=self.num_ref_frames:
            raise ValueError(f'Configured reference window {ref_start}..{ref_end} exceeds loaded policy length {self.num_ref_frames}')
        span=ref_end-ref_start+1
        if not 0<=self.phase<span:raise ValueError('reference_phase_offset outside selected reference window')
        self.last_reference_index=-1
        start_q,start_kp,start_kd,from_passive=latch_handoff_state(
            self.robot_data_,self._prev_state,self.kp,self.kd,motor_num=29,
        )
        qa=self.robot_data_.q_a_s_[6:]
        init_pose=np.asarray(start_q if np.any(start_q) else (qa if np.any(qa) else self.contract['offset']),dtype=np.float64).copy()
        self.unclamped_target=np.asarray(self.contract['offset'],dtype=np.float64).copy()
        self._filtered_target=init_pose.copy()
        self.output_raw=np.zeros(29,dtype=np.float32)
        self.target=init_pose.astype(np.float32)
        leg_ws=0.0 if self.standalone_safefall else self.entry_warm_start_s
        up_ws=0.0 if self.standalone_safefall else self.entry_upper_warm_start_s
        if leg_ws>0.0 or up_ws>0.0 or (from_passive and not self.standalone_safefall):
            self._warm_blender.reset(
                init_pose,start_kp,start_kd,
                leg_duration_s=leg_ws,
                upper_duration_s=up_ws,
                gain_duration_s=(0.35 if from_passive else None),
                upper_max_vel_rad_s=(1.0 if up_ws>0.0 else None),
                upper_max_duration_s=1.8,
            )
            self.active_kp=start_kp.copy();self.active_kd=start_kd.copy()
        else:
            self._warm_blender.active=False
            self.active_kp=self.kp.copy();self.active_kd=self.kd.copy()
        self.robot_data_.joint_kp_s_[:]=self.active_kp;self.robot_data_.joint_kd_s_[:]=self.active_kd
        self.torque_limit_telemetry=None
        self._wrote_pelvis_imu=False
        if self.protection is not None:
            if self.standalone_safefall:self.protection.reset(previous_request=init_pose)
            else:self.protection.reset()
            self.protection_telemetry=dict(self.protection.last_telemetry)
    def run(self,flag):
        d=self.robot_data_
        if self._inference_clock.step():
            if self.hardware:
                if bool(getattr(d,'external_pelvis_imu_override',False)) and hasattr(d,'sdk_a_pelvis_quat'):
                    # External HIL/sim harness owns sdk_a_pelvis_quat/sdk_a_gyro; do not overwrite or delete.
                    pelvis=Rotation.from_quat(d.sdk_a_pelvis_quat,scalar_first=True)
                else:
                    if self.settings.get('imu_input_frame') == 'sdk_body_euler':
                        if self.settings.get('prefer_imu_quat',False) and hasattr(d,'sdk_a_imu_quat') and np.isfinite(d.sdk_a_imu_quat).all() and np.linalg.norm(d.sdk_a_imu_quat)>0.9:
                            pelvis=Rotation.from_quat(d.sdk_a_imu_quat,scalar_first=True)
                        else:
                            # Match upstream walk_amp exactly: roll, pitch, yaw; body-frame gyro.
                            pelvis=Rotation.from_euler('xyz',d.imu_data_[[2,1,0]])
                        d.sdk_a_gyro=np.array(d.imu_data_[3:6],copy=True)
                        d.sdk_a_acc=np.array(d.imu_data_[6:9],copy=True)
                    else:
                        mount=Rotation.from_quat(self.settings['imu_mount_quat_wxyz'],scalar_first=True)
                        pelvis=Rotation.from_quat(d.sdk_a_imu_quat,scalar_first=True)*mount.inv()
                        d.sdk_a_gyro=mount.apply(d.imu_data_[3:6])
                        d.sdk_a_acc=mount.apply(d.imu_data_[6:9])
                    d.sdk_a_pelvis_quat=pelvis.as_quat(scalar_first=True)
                    self._wrote_pelvis_imu=True
                if self.reset:
                    yaw=pelvis.as_euler('xyz')[2]
                    self.heading=Rotation.from_euler('z',yaw).as_quat(scalar_first=True)[None].astype(np.float32)
            sensors=np.r_[d.q_a_s_[6:],d.q_dot_a_s_[6:],d.sdk_a_pelvis_quat,d.sdk_a_gyro][None].astype(np.float32)
            ref_start=int(self.settings.get('ref_start',184))
            ref_end=int(self.settings.get('ref_end',184))
            ref_span=max(1,ref_end-ref_start+1)
            ref_idx=ref_start+((self.phase+self.counter)%ref_span)
            self.last_reference_index=ref_idx
            prev_executed_raw=self.raw[0].copy()
            feed=dict(sensors=sensors,history=self.history,previous_action=self.raw,
              reference_index=np.array([ref_idx],np.int64),heading=self.heading,reset=np.array([[self.reset]],bool))
            target,raw,hist,weights=self.session.run(None,feed)
            if not all(np.isfinite(x).all() for x in (target,raw,hist,weights)):raise RuntimeError('SDK-A nonfinite output')
            if self.protection is not None and self.running:
                pelvis_acc=np.asarray(getattr(d,'sdk_a_acc',np.array([0.,0.,9.81],np.float32)),dtype=np.float32)
                if self.is_v2_protection:
                    exec_target,exec_raw,act_kp,act_kd,tele=self.protection.step(
                        sensors_65=sensors[0],
                        pelvis_acc_3=pelvis_acc,
                        sdk_target_29=target[0],
                        sdk_raw_29=raw[0],
                        sdk_history_884=hist[0],
                        previous_executed_raw_29=prev_executed_raw,
                    )
                    self.active_kp=np.asarray(act_kp,dtype=np.float64)
                    self.active_kd=np.asarray(act_kd,dtype=np.float64)
                else:
                    exec_target,exec_raw,tele=self.protection.step(
                        sensors_65=sensors[0],
                        pelvis_acc_3=pelvis_acc,
                        sdk_target_29=target[0],
                        sdk_raw_29=raw[0],
                        sdk_history_884=hist[0],
                        previous_executed_raw_29=None if self.standalone_safefall else prev_executed_raw,
                    )
                    self.active_kp=self.kp.copy()
                    self.active_kd=self.kd.copy()
                target=exec_target[None]
                raw=exec_raw[None]
                self.protection_telemetry=tele
                if self.standalone_safefall:
                    self.protection_telemetry['host_action_filter_enabled']=self.action_filter_enabled
                    self.protection_telemetry['host_torque_limit_enabled']=self.torque_limit_enabled
            else:
                self.active_kp=self.kp.copy()
                self.active_kd=self.kd.copy()
            self.unclamped_target=np.asarray(target[0],dtype=np.float64).copy()
            self.weights=weights[0]
            self.output_raw=raw[0].copy()
            # Keep raw/history before actuator filtering and torque saturation to match training IdealPdActuator.
            if self.running:
                self.counter+=1;self.reset=False;self.history=hist;self.raw=raw
        if self.action_filter_enabled and self.action_filter_alpha<1.0:
            self._filtered_target+=self.action_filter_alpha*(self.unclamped_target-self._filtered_target)
            desired_target=self._filtered_target.copy()
        else:
            self._filtered_target[:]=self.unclamped_target
            desired_target=self.unclamped_target
        cmd_kp=self.active_kp
        cmd_kd=self.active_kd
        if self._warm_blender.active:
            desired_target,cmd_kp,cmd_kd=self._warm_blender.step(
                desired_target,self.active_kp,self.active_kd,float(self.control_dt),
            )
        if self.standalone_safefall:
            self.protection.record_request(desired_target)
            if self.running and self.action_filter_enabled:
                self.raw=((desired_target-np.asarray(self.contract['offset']))/np.asarray(self.contract['scale']))[None].astype(np.float32)
        if self.torque_limit_enabled:
            exec_q_d,_,tau_raw,tau_clip,clipped_mask=clamp_pd_target_by_torque(
                q_d=desired_target,
                q_a=d.q_a_s_[6:],
                q_dot_a=d.q_dot_a_s_[6:],
                kp=cmd_kp,
                kd=cmd_kd,
                effort_limit=self.torque_limits,
            )
            self.torque_limit_telemetry=dict(
                enabled=True,
                scale=self.torque_limit_scale,
                clipped_joints=int(clipped_mask.sum()),
                max_raw_effort_ratio=float(np.max(np.abs(tau_raw)/self.torque_limits)),
                max_cmd_effort_ratio=float(np.max(np.abs(tau_clip)/self.torque_limits)),
            )
        else:
            exec_q_d=desired_target
            self.torque_limit_telemetry=dict(enabled=False,scale=self.torque_limit_scale,clipped_joints=0)
        d.q_d_s_[6:]=exec_q_d;d.q_dot_d_s_.fill(0);d.tau_d_s_.fill(0)
        d.joint_kp_s_[:]=cmd_kp;d.joint_kd_s_[:]=cmd_kd
        self.target=np.asarray(exec_q_d,dtype=np.float32)
    def can_enter_from(self,current_state,_flag=None):
        if self.require_fix_from_scalebfm and current_state==FSMStateName.SCALEBFM:
            self.last_block_reason='SDK-A cannot transition directly from SCALEBFM (kp/stance mismatch); transition to FIX first'
            return False
        self.last_block_reason=''
        return True
    def on_exit(self):
        self._prev_state=None
        if self._wrote_pelvis_imu and not bool(getattr(self.robot_data_,'external_pelvis_imu_override',False)):
            for attr in ('sdk_a_pelvis_quat','sdk_a_gyro','sdk_a_acc'):
                if hasattr(self.robot_data_,attr):
                    delattr(self.robot_data_,attr)
        self._wrote_pelvis_imu=False
    def check_transition(self,flag):
        return {'gotoMULTIAMP':FSMStateName.MULTIAMP,'gotoDEXAMP':FSMStateName.DEXAMP,'gotoDEXDELTA':FSMStateName.DEXDELTA,'gotoSCALEBFM':FSMStateName.SCALEBFM,'gotoFIX':FSMStateName.FIX,'gotoSTOP':FSMStateName.STOP,'gotoZERO':FSMStateName.ZERO,'gotoPASSIVE':FSMStateName.PASSIVE}.get(flag.fsm_state_command,FSMStateName.SDK_A)
