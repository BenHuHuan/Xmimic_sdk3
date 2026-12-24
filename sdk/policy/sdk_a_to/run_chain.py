"""xMIGCS dex3 SDK-A FSM -> FastDDS -> Dknt0/xmujoco. Separate OS processes.

Uses xmigcs_dex3 motor serialization and xmujoco RobotSimulator command handling,
PVD and status serialization. The adapter aligns embodiment, sensors and actor rate.
No simulator state enters the controller except official joint/IMU messages.
"""
from pathlib import Path
import argparse, json, os, sys, time, threading, queue, subprocess
import numpy as np
import itertools
from collections import deque

HERE=Path(__file__).resolve().parent;ROOT=HERE.parent
DEPLOY=HERE.parents[1];PROJECT=DEPLOY.parent;XSIM=PROJECT/'xmujoco/scripts'
sys.path[:0]=[str(DEPLOY),str(XSIM),str(HERE)]

def stamp(msg):return msg.header.stamp.sec+msg.header.stamp.nanosec*1e-9
def qmul(a,b):
    w,x,y,z=a;v,i,j,k=b
    return np.array([w*v-x*i-y*j-z*k,w*i+x*v+y*k-z*j,w*j-x*k+y*v+z*i,w*k+x*j-y*i+z*v])
def qrot(q):
    w,x,y,z=map(float,q);n=np.sqrt(w*w+x*x+y*y+z*z)
    if n>1e-12:w,x,y,z=w/n,x/n,y/n,z/n
    else:w,x,y,z=1.,0.,0.,0.
    xx,yy,zz=x*x,y*y,z*z;xy,xz,yz=x*y,x*z,y*z;wx,wy,wz=w*x,w*y,w*z
    return np.array([[1-2*(yy+zz),2*(xy-wz),2*(xz+wy)],[2*(xy+wz),1-2*(xx+zz),2*(yz-wx)],[2*(xz-wy),2*(yz+wx),1-2*(xx+yy)]],dtype=np.float64)
def spin(node):
    import rclpy
    while rclpy.ok():rclpy.spin_once(node,timeout_sec=.01)

def controller(args):
    import rclpy, onnxruntime as ort
    from rclpy.node import Node
    from std_msgs.msg import String
    from common.robot_interface import RobotInterfaceImpl
    from common.robot_data import RobotData
    from common.joystick import ControlFlag
    from FSM.fsm_base import FSMStateName
    meta=json.loads((HERE/'manifest.json').read_text());meta.update(contract=str(HERE/'deploy.json'),scene=str(PROJECT/meta['scene']));contract=json.loads(Path(meta['contract']).read_text())
    rclpy.init();node=Node('tiangong_sdk_a_controller')
    data=RobotData();data.control_dt_=0.02;interface=RobotInterfaceImpl(data,str(DEPLOY/'local_setup/sim_workspace/config/sdk_a.yaml'))
    interface.init(node);assert interface.sim;interface.current_state=FSMStateName.SDK_A
    from FSM.robot_fsm import get_robot_fsm
    fsm=get_robot_fsm(data,{"sdk_a_only":True});skill=fsm.state_objects[FSMStateName.SDK_A]
    data.joint_kp_p_[:]=contract['kp'];data.joint_kd_p_[:]=contract['kd']
    mount=np.array(meta['imu_mount_quat']);inverse=mount*[1,-1,-1,-1];R=qrot(mount)
    pub=node.create_publisher(String,'/sdk_a/telemetry',10)
    state={'case':None,'counter':0,'reset':True,'history':np.zeros((1,884),np.float32),'raw':np.zeros((1,29),np.float32)}
    def case_callback(msg):
        obj=json.loads(msg.data)
        if state['case'] is None or obj['id']!=state['case']['id'] or obj['running']!=state['case']['running']:
            state.update(case=obj,counter=0,reset=True,history=np.zeros((1,884),np.float32),raw=np.zeros((1,29),np.float32))
    node.create_subscription(String,'/sdk_a/case',case_callback,10)
    last_time=None
    def tick():
        nonlocal last_time
        case=state['case']
        if case is None:return
        queues=[interface.queue_leg_motor_state,interface.queue_waist_motor_state,interface.queue_arm_motor_state,interface.queue_imu_xsens]
        try:msgs=[q.peek() for q in queues]
        except queue.Empty:return
        now=time.time();ages=[now-stamp(m) for m in msgs]
        if max(ages)>.1:return
        interface.update_robot_state()
        np.copyto(data.q_a_s_,data.q_a_p_);np.copyto(data.q_dot_a_s_,data.q_dot_a_p_)
        imu=msgs[-1]
        raw_quat=np.array([imu.orientation.w,imu.orientation.x,imu.orientation.y,imu.orientation.z])
        pelvis=qmul(raw_quat,inverse);pelvis/=np.linalg.norm(pelvis)
        gyro=R@np.array([imu.angular_velocity.x,imu.angular_velocity.y,imu.angular_velocity.z])
        acc=R@np.array([imu.linear_acceleration.x,imu.linear_acceleration.y,imu.linear_acceleration.z])
        if state['reset']:skill.on_enter()
        skill.phase=case['phase'];skill.running=case['running']
        data.sdk_a_pelvis_quat=pelvis;data.sdk_a_gyro=gyro;data.sdk_a_acc=acc
        frame=case['phase']+state['counter']
        sim_flag=ControlFlag();sim_flag.fsm_state_command='gotoSDK_A'
        fsm.run_fsm(sim_flag)
        target=skill.target[None];raw=skill.output_raw[None];hist=skill.history;weights=skill.weights[None]
        interface.send_motor_commands(ControlFlag())
        dt=None if last_time is None else time.monotonic()-last_time;last_time=time.monotonic()
        obj=dict(id=case['id'],running=case['running'],counter=state['counter'],phase=frame,
            wall_time=now,weights=weights[0].tolist(),target=target[0].tolist(),raw=raw[0].tolist(),
            sensor_age_s=max(ages),sensor_group_skew_s=max(map(stamp,msgs))-min(map(stamp,msgs)),policy_interval_s=dt)
        if getattr(skill,'protection_telemetry',None) is not None:
            obj['protection']=skill.protection_telemetry
        pub.publish(String(data=json.dumps(obj)))
        if case['running']:
            state.update(counter=state['counter']+1,reset=False,history=hist,raw=raw)
    node.create_timer(.02,tick)
    print('xMIGCS SDK_A FSM ready; SDK-A TO ONNX; serial simulation ankles; 50 Hz',flush=True)
    try:rclpy.spin(node)
    finally:node.destroy_node();rclpy.shutdown()

def _load_cases(args):
    meta=json.loads((HERE/'manifest.json').read_text());meta.update(contract=str(HERE/'deploy.json'),scene=str(PROJECT/meta['scene']));contract=json.loads(Path(meta['contract']).read_text())
    protocol=json.loads((HERE/'protocol.json').read_text());fixtures=np.load(HERE/'fixtures.npz')
    cases=protocol['cases']
    if args.cases:cases=[c for c in cases if c['id'] in args.cases.split(',')]
    cases=[c for i,c in enumerate(cases) if i%args.workers==args.worker]
    if args.push_force is not None:
        if args.push_force <= 0: raise ValueError('Push force must be positive')
        cases=[dict(c, fixture_id=c['id'], force_N=args.push_force,
                    id=c['id'].replace(f"_{c['force_N']}_",f"_{args.push_force:g}_"))
               if c['kind']=='push' else c for c in cases]
    return meta,contract,fixtures,cases

def _make_record(t,began,qpos,qvel,tau,up,ground,penetration,tele,contract,case):
    return dict(t=t,wall=time.monotonic()-began,qpos=qpos.copy(),qvel=qvel.copy(),
        torque=tau.copy(),target=np.array(tele.get('target',contract['offset'])),
        weights=np.array(tele.get('weights',[np.nan,np.nan])),phase=tele.get('phase',case['phase']),
        height=float(qpos[2]),up=float(up),nonfoot_ground=bool(ground),
        penetration=float(penetration),sensor_age=tele.get('sensor_age_s',np.nan),
        group_skew=tele.get('sensor_group_skew_s',np.nan),policy_interval=tele.get('policy_interval_s') or np.nan,
        counter=tele.get('counter',-1),telemetry_age=time.time()-tele.get('wall_time',time.time()))

def _write_case_result(dest,case,records,nominal,began,sim_seconds,args,sim,plant,jitter_monitor,meta):
    trace={key:np.asarray([r[key] for r in records]) for key in records[0]}
    np.savez_compressed(dest/'trace.npz',**trace)
    result=summarize(case,trace,nominal)
    result.update(wall_seconds=time.monotonic()-began,sim_seconds=float(sim_seconds),pd_feedback=args.pd_feedback,
        compute=args.compute,command_message_counts=sim.group_count,controller_external_process=True,
        plant=plant,jitter=jitter_monitor.summary(),checkpoint_sha256=meta['checkpoint_sha256'])
    (dest/'result.json').write_text(json.dumps(result,indent=2))
    print(json.dumps(result),flush=True)

def _wait_controller_ready(sim,case,args):
    sim.last_raw_joint_commands.clear();sim.telemetry={};sim.group_count={g:0 for g in sim.group_count}
    with sim.joint_cmd_lock:
        while not sim.raw_joint_commands.empty():sim.raw_joint_commands.get_nowait()
    sim.capture_sensors();started=time.monotonic()
    while time.monotonic()-started<20:
        sim.signal(case,False);sim.publish();sim.set_motor_cmd()
        if (args.standard_sdk or sim.telemetry.get('id')==case['id']) and len(sim.last_raw_joint_commands)==29:
            sim.signal(case,True)
            return
        time.sleep(.02)
    raise RuntimeError('DDS startup incomplete: '+case['id'])

def _build_ros_sim_class(node,meta,contract,args):
    from std_msgs.msg import String
    from bodyctrl_msgs.msg import CmdMotorCtrl,MotorStatusMsg,Imu
    from simulator_view_asyn import RobotSimulator
    from common.body_id_map import BodyServoIdMap
    class _RosSim(RobotSimulator):
        def _init_ros(self):
            self.node=node;self.debug=False
            self.joint_names=contract['joint_names'];ids=BodyServoIdMap();ids.body_can_id_map_init()
            self.motor_id_to_joint={ids.get_id_by_index(i):name for i,name in enumerate(self.joint_names)}
            self.joint_to_motor_id={v:k for k,v in self.motor_id_to_joint.items()}
            self.indices={n:i for i,n in enumerate(self.joint_names)}
            self.leg_joint_names=self.joint_names[:12];self.waist_joint_names=self.joint_names[12:15];self.arm_joint_names=self.joint_names[15:]
            self.joint_cmd_lock=threading.Lock();self.sensor_data_lock=threading.Lock()
            self.raw_joint_commands=queue.Queue(maxsize=1024);self.last_raw_joint_commands={};self.joint_commands={}
            self.last_sensor_data=None;self.telemetry={};self.performance={};self.group_count={'leg':0,'waist':0,'arm':0}
            for group in ('leg','waist','arm'):
                setattr(self,group+'_status_pub',node.create_publisher(MotorStatusMsg,f'/{group}/status',10))
                def callback(msg,group=group):
                    self.group_count[group]+=1;self.joint_cmd_callback(msg)
                node.create_subscription(CmdMotorCtrl,f'/{group}/cmd_ctrl',callback,10)
            self.imu_status_pub=node.create_publisher(Imu,'/imu/status',10)
            node.create_subscription(String,'/sdk_a/telemetry',lambda m:setattr(self,'telemetry',json.loads(m.data)),10)
            node.create_subscription(String,'/sdk_a/performance',lambda m:setattr(self,'performance',json.loads(m.data)),10)
            self.fix_requests=queue.Queue()
            node.create_subscription(String,'/xrobot3/sim_fix',lambda m:self.fix_requests.put(m.data),10)
            self.case_pub=node.create_publisher(String,'/sdk_a/case',10)
            self.mount=np.array([1.,0.,0.,0.] if args.standard_sdk else meta['imu_mount_quat']);self.mount_R=qrot(self.mount)
            self.real_ankle=bool(getattr(args,'real_ankle',False))
            self._ankle_idx=(4,5,10,11)
            self._ankle_names=tuple(self.joint_names[i] for i in self._ankle_idx)
            self._ankle_sp=None
            if self.real_ankle:
                from common.parallel_ankle import FuncSPTrans, guard_ankle_diamond
                self._ankle_sp=FuncSPTrans()
                self._guard_ankle_diamond=guard_ankle_diamond
                print('[sim] Real parallel-ankle FuncSPTrans plant ENABLED (indices 4,5,10,11)',flush=True)
        def _serial_to_parallel_ankle(self,q_s,dq_s,tau_s):
            sp=self._ankle_sp
            q_g=self._guard_ankle_diamond(np.asarray(q_s,dtype=np.float64))
            dq_g=np.asarray(dq_s,dtype=np.float64)
            tau_g=np.asarray(tau_s,dtype=np.float64)
            sp.set_s_des(q_g,dq_g,tau_g)
            sp.calc_joint_pos_ref()
            ok,q_p,_,_=sp.get_p_des()
            if not ok:return q_g,dq_g,tau_g
            sp.set_p_est(q_p,np.zeros(4),np.zeros(4))
            sp.calcFK();sp.calcIK()
            sp.set_s_des(q_g,dq_g,tau_g)
            sp.calc_joint_pos_ref();sp.calc_joint_tor_des()
            ok,q_p,dq_p,tau_p=sp.get_p_des()
            if not ok:return q_g,dq_g,tau_g
            return np.asarray(q_p,dtype=np.float64),np.asarray(dq_p,dtype=np.float64),np.asarray(tau_p,dtype=np.float64)
        def _drain_raw_commands(self):
            with self.joint_cmd_lock:
                while not self.raw_joint_commands.empty():
                    cmd=self.raw_joint_commands.get()
                    jn=self.motor_id_to_joint[cmd.name]
                    self.last_raw_joint_commands[jn]={'pos':cmd.pos,'spd':cmd.spd,'tor':cmd.tor,'kp':cmd.kp,'kd':cmd.kd}
        def _pack_sensor_data(self,qpos,qvel,tau,pelvis_acc):
            self.cached_q=qpos[7:].copy();self.cached_v=qvel[6:].copy()
            q_pub=qpos[7:].astype(float).copy()
            v_pub=qvel[6:].astype(float).copy()
            t_pub=tau.astype(float).copy()
            if self.real_ankle and self._ankle_sp is not None:
                idx=list(self._ankle_idx)
                q_p,dq_p,tau_p=self._serial_to_parallel_ankle(q_pub[idx],v_pub[idx],t_pub[idx])
                q_pub[idx]=q_p;v_pub[idx]=dq_p;t_pub[idx]=tau_p
            self.last_sensor_data=dict(joint_positions=dict(zip(self.joint_names,q_pub)),
                joint_velocities=dict(zip(self.joint_names,v_pub)),
                joint_torques=dict(zip(self.joint_names,t_pub)),
                imu_orientation=qmul(qpos[3:7],self.mount),
                imu_angular_velocity=self.mount_R.T@qvel[3:6],imu_linear_acceleration=self.mount_R.T@pelvis_acc)
        def publish(self):
            for group in ('leg','waist','arm'):
                self._publish_joint_group(getattr(self,group+'_joint_names'),getattr(self,group+'_status_pub'),self.last_sensor_data)
            self._publish_imu_status(self.imu_status_pub,self.last_sensor_data)
        def signal(self,case,running):self.case_pub.publish(String(data=json.dumps(dict(id=case['id'],phase=case['phase'],running=running))))
    return _RosSim

def simulator(args):
    import rclpy
    from rclpy.node import Node
    from jitter_monitor import JitterMonitor
    meta,contract,fixtures,cases=_load_cases(args)
    args.output.mkdir(parents=True,exist_ok=True)
    rclpy.init();node=Node('tiangong_xsim_sdk_a')
    RosSim=_build_ros_sim_class(node,meta,contract,args)
    if args.physics=='raisim':
        _simulator_raisim(args,node,RosSim,meta,contract,fixtures,cases,JitterMonitor)
    else:
        _simulator_mujoco(args,node,RosSim,meta,contract,fixtures,cases,JitterMonitor)

def _simulator_raisim(args,node,RosSim,meta,contract,fixtures,cases,JitterMonitor):
    import rclpy
    from raisim_bridge import RaisimBridge
    dt=.002 if args.compute=='training' else .001
    substeps=round(.02/dt)
    default_qdes=np.asarray(contract['offset'],dtype=np.float64)
    display_scene=HERE/'scene_unitree_visual.xml' if (HERE/'scene_unitree_visual.xml').exists() else Path(meta['scene'])
    bridge=RaisimBridge(display_scene,contract,args.output,dt=dt,viewer=bool(args.viewer),renderer=args.raisim_renderer,project_root=PROJECT)
    class RaisimSimulator(RosSim):
        def __init__(self):
            self._init_ros()
            self.cached_q=np.zeros(29);self.cached_v=np.zeros(29)
            self._q_des=default_qdes.copy();self._dq_des=np.zeros(29)
            self._kp=np.zeros(29);self._kd=np.zeros(29);self._tau_ff=np.zeros(29)
        def set_motor_cmd(self):
            self._drain_raw_commands()
            for i,jn in enumerate(self.joint_names):
                c=self.last_raw_joint_commands.get(jn)
                if c is not None:
                    self._q_des[i]=float(c['pos']);self._dq_des[i]=float(c['spd'])
                    self._tau_ff[i]=float(c['tor']);self._kp[i]=float(c['kp']);self._kd[i]=float(c['kd'])
                else:
                    self._q_des[i]=float(default_qdes[i]);self._dq_des[i]=0.;self._tau_ff[i]=0.;self._kp[i]=0.;self._kd[i]=0.
            bridge.set_motor_targets(self._q_des,self._dq_des,self._kp,self._kd,self._tau_ff)
        def capture_sensors(self):
            self._pack_sensor_data(bridge.qpos,bridge.qvel,bridge.tau_meas,bridge.pelvis_acc)
    sim=RaisimSimulator()
    thread=threading.Thread(target=spin,args=(node,),daemon=True);thread.start()
    jitter_monitor=JitterMonitor(sim.joint_names,contract['effort'],dt=dt,policy_dt=.02,kp=contract.get('kp'))
    try:
        for case in cases:
            dest=args.output/case['id'];dest.mkdir(exist_ok=True)
            if (dest/'result.json').exists():continue
            fixture_id=case.get('fixture_id',case['id'])
            init_qpos=fixtures[fixture_id+'_qpos'];init_qvel=fixtures[fixture_id+'_qvel']
            bridge.reset(init_qpos,init_qvel)
            jitter_monitor.reset()
            _wait_controller_ready(sim,case,args)
            records=deque(maxlen=3000) if args.interactive else []
            began=time.monotonic();deadline=began;last_pub=began
            nominal=contract['root_pos'][2];seconds=args.seconds or case['seconds']
            push_vector=np.zeros(3)
            peak_forces=dict(head_N=0.0,hand_wrist_N=0.0,pelvis_N=0.0,torso_N=0.0,nonfoot_N=0.0)
            dds_min_kp_ratio=1.0
            owner_counts={}
            if case['kind']=='push':
                angle=np.deg2rad(case['angle_deg']);direction=np.array([np.cos(angle),np.sin(angle),0.])
            for step in (itertools.count() if args.interactive else range(round(seconds/dt))):
                if args.viewer and not bridge.is_running():break
                if args.interactive and bridge.poll_reset_request():
                    bridge.reset(init_qpos,init_qvel);jitter_monitor.reset()
                    sim.capture_sensors();sim.publish();deadline=time.monotonic()
                if args.interactive and bridge.is_paused():
                    now=time.monotonic()
                    if now-last_pub>=.01:
                        sim.capture_sensors();sim.publish();last_pub=now
                    while not sim.fix_requests.empty():
                        bridge.send_hang_command(sim.fix_requests.get_nowait())
                    bridge.update_hud(sim.performance,jitter_monitor=jitter_monitor)
                    if not bridge.step(0):break
                    deadline=time.monotonic();time.sleep(0.01);continue
                if step%max(1,round(.01/dt))==0:sim.capture_sensors()
                now=time.monotonic()
                if now-last_pub>=.0025:
                    sim.capture_sensors();sim.publish();last_pub=now
                sim.set_motor_cmd()
                t=step*dt
                push_active=case['kind']=='push' and case['push_time_s']<=t<case['push_time_s']+.2
                if push_active:
                    if not np.any(push_vector):
                        qpos=bridge.qpos
                        yaw=np.arctan2(2*(qpos[3]*qpos[6]+qpos[4]*qpos[5]),1-2*(qpos[5]**2+qpos[6]**2))
                        push_vector=case['force_N']*np.array([np.cos(yaw)*direction[0]-np.sin(yaw)*direction[1],np.sin(yaw)*direction[0]+np.cos(yaw)*direction[1],0])
                    bridge.set_push_force(push_vector,True)
                else:
                    bridge.set_push_force((0.,0.,0.),False)
                while not sim.fix_requests.empty():
                    bridge.send_hang_command(sim.fix_requests.get_nowait())
                if args.viewer and step%2==0:
                    bridge.update_hud(sim.performance,jitter_monitor=jitter_monitor)
                if not bridge.step(1):break
                qpos=bridge.qpos;qvel=bridge.qvel;tau_meas=bridge.tau_meas
                if not np.isfinite(qpos).all():raise RuntimeError('Nonfinite state '+case['id'])
                q_des=np.array([float(sim.last_raw_joint_commands[n]['pos']) if n in sim.last_raw_joint_commands else float(default_qdes[i]) for i,n in enumerate(sim.joint_names)],dtype=np.float64)
                jitter_monitor.update(qvel[6:],tau_meas,q_des=q_des)
                if step%substeps==0:
                    tele=sim.telemetry;up=qrot(qpos[3:7])[2,2]
                    record=_make_record(t+dt,began,qpos,qvel,tau_meas,up,bridge.nonfoot_ground,bridge.max_penetration,tele,contract,case)
                    records.append(record)
                    if step%1000==0:
                        susp_en,susp_z,susp_k=bridge.suspension_state()
                        status=dict(suspension_stiffness=susp_k,suspension_enabled=susp_en,suspension_target_height=susp_z,
                            physics_backend='raisim',raisim_renderer=args.raisim_renderer,
                            physics_dt_s=dt,physics_hz=1/dt,performance=sim.performance,sim_s=bridge.sim_time,
                            wall_s=time.monotonic()-began,height=float(qpos[2]),up=float(up),gate=record['weights'].tolist(),
                            policy_counter=record['counter'],sensor_age_s=record['sensor_age'],policy_dt_s=record['policy_interval'],
                            motor_count=len(sim.last_raw_joint_commands),jitter=jitter_monitor.summary())
                        if args.viewer:status.update(viewer_fps=bridge.viewer_fps,render_separate_process=True)
                        (args.output/'live_status.json').write_text(json.dumps(status))
                deadline+=dt
                remaining=deadline-time.monotonic()
                if remaining>0:time.sleep(remaining)
                elif remaining<-.1:deadline=time.monotonic()
            if args.interactive:return
            _write_case_result(dest,case,records,nominal,began,bridge.sim_time,args,sim,
                dict(backend='raisim',renderer=args.raisim_renderer,dt=dt),jitter_monitor,meta)
    finally:
        bridge.close()
        rclpy.shutdown();thread.join(timeout=2);node.destroy_node()

def _simulator_mujoco(args,node,RosSim,meta,contract,fixtures,cases,JitterMonitor):
    import mujoco, rclpy
    from prepare_cases import make_model
    class AlignedSimulator(RosSim):
        def __init__(self):
            # Keep upstream XML/source untouched; body/asset/PD contract comes from checkpoint.
            display_meta=dict(meta,scene=str(HERE/'scene_unitree_visual.xml')) if args.interactive else meta
            self.model=make_model(display_meta);self.data=mujoco.MjData(self.model)
            if args.compute=='training':
                self.model.opt.timestep=.002;self.model.opt.solver=mujoco.mjtSolver.mjSOL_NEWTON;self.model.opt.iterations=10
            self._init_ros()
            self.motor_actuator_indices_map={f'motor_{n}':self.model.actuator(n).id for n in self.joint_names}
            self.model.opt.timestep=.001
            self.model.opt.solver=mujoco.mjtSolver.mjSOL_NEWTON
            self.model.opt.iterations=100;self.model.opt.ls_iterations=50
            self.model.opt.tolerance=1e-8
            self.acc_sensor_id=self.model.sensor('imu_in_pelvis_acc').id if any(self.model.sensor(i).name=='imu_in_pelvis_acc' for i in range(self.model.nsensor)) else -1
            self.cached_q=np.zeros(29);self.cached_v=np.zeros(29)
        def get_status(self,name):
            i=self.indices[name]
            if args.pd_feedback=='legacy100':return dict(position=self.cached_q[i],velocity=self.cached_v[i],torque=0.)
            return dict(position=self.data.qpos[7+i],velocity=self.data.qvel[6+i],torque=0.)
        def capture_sensors(self):
            d=self.data
            pelvis_acc=d.sensor(self.acc_sensor_id).data.astype(float) if self.acc_sensor_id>=0 else np.zeros(3)
            self._pack_sensor_data(d.qpos,d.qvel,d.actuator_force,pelvis_acc)
        def set_motor_cmd(self):
            if not (self.real_ankle and self._ankle_sp is not None):
                return super().set_motor_cmd()
            self._drain_raw_commands()
            ankle_set=set(self._ankle_names)
            for jn in self.joint_names:
                if jn in ankle_set:continue
                c=self.last_raw_joint_commands.get(jn)
                if c is not None:
                    self.calc_motor_cmd(jn,c['pos'],c['spd'],c['tor'],c['kp'],c['kd'])
                    mi=self.motor_actuator_indices_map[f'motor_{jn}']
                    if mi!=-1:self.data.ctrl[mi]=self.joint_commands[jn]
            if all(jn in self.last_raw_joint_commands for jn in self._ankle_names):
                idx=list(self._ankle_idx)
                q_s=self.data.qpos[7+np.asarray(idx)]
                dq_s=self.data.qvel[6+np.asarray(idx)]
                q_p,dq_p,_=self._serial_to_parallel_ankle(q_s,dq_s,np.zeros(4))
                tau_p=np.zeros(4,dtype=np.float64)
                for k,jn in enumerate(self._ankle_names):
                    c=self.last_raw_joint_commands[jn]
                    tau_p[k]=float(np.clip(float(c['kp'])*(float(c['pos'])-q_p[k])+float(c['kd'])*(float(c['spd'])-dq_p[k])+float(c['tor']),-50.0,50.0))
                sp=self._ankle_sp
                sp.set_p_est(q_p,dq_p,tau_p)
                sp.calcFK();sp.calcIK()
                ok,_,_,tau_s=sp.get_s_state()
                if ok and np.isfinite(tau_s).all():
                    for k,jn in enumerate(self._ankle_names):
                        mi=self.motor_actuator_indices_map[f'motor_{jn}']
                        if mi!=-1:self.data.ctrl[mi]=float(tau_s[k])
    sim=AlignedSimulator();model=sim.model;d=sim.data
    hil_bridge=None
    if getattr(args,'hil_url',None):
        from common.hil_telemetry_bridge import RealHardwareTelemetryBridge, detect_real_hardware_endpoint
        from common.robot_data import RobotData
        ep=detect_real_hardware_endpoint(explicit_url=args.hil_url,timeout=1.5)
        if ep is not None:
            hil_bridge=RealHardwareTelemetryBridge(ep,stream_hz=25.0)
            hil_bridge.start()
            rd_tmp=RobotData(29,35)
            t0=time.monotonic()
            seeded=False
            while time.monotonic()-t0<2.0:
                st=hil_bridge.populate_robot_data(rd_tmp)
                if st is not None and np.any(rd_tmp.q_a_s_[6:]):
                    q_seed=fixtures[cases[0].get('fixture_id',cases[0]['id'])+'_qpos'].copy()
                    q_seed[0:2]=0.0
                    q_seed[7:36]=rd_tmp.q_a_s_[6:]
                    qw=rd_tmp.get_robot_quat()
                    if np.isfinite(qw).all() and np.linalg.norm(qw)>1e-6:
                        q_seed[3:7]=np.asarray(qw,dtype=np.float64)/np.linalg.norm(qw)
                    # Place lowest collision geom cleanly above z=0
                    d.qpos[:]=q_seed;d.qvel[:]=0.0;mujoco.mj_forward(model,d)
                    min_z=min((float(d.geom_xpos[g,2])-float(model.geom_rbound[g])*0.35 for g in range(model.ngeom) if model.geom_bodyid[g]!=0 and (model.geom_contype[g]>0 or model.geom_conaffinity[g]>0)),default=0.0)
                    if np.isfinite(min_z):q_seed[2]+=(0.015-min_z)
                    if not isinstance(fixtures,dict):
                        fixtures={k:fixtures[k] for k in fixtures.files}
                    for c in cases:
                        fid=c.get('fixture_id',c['id'])
                        fixtures[fid+'_qpos']=q_seed.copy()
                        fixtures[fid+'_qvel']=np.zeros_like(fixtures[fid+'_qvel'])
                    seeded=True
                    print(f"[HIL-LO] Seeded MuJoCo from live body_control @ {ep.url} ({ep.transport}, RTT={ep.latency_ms:.1f}ms, motors={ep.motor_count}, bat={ep.battery_pct}%, READ-ONLY)",flush=True)
                    break
                time.sleep(0.05)
            if not seeded:
                print(f"[HIL-LO] Warning: timed out waiting for body_control frame @ {ep.url}; using default fixture",flush=True)
        else:
            print(f"[HIL-LO] Warning: could not reach body_control @ {args.hil_url}; using default fixture",flush=True)
    thread=threading.Thread(target=spin,args=(node,),daemon=True);thread.start()
    viewer=None;render_bridge=None
    if args.interactive:
        from render_bridge import RenderBridge
        render_bridge=RenderBridge(model,args.output)
    if args.viewer and not args.interactive:
        import mujoco.viewer
        viewer=mujoco.viewer.launch_passive(model,d);viewer.cam.distance=3.5;viewer.cam.elevation=-25
    from sim_suspension import SimSuspension
    suspension=SimSuspension(float(model.body_mass.sum()))
    suspension_body=model.body('waist_pitch_link').id
    dt=float(model.opt.timestep);substeps=round(.02/dt)
    default_qdes=np.asarray(contract['offset'],dtype=np.float64)
    nominal_kp=np.asarray(contract['kp'],dtype=np.float64)
    head_bodies={model.body(b).id for b in ('head_yaw_link','head_pitch_link','imu_head_link','radar_head_link','camera_head_link') if any(model.body(i).name==b for i in range(model.nbody))}
    hw_bodies={model.body(b).id for b in ('wrist_pitch_l_link','wrist_roll_l_link','left_tcp_link','wrist_pitch_r_link','wrist_roll_r_link','right_tcp_link') if any(model.body(i).name==b for i in range(model.nbody))}
    pelvis_bodies={model.body(b).id for b in ('pelvis',) if any(model.body(i).name==b for i in range(model.nbody))}
    torso_bodies={model.body(b).id for b in ('waist_yaw_link','waist_roll_link','waist_pitch_link','imu_waist_link','camera_body_front_link') if any(model.body(i).name==b for i in range(model.nbody))}
    foot_bodies={model.body(b).id for b in ('ankle_roll_l_link','ankle_roll_r_link') if any(model.body(i).name==b for i in range(model.nbody))}
    cf_buf=np.zeros(6,dtype=np.float64)
    jitter_monitor=JitterMonitor(sim.joint_names,contract['effort'],dt=dt,policy_dt=.02,kp=contract.get('kp'))
    try:
        for case in cases:
            dest=args.output/case['id'];dest.mkdir(exist_ok=True)
            if (dest/'result.json').exists():continue
            fixture_id=case.get('fixture_id',case['id'])
            mujoco.mj_resetData(model,d);d.qpos[:]=fixtures[fixture_id+'_qpos'];d.qvel[:]=fixtures[fixture_id+'_qvel']
            mujoco.mj_forward(model,d)
            jitter_monitor.reset()
            _wait_controller_ready(sim,case,args)
            records=deque(maxlen=3000) if args.interactive else [];began=time.monotonic();deadline=began;last_pub=began
            nominal=contract['root_pos'][2];seconds=args.seconds or case['seconds']
            push_vector=np.zeros(3)
            peak_forces=dict(head_N=0.0,hand_wrist_N=0.0,pelvis_N=0.0,torso_N=0.0,nonfoot_N=0.0)
            dds_min_kp_ratio=1.0
            owner_counts={}
            if case['kind']=='push':
                angle=np.deg2rad(case['angle_deg']);direction=np.array([np.cos(angle),np.sin(angle),0.])
            for step in (itertools.count() if args.interactive else range(round(seconds/dt))):
                if args.interactive and not render_bridge.is_running():break
                if args.interactive and render_bridge.poll_state_override(model,d,fixtures[fixture_id+'_qpos'],fixtures[fixture_id+'_qvel']):
                    jitter_monitor.reset()
                    sim.capture_sensors();sim.publish();deadline=time.monotonic()
                if args.interactive and render_bridge.is_paused():
                    now=time.monotonic()
                    if now-last_pub>=.01:
                        sim.capture_sensors();sim.publish();last_pub=now
                    for command in render_bridge.read_commands():sim.fix_requests.put(command)
                    while not sim.fix_requests.empty():
                        suspension.command(sim.fix_requests.get_nowait(),d.xpos[suspension_body])
                    render_bridge.shared[11]=float(suspension.enabled)
                    render_bridge.shared[12]=suspension.target[2]
                    render_bridge.shared[15]=suspension.stiffness
                    render_bridge.update(d, sim.performance, jitter_monitor=jitter_monitor)
                    deadline=time.monotonic()
                    time.sleep(0.01)
                    continue
                if step%max(1,round(.01/dt))==0:sim.capture_sensors()
                # Async low-level loop; fresh encoders for PD every 1 ms. DDS status is separate.
                now=time.monotonic()
                if now-last_pub>=.0025:
                    sim.capture_sensors();sim.publish();last_pub=now
                sim.set_motor_cmd();d.xfrc_applied[:]=0
                if args.interactive:
                    render_bridge.apply_ctrl_noise(model,d)
                    render_bridge.apply_force(d)
                t=step*dt
                if case['kind']=='push' and case['push_time_s']<=t<case['push_time_s']+.2:
                    if not np.any(push_vector):
                        yaw=np.arctan2(2*(d.qpos[3]*d.qpos[6]+d.qpos[4]*d.qpos[5]),1-2*(d.qpos[5]**2+d.qpos[6]**2))
                        push_vector=case['force_N']*np.array([np.cos(yaw)*direction[0]-np.sin(yaw)*direction[1],np.sin(yaw)*direction[0]+np.cos(yaw)*direction[1],0])
                    d.xfrc_applied[model.body('waist_pitch_link').id,:3]=push_vector
                if render_bridge and step%10==0:
                    for command in render_bridge.read_commands():sim.fix_requests.put(command)
                while not sim.fix_requests.empty():
                    suspension.command(sim.fix_requests.get_nowait(),d.xpos[suspension_body])
                if suspension.enabled:
                    velocity=np.zeros(6)
                    mujoco.mj_objectVelocity(model,d,mujoco.mjtObj.mjOBJ_BODY,suspension_body,velocity,0)
                    d.xfrc_applied[suspension_body,:3]+=suspension.force(d.xpos[suspension_body],velocity[3:])
                mujoco.mj_step(model,d)
                if not np.isfinite(d.qpos).all():raise RuntimeError('Nonfinite state '+case['id'])
                if not args.interactive and d.ncon>0:
                    sh=shw=sp=st=snf=0.0
                    for ci in range(d.ncon):
                        ct=d.contact[ci]
                        b1=int(model.geom_bodyid[ct.geom1]);b2=int(model.geom_bodyid[ct.geom2])
                        if b1==0 or b2==0:
                            ob=b2 if b1==0 else b1
                            if ob not in foot_bodies:
                                mujoco.mj_contactForce(model,d,ci,cf_buf)
                                fn=float(np.linalg.norm(cf_buf[:3]))
                                snf+=fn
                                if ob in head_bodies:sh+=fn
                                elif ob in hw_bodies:shw+=fn
                                elif ob in pelvis_bodies:sp+=fn
                                elif ob in torso_bodies:st+=fn
                    if sh>peak_forces['head_N']:peak_forces['head_N']=sh
                    if shw>peak_forces['hand_wrist_N']:peak_forces['hand_wrist_N']=shw
                    if sp>peak_forces['pelvis_N']:peak_forces['pelvis_N']=sp
                    if st>peak_forces['torso_N']:peak_forces['torso_N']=st
                    if snf>peak_forces['nonfoot_N']:peak_forces['nonfoot_N']=snf
                q_des=np.array([float(sim.last_raw_joint_commands[n]['pos']) if n in sim.last_raw_joint_commands else float(default_qdes[i]) for i,n in enumerate(sim.joint_names)],dtype=np.float64)
                jitter_monitor.update(d.qvel[6:],d.actuator_force,q_des=q_des)
                if step%substeps==0:
                    tele=sim.telemetry
                    if not args.interactive:
                        prot_t=tele.get('protection') if isinstance(tele,dict) else None
                        if isinstance(prot_t,dict) and 'owner' in prot_t:
                            ow=str(prot_t['owner']);owner_counts[ow]=owner_counts.get(ow,0)+1
                        if len(sim.last_raw_joint_commands)==29:
                            kp_rx=np.array([float(sim.last_raw_joint_commands[n]['kp']) for n in sim.joint_names],dtype=np.float64)
                            dds_min_kp_ratio=min(dds_min_kp_ratio,float(np.min(kp_rx/np.maximum(nominal_kp,1e-6))))
                    ground=False;maxforce=0.;penetration=0.
                    for ct in d.contact:
                        b=[int(model.geom_bodyid[ct.geom1]),int(model.geom_bodyid[ct.geom2])]
                        if 0 in b:
                            other=b[1] if b[0]==0 else b[0]
                            ground|=model.body(other).name not in ('ankle_roll_l_link','ankle_roll_r_link')
                        penetration=max(penetration,-float(ct.dist))
                    up=qrot(d.qpos[3:7])[2,2]
                    record=_make_record(t+dt,began,d.qpos,d.qvel,d.actuator_force,up,ground,penetration,tele,contract,case)
                    records.append(record)
                    if step%1000==0:
                        status=dict(suspension_stiffness=suspension.stiffness,suspension_enabled=suspension.enabled,suspension_target_height=float(suspension.target[2]),physics_dt_s=dt,physics_hz=1/dt,performance=sim.performance,sim_s=float(d.time),wall_s=time.monotonic()-began,height=float(d.qpos[2]),up=float(up),gate=record['weights'].tolist(),policy_counter=record['counter'],sensor_age_s=record['sensor_age'],policy_dt_s=record['policy_interval'],motor_count=len(sim.last_raw_joint_commands),solver_iterations=int(model.opt.iterations),ls_iterations=int(model.opt.ls_iterations),jitter=jitter_monitor.summary())
                        if render_bridge:status.update(viewer_fps=float(render_bridge.shared[4]),render_separate_process=True)
                        (args.output/'live_status.json').write_text(json.dumps(status))
                    if viewer and not args.interactive and step%(substeps*2)==0:viewer.cam.lookat[:]=d.qpos[:3];viewer.sync()
                if args.interactive and step%2==0:
                    render_bridge.shared[11]=float(suspension.enabled)
                    render_bridge.shared[12]=suspension.target[2]
                    render_bridge.shared[15]=suspension.stiffness
                    render_bridge.update(d, sim.performance, jitter_monitor=jitter_monitor)
                deadline+=dt*(render_bridge.slowdown() if args.interactive else 1.0)
                remaining=deadline-time.monotonic()
                if remaining>0:time.sleep(remaining)
                elif remaining<-.1:deadline=time.monotonic()
            if args.interactive:return
            _write_case_result(dest,case,records,nominal,began,float(d.time),args,sim,
                dict(dt=dt,solver=int(model.opt.solver),iterations=int(model.opt.iterations),ls_iterations=int(model.opt.ls_iterations),
                     peak_ground_forces=peak_forces,dds_min_kp_ratio=float(dds_min_kp_ratio),protection_owner_ticks=owner_counts),
                jitter_monitor,meta)
    finally:
        if hil_bridge is not None:hil_bridge.stop()
        if viewer:viewer.close()
        if render_bridge:render_bridge.close()
        rclpy.shutdown();thread.join(timeout=2);node.destroy_node()

def summarize(case,tr,nominal):
    t=tr['t'];standing=(tr['height']>.8*nominal)&(tr['up']>.8)
    tracking=standing&(tr['weights'][:,0]>.5)
    fallen=tr['nonfoot_ground']&((tr['height']<.65*nominal)|(tr['up']<.5))
    onset=case.get('push_time_s',0.)
    falls=np.flatnonzero(fallen&(t>=onset))
    first_fall=None if len(falls)==0 else float(t[falls[0]])
    def first_run(mask,start):
        count=0
        for i,ok in enumerate(mask):
            count=count+1 if ok and t[i]>=start else 0
            if count>=100:return float(t[i]-start)
        return None
    start=first_fall if case['kind']=='push' and first_fall is not None else onset
    s=first_run(standing,start);r=first_run(tracking,start)
    interval=tr['policy_interval'];interval=interval[np.isfinite(interval)]
    return dict(case=case,physical_fall=first_fall is not None,first_fall_s=first_fall,
        standing_confirm_after_fall_s=s,tracking_confirm_after_fall_s=r,
        ever_standing=s is not None,ever_tracking=r is not None,
        end_standing=bool(standing[-100:].all()),end_tracking=bool(tracking[-100:].all()),
        max_height_m=float(tr['height'].max()),final_height_m=float(tr['height'][-1]),
        recovery_weight_mean=float(tr['weights'][:,1].mean()),
        max_penetration_m=float(tr['penetration'].max()),
        policy_dt_median_s=float(np.median(interval)) if len(interval) else None,
        policy_dt_p99_s=float(np.quantile(interval,.99)) if len(interval) else None,
        telemetry_age_p99_s=float(np.quantile(tr['telemetry_age'],.99)),
        unique_policy_steps=int(len(set(tr['counter'].tolist()))))

def main():
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('role',choices=['controller','simulator','pair'])
    p.add_argument('--output',type=Path,default=ROOT/'output/native_20261102')
    p.add_argument('--cases');p.add_argument('--worker',type=int,default=0);p.add_argument('--workers',type=int,default=1)
    p.add_argument('--seconds',type=float);p.add_argument('--viewer',action='store_true')
    p.add_argument('--push-force',type=float,help='Override push magnitude; preserve source fixture and label actual force')
    p.add_argument('--pd-feedback',choices=['current','legacy100'],default='current')
    p.add_argument('--compute',choices=['native','training'],default='native')
    p.add_argument('--interactive',action='store_true')
    p.add_argument('--standard-sdk',action='store_true',help='Run the same rl_control_node as hardware')
    p.add_argument('--physics',choices=['mujoco','raisim'],default='mujoco',help='Simulator physics engine backend')
    p.add_argument('--raisim-renderer',choices=['rayrai','tcp'],default='rayrai',help='Visualizer when --physics raisim')
    p.add_argument('--real-ankle',action='store_true',help='Run real FuncSPTrans parallel-ankle plant & encoder loop in MuJoCo')
    p.add_argument('--hil-url',default=None,help='Read-only body_control telemetry URL (e.g. http://192.168.41.1:8766) to seed MuJoCo pose')
    a=p.parse_args()
    if a.interactive:
        a.viewer=True;a.cases='normal_p0'
        _m=json.loads((HERE/'manifest.json').read_text())
        if a.physics=='raisim':
            print(f"INTERACTIVE: Tiangong SDK-A {_m.get('training_run','TO 30k')} [{_m['checkpoint_sha256'][:12]}] | xMIGCS -> ROS2/FastDDS -> RaiSim ({a.raisim_renderer}) | 1000Hz | F9/9=hang, Up/Down=lift/lower, F10/0/Del=release, R=reset, Space=pause | close window to exit",flush=True)
        else:
            print(f"INTERACTIVE: Tiangong SDK-A {_m.get('training_run','TO 30k')} [{_m['checkpoint_sha256'][:12]}] | xMIGCS -> ROS2/FastDDS -> xmujoco | Newton100 LS50 1000Hz | no automatic push | double-click torso, Ctrl+right drag | close window to exit",flush=True)
    if os.getenv('ROS_LOCALHOST_ONLY')!='1' and not a.standard_sdk:raise RuntimeError('Legacy evaluation uses localhost-only DDS')
    if a.role=='controller':controller(a)
    elif a.role=='simulator':simulator(a)
    else:
        a.output.mkdir(parents=True,exist_ok=True)
        with (a.output/f'controller_{a.worker}.log').open('w') as logfile:
            controller_cmd=[sys.executable,str(DEPLOY/'rl_control_node.py')] if a.standard_sdk else [sys.executable,str(__file__),'controller']
            console_fds=(int(os.environ['TG_CONSOLE_FD']),) if 'TG_CONSOLE_FD' in os.environ else ()
            child=subprocess.Popen(controller_cmd,stdout=subprocess.PIPE if a.standard_sdk else logfile,stderr=subprocess.STDOUT,text=True,pass_fds=console_fds)
            if a.standard_sdk:
                def relay_output():
                    for line in child.stdout:
                        logfile.write(line);logfile.flush()
                        print(line,end='',flush=True)
                relay=threading.Thread(target=relay_output,daemon=True);relay.start()
            try:simulator(a)
            except KeyboardInterrupt:pass
            finally:
                child.terminate()
                try:child.wait(timeout=5)
                except subprocess.TimeoutExpired:child.kill();child.wait()
                if a.standard_sdk:relay.join(timeout=2)

if __name__=='__main__':main()
