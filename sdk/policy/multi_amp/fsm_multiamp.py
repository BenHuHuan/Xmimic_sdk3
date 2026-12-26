"""Dex29 MULTIAMP: one YAML selects a compatible ONNX and all state parameters."""

import math
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import yaml

from common.control_timing import TickDecimator
from common.fsm_transition import ACTIVE_CONTROL_STATES, latch_handoff_state
from FSM.fsm_base import FSMState, FSMStateName

# Serial motor order from BodyServoIdMap (51..56,61..66,33,32,31,11..17,21..27).
MOTOR_JOINTS = (
    "hip_pitch_l_joint",
    "hip_roll_l_joint",
    "hip_yaw_l_joint",
    "knee_pitch_l_joint",
    "ankle_pitch_l_joint",
    "ankle_roll_l_joint",
    "hip_pitch_r_joint",
    "hip_roll_r_joint",
    "hip_yaw_r_joint",
    "knee_pitch_r_joint",
    "ankle_pitch_r_joint",
    "ankle_roll_r_joint",
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    "shoulder_pitch_l_joint",
    "shoulder_roll_l_joint",
    "shoulder_yaw_l_joint",
    "elbow_pitch_l_joint",
    "elbow_yaw_l_joint",
    "wrist_pitch_l_joint",
    "wrist_roll_l_joint",
    "shoulder_pitch_r_joint",
    "shoulder_roll_r_joint",
    "shoulder_yaw_r_joint",
    "elbow_pitch_r_joint",
    "elbow_yaw_r_joint",
    "wrist_pitch_r_joint",
    "wrist_roll_r_joint",
)


class FSMStateMULTIAMP(FSMState):
    # Gentle torque-continuous SCALEBFM -> WALK (MULTIAMP) raised-cosine handoff defaults:
    # legs blend fast enough to preserve free-standing balance; waist/arms float gently down.
    _BFM_DEFAULT_LEG_WARM_S = 0.45
    _BFM_DEFAULT_UPPER_WARM_S = 1.20
    _BFM_MAX_UPPER_WARM_S = 2.00
    _BFM_UPPER_MAX_VEL_RAD_S = 1.20
    _BFM_QD_CLAMP_RAD = 0.60

    def __init__(self, robot_data):
        super().__init__(robot_data)
        root = Path(__file__).resolve().parent
        cfg = yaml.safe_load((root / "config/multi_amp.yaml").read_text())
        model_dir = root / "model"
        model_path = model_dir / cfg["model_path"]
        self.motor_num = cfg["motor_num"]
        self.action_num = cfg["actions_size"]
        self.num_hist = cfg["size"]["num_hist"]
        self.obs_size = cfg["size"]["observations_size"]
        if (self.motor_num, self.action_num, self.num_hist, self.obs_size) != (
            29,
            29,
            64,
            98,
        ):
            raise ValueError(
                "MULTIAMP requires 29 motors/actions and 64x98 observations"
            )
        if robot_data.motor_num != self.motor_num:
            raise ValueError("MULTIAMP requires 29 motors")
        self.joint_names = cfg["joint_names"]
        if len(self.joint_names) != 29 or set(self.joint_names) != set(MOTOR_JOINTS):
            raise ValueError("MULTIAMP must control all 29 named joints")
        self.policy_to_motor = np.array(
            [MOTOR_JOINTS.index(n) for n in self.joint_names]
        )
        self.offset = self._vector(cfg["init_state"]["default_joint_angles"])
        self.scale = self._vector(cfg["control"]["action_scale"])
        self.kp = self._vector(cfg["gains"]["kp"])[self.policy_to_motor]
        self.kd = self._vector(cfg["gains"]["kd"])[self.policy_to_motor]
        self.torque_limits = self._vector(cfg["gains"]["torque_limits"])[
            self.policy_to_motor
        ]
        if np.any(self.scale <= 0) or np.any(self.kp < 0) or np.any(self.kd < 0):
            raise ValueError("Invalid MULTIAMP actuator parameters")
        norm = cfg["normalization"]
        self.action_clip = float(norm["clip_scales"]["clip_actions"])
        if (
            not norm["embedded"]
            or norm["epsilon"] != 0.01
            or norm["clip_scales"]["clip_observations"] != 20.0
            or self.action_clip != 18.0
        ):
            raise ValueError(
                "MULTIAMP requires normalization and action clipping inside ONNX"
            )
        self.dt = float(cfg["dt"])
        self.decimation = int(cfg["control"]["decimation"])
        policy_period = self.dt * self.decimation
        if not np.isclose(policy_period, 0.02):
            raise ValueError("MULTIAMP requires 50Hz inference")
        control_dt = getattr(robot_data, "control_dt_", None)
        if control_dt is not None and math.isfinite(control_dt) and control_dt > 0:
            ratio = policy_period / float(control_dt)
            eff_decimation = int(round(ratio))
            if eff_decimation >= 1 and math.isclose(eff_decimation * float(control_dt), policy_period, rel_tol=1e-6, abs_tol=1e-9):
                self.dt = float(control_dt)
                self.decimation = eff_decimation
        self.clock = TickDecimator(self.decimation, self.dt, robot_data.control_dt_)
        self.torque_limit_enabled = cfg["control"]["torque_limit_enabled"]
        if not isinstance(self.torque_limit_enabled, bool):
            raise ValueError("MULTIAMP torque_limit_enabled must be boolean")
        if self.torque_limit_enabled and (
            np.any(self.kp <= 0) or np.any(self.torque_limits <= 0)
        ):
            raise ValueError("MULTIAMP torque limiting requires positive kp and torque_limits")
        # Hold the unbounded, warm-started target and gains between policy ticks.
        self._position_target = np.zeros(self.motor_num, dtype=np.float64)
        self._active_kp = self.kp.astype(np.float64).copy()
        self._active_kd = self.kd.astype(np.float64).copy()
        cfg_path = getattr(robot_data, "config_file_", "") or ""
        app_cfg = yaml.safe_load(Path(cfg_path).read_text()) if (cfg_path and Path(cfg_path).is_file()) else {}
        self._sdk_a_only = bool(app_cfg.get("sdk_a_only", False))
        ma_override = dict(app_cfg.get("multi_amp") or {})
        default_warm = 0.30 if self._sdk_a_only else float(cfg["control"]["warm_start_time"])
        default_upper_warm = 0.80 if self._sdk_a_only else default_warm
        self.warm_start_time = float(ma_override.get("warm_start_time", default_warm))
        self.upper_warm_start_time = float(ma_override.get("upper_warm_start_time", max(self.warm_start_time, default_upper_warm)))
        self.scalebfm_warm_start_time = float(
            ma_override.get("scalebfm_warm_start_time", max(self.warm_start_time, self._BFM_DEFAULT_LEG_WARM_S))
        )
        self.scalebfm_upper_warm_start_time = float(
            ma_override.get(
                "scalebfm_upper_warm_start_time",
                max(self.scalebfm_warm_start_time, self.upper_warm_start_time, self._BFM_DEFAULT_UPPER_WARM_S),
            )
        )
        if (
            not np.isfinite(self.warm_start_time) or self.warm_start_time < 0
            or not np.isfinite(self.upper_warm_start_time) or self.upper_warm_start_time < 0
            or not np.isfinite(self.scalebfm_warm_start_time) or self.scalebfm_warm_start_time < 0
            or not np.isfinite(self.scalebfm_upper_warm_start_time) or self.scalebfm_upper_warm_start_time < 0
        ):
            raise ValueError("MULTIAMP warm_start_time must be finite and nonnegative")
        # Match WALKDEPTH: ramp on policy inference ticks, not main-loop ticks.
        self._policy_period_s = self.dt * self.decimation
        period_s = self._policy_period_s
        self._warm_start_steps = (
            max(1, int(round(self.warm_start_time / period_s)))
            if self.warm_start_time > 0 else 0
        )
        self._upper_warm_start_steps = (
            max(1, int(round(self.upper_warm_start_time / period_s)))
            if self.upper_warm_start_time > 0 else 0
        )
        self._max_warm_start_steps = max(self._warm_start_steps, self._upper_warm_start_steps)
        self._active_leg_steps = self._warm_start_steps
        self._active_upper_steps = self._upper_warm_start_steps
        self._active_gain_steps = 0
        self._active_max_steps = self._max_warm_start_steps
        self._prev_state = None
        self._exact_zero_start = False
        # Motor indices 0..11 are legs (need fast balance handoff); 12..28 are waist + arms (slow cosine stow).
        self._is_leg_mask = self.policy_to_motor < 12
        self._warmup_inference_counter = 0
        self._warm_start_pose = np.zeros(self.motor_num, dtype=np.float64)
        self._warm_start_kp = self.kp.astype(np.float64).copy()
        self._warm_start_kd = self.kd.astype(np.float64).copy()
        self.mode_codes = cfg["mode"]["codes"]
        if self.mode_codes != {"walk": [0, 1], "prone": [1, 0]}:
            raise ValueError("Invalid MULTIAMP mode codes")
        self.initial_mode = cfg["mode"]["initial_mode"]
        if self.initial_mode not in self.mode_codes:
            raise ValueError("Invalid MULTIAMP initial mode")
        cooldown = float(cfg["mode"]["switch_cooldown"])
        if not np.isfinite(cooldown) or cooldown < 0:
            raise ValueError("Invalid MULTIAMP mode switch cooldown")
        self.mode_switch_cooldown_ns = round(cooldown * 1e9)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        self.session = ort.InferenceSession(
            str(model_path), options, providers=["CPUExecutionProvider"]
        )
        if [(v.name, v.shape, v.type) for v in self.session.get_inputs()] != [
            ("history", [1, 64, 98], "tensor(float)")
        ] or [(v.name, v.shape, v.type) for v in self.session.get_outputs()] != [
            ("action", [1, 29], "tensor(float)")
        ]:
            raise ValueError("Unexpected MULTIAMP ONNX input/output")
        # Numerical warm-up happens before the control thread starts. No targets sent.
        self.session.run(None, {"history": np.zeros((1, 64, 98), dtype=np.float32)})
        self.history = np.zeros((1, 64, 98), dtype=np.float32)
        self.previous_action = np.zeros(29, dtype=np.float32)
        self.action = np.zeros(29, dtype=np.float32)
        self.mode = self.initial_mode
        self.first_observation = True
        self.inference_count = 0
        self.toggle_count = 0

    @staticmethod
    def _vector(values):
        a = np.asarray(values, dtype=np.float32)
        if a.shape != (29,) or not np.isfinite(a).all():
            raise ValueError("Expected a finite 29-vector")
        return a

    def prepare_transition(self, prev_state, flag=None):
        self._prev_state = prev_state

    def on_enter(self):
        self.clock.reset()
        self._warmup_inference_counter = 0
        from_bfm = self._prev_state == FSMStateName.SCALEBFM
        from_active = self._prev_state in ACTIVE_CONTROL_STATES
        # Exact u=0.0 on tick 0 for EVERY transition so tick 0 matches previous q_d & kp/kd (0 Nm step)
        self._exact_zero_start = True

        target_kp_serial = np.zeros(self.motor_num, dtype=np.float64)
        target_kd_serial = np.zeros(self.motor_num, dtype=np.float64)
        target_kp_serial[self.policy_to_motor] = self.kp.astype(np.float64)
        target_kd_serial[self.policy_to_motor] = self.kd.astype(np.float64)
        start_serial, start_kp_serial, start_kd_serial, from_passive = latch_handoff_state(
            self.robot_data_,
            self._prev_state,
            target_kp_serial,
            target_kd_serial,
            motor_num=self.motor_num,
            qd_clamp_rad=self._BFM_QD_CLAMP_RAD,
            max_kp=2000.0,
            max_kd=100.0,
        )
        start_policy = start_serial[self.policy_to_motor]

        if from_bfm:
            # Scale upper-body blend time smoothly if arms/waist are far from neutral pose
            upper_mask = ~self._is_leg_mask
            upper_delta = float(np.max(np.abs(start_policy[upper_mask] - self.offset[upper_mask].astype(np.float64))))
            eff_leg_s = self.scalebfm_warm_start_time
            eff_upper_s = min(
                self._BFM_MAX_UPPER_WARM_S,
                max(
                    self.scalebfm_upper_warm_start_time,
                    (0.5 * math.pi * upper_delta) / self._BFM_UPPER_MAX_VEL_RAD_S,
                ),
            )
            self._active_leg_steps = max(2, int(round(eff_leg_s / self._policy_period_s)) + 1) if eff_leg_s > 0 else 0
            self._active_upper_steps = max(2, int(round(eff_upper_s / self._policy_period_s)) + 1) if eff_upper_s > 0 else 0
        else:
            eff_leg_s = self.warm_start_time
            eff_upper_s = self.upper_warm_start_time
            self._active_leg_steps = max(2, self._warm_start_steps + 1) if self._warm_start_steps > 0 else 0
            self._active_upper_steps = max(2, self._upper_warm_start_steps + 1) if self._upper_warm_start_steps > 0 else 0

        # When exiting PASSIVE (kp=0), ramp ALL 29 joint gains cleanly up over 0.35 s so waist/arms
        # build full stiffness alongside legs even while upper-body positions glide gently over 0.80 s.
        self._active_gain_steps = (
            max(2, int(round(0.35 / self._policy_period_s)) + 1) if from_passive else 0
        )
        self._active_max_steps = max(self._active_leg_steps, self._active_upper_steps, self._active_gain_steps)

        if self._active_max_steps:
            self._warm_start_pose[:] = start_policy
            self._warm_start_kp[:] = start_kp_serial[self.policy_to_motor]
            self._warm_start_kd[:] = start_kd_serial[self.policy_to_motor]
            self._active_kp[:] = self._warm_start_kp
            self._active_kd[:] = self._warm_start_kd
        else:
            self._active_kp[:] = self.kp
            self._active_kd[:] = self.kd
        self.history.fill(0)
        self.previous_action.fill(0)
        self.action.fill(0)
        self.first_observation = True
        self.mode = self.initial_mode
        self.inference_count = 0
        self.toggle_count = 0
        # Entry also starts the window, so a double-click cannot enter then
        # immediately switch mode. Rejected requests never extend this window.
        self._last_mode_change_ns = time.monotonic_ns()
        if from_bfm:
            src_tag = "SCALEBFM -> WALK (torque-continuous)"
        elif from_active and self._prev_state is not None:
            src_tag = f"{self._prev_state.name.replace('SDK_A', 'SDK-A')} -> WALK (torque-continuous)"
        else:
            src_tag = "cosine warm-start"
        print(
            f"[MULTIAMP] enter: {self.mode} "
            f"({src_tag}: legs={eff_leg_s:.2f}s/{self._active_leg_steps}t, "
            f"upper={eff_upper_s:.2f}s/{self._active_upper_steps}t)"
        )

    def on_reselect(self, flag):
        if self._sdk_a_only:
            # In sdk_a_only mode, re-issuing WALK must keep standing/walking instead of toggling prone crawl.
            return False
        now = time.monotonic_ns()
        if now - self._last_mode_change_ns < self.mode_switch_cooldown_ns:
            return False  # Drop the event; never defer it until the window ends.
        self._last_mode_change_ns = now
        self.mode = "prone" if self.mode == "walk" else "walk"
        self.toggle_count += 1
        print(f"[MULTIAMP] target mode: {self.mode} (history retained)")
        return True

    def compute_observation(self):
        rd = self.robot_data_
        frame = np.concatenate(
            (
                rd.get_angular_velocity(),
                rd.get_project_gravity(),
                rd.get_walk_cmd(),
                rd.get_joint_pos()[self.policy_to_motor] - self.offset,
                rd.get_joint_vel()[self.policy_to_motor],
                self.previous_action,
                self.mode_codes[self.mode],
            )
        ).astype(np.float32)
        if frame.shape != (98,) or not np.isfinite(frame).all():
            raise FloatingPointError("Invalid MULTIAMP observation")
        if self.first_observation:
            self.history[0, :, :] = frame
            self.first_observation = False
        else:
            self.history[0, :-1] = self.history[0, 1:]
            self.history[0, -1] = frame
        return self.history

    def _limit_position_target(self, q_target):
        # tau = kp * (q_target - q) - kd * dq; desired velocity/feedforward are zero.
        # Use float64 for bounds to avoid cancellation at saturated targets; guard kp==0 (PASSIVE handoff tick 0).
        rd = self.robot_data_
        q = np.asarray(rd.get_joint_pos(), dtype=np.float64)[self.policy_to_motor]
        dq = np.asarray(rd.get_joint_vel(), dtype=np.float64)[self.policy_to_motor]
        if not np.isfinite(q).all() or not np.isfinite(dq).all():
            raise FloatingPointError("Invalid MULTIAMP torque-limit feedback")
        damping = self._active_kd * dq
        pos_kp = self._active_kp > 1e-8
        safe_kp = np.where(pos_kp, self._active_kp, 1.0)
        lower = q + (damping - self.torque_limits) / safe_kp
        upper = q + (damping + self.torque_limits) / safe_kp
        return np.where(pos_kp, np.clip(q_target, lower, upper), q_target)

    def run(self, flag):
        infer_due = self.clock.step()
        if infer_due:
            self.compute_observation()
            try:
                result = self.session.run(["action"], {"history": self.history})[0]
            except Exception as exc:
                raise RuntimeError(
                    "MULTIAMP inference failed; refusing stale action"
                ) from exc
            if (
                result.shape != (1, 29)
                or not np.isfinite(result).all()
                or np.max(np.abs(result)) > self.action_clip + 1e-5
            ):
                raise FloatingPointError("Invalid MULTIAMP action")
            self.action[:] = result[
                0
            ]  # Graph includes normalization and clip exactly once.
            q_target = (self.offset + self.scale * self.action).astype(np.float64)
            if self._warmup_inference_counter < self._active_max_steps:
                if self._exact_zero_start:
                    # Tick 0 uses u=0.0 so q_target, kp, kd match previous state's exact last command (0 Nm step)
                    step_idx = self._warmup_inference_counter
                    self._warmup_inference_counter += 1
                    u_leg = min(1.0, step_idx / float(max(self._active_leg_steps - 1, 1))) if self._active_leg_steps > 0 else 1.0
                    u_up = min(1.0, step_idx / float(max(self._active_upper_steps - 1, 1))) if self._active_upper_steps > 0 else 1.0
                    u_gain = min(1.0, step_idx / float(max(self._active_gain_steps - 1, 1))) if self._active_gain_steps > 0 else None
                else:
                    self._warmup_inference_counter += 1
                    u_leg = min(1.0, self._warmup_inference_counter / float(self._active_leg_steps)) if self._active_leg_steps > 0 else 1.0
                    u_up = min(1.0, self._warmup_inference_counter / float(self._active_upper_steps)) if self._active_upper_steps > 0 else 1.0
                    u_gain = min(1.0, self._warmup_inference_counter / float(self._active_gain_steps)) if self._active_gain_steps > 0 else None
                b_leg = 0.5 * (1.0 - math.cos(math.pi * u_leg))
                b_up = 0.5 * (1.0 - math.cos(math.pi * u_up))
                blend = np.where(self._is_leg_mask, b_leg, b_up)
                blend_g = (
                    np.full(self.motor_num, 0.5 * (1.0 - math.cos(math.pi * u_gain)), dtype=np.float64)
                    if u_gain is not None
                    else blend
                )
                q_target = (1.0 - blend) * self._warm_start_pose + blend * q_target
                self._active_kp[:] = (1.0 - blend_g) * self._warm_start_kp + blend_g * self.kp
                self._active_kd[:] = (1.0 - blend_g) * self._warm_start_kd + blend_g * self.kd
            else:
                self._active_kp[:] = self.kp
                self._active_kd[:] = self.kd
            self._position_target[:] = q_target
            # Preserve the trained previous-action observation (network output).
            self.previous_action[:] = self.action
            self.inference_count += 1
        elif not self.torque_limit_enabled:
            return

        q_target = self._position_target
        if self.torque_limit_enabled:
            q_target = self._limit_position_target(q_target)
        rd = self.robot_data_
        base = rd.whole_joint_num - rd.motor_num
        rd.q_d_s_[base + self.policy_to_motor] = q_target
        rd.q_dot_d_s_[base:] = 0
        rd.tau_d_s_[base:] = 0
        rd.joint_kp_s_[self.policy_to_motor] = self._active_kp
        rd.joint_kd_s_[self.policy_to_motor] = self._active_kd

    def on_exit(self):
        self._prev_state = None
        print("[MULTIAMP] exit")

    def check_transition(self, flag):
        return {
            "gotoMULTIAMP": FSMStateName.MULTIAMP,
            'gotoDEXDELTA': FSMStateName.DEXDELTA,
            "gotoSTOP": FSMStateName.STOP,
            "gotoZERO": FSMStateName.ZERO,
            "gotoFIX": FSMStateName.FIX,
            "gotoPASSIVE": FSMStateName.PASSIVE,
            "gotoSDK_A": FSMStateName.SDK_A,
            "gotoSCALEBFM": FSMStateName.SCALEBFM,
            # 'gotoDEXBLINDAMP': FSMStateName.DEXBLINDAMP,
            'gotoDEXAMP': FSMStateName.DEXAMP,
            "gotoWALKAMP": FSMStateName.WALKAMP,
            "gotoWALKDEPTH": FSMStateName.WALKDEPTH,
            "gotoWALKDEPTH100HZ": FSMStateName.WALKDEPTH100HZ,
            "gotoLIONZERO": FSMStateName.LIONZERO,
        }.get(flag.fsm_state_command)
