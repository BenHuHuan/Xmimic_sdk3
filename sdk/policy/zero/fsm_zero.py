"""
FSM State Implementations
Concrete implementations of different FSM states
"""
import numpy as np
from FSM.fsm_base import FSMState, FSMStateName
from common.fsm_transition import (
    ACTIVE_CONTROL_STATES,
    cosine_ease,
    latch_handoff_state,
    velocity_scaled_duration,
)
from common.joystick import ControlFlag
from common.robot_data import RobotData
import os
import yaml


class FSMStateZero(FSMState):
    """零位状态实现：统一使用力矩连续起止余弦插值（位置 + PD 增益同步平滑，彻底消除 90%->100% 跳变与 kp 硬切）。"""

    _MAX_JOINT_VEL_RAD_S = 0.70
    _MAX_DURATION_S = 5.0
    _PASSIVE_GAIN_RAMP_S = 0.40

    def __init__(self, robot_data: RobotData):
        super().__init__(robot_data)
        self.current_state_name = FSMStateName.ZERO
        self.q_factor_ = 0.0
        # 获取包路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(current_dir, "config", "zero.yaml")
        with open(config_path, 'r') as f:
            policy_config = yaml.safe_load(f)

        try:
            self.action_num_ = policy_config["actions_size"]
            self.motor_num_ = policy_config["motor_num"]
            self.zero_positions_ = np.array(policy_config["zero_positions"], dtype=float)
            self.zero_positions_height_ = np.array(policy_config["zero_positions_height"], dtype=float)
            self.kp_pos_ = np.array(policy_config["kp_pos"], dtype=float)
            self.kd_pos_ = np.array(policy_config["kd_pos"], dtype=float)
            self.interp_step_ = float(policy_config["interp_step"])
            self.interp_max_ = float(policy_config["interp_max"])
        except Exception as e:
            print(f"[FSMStateZero] YAML load error: {e}")
            self.action_num_ = 12
            self.motor_num_ = 29
            self.zero_positions_ = np.zeros(self.motor_num_)
            self.zero_positions_height_ = np.zeros(self.motor_num_)
            self.kp_pos_ = np.zeros(self.motor_num_)
            self.kd_pos_ = np.zeros(self.motor_num_)
            self.interp_step_ = 0.00002
            self.interp_max_ = 0.9
        self.zero_positions = self.zero_positions_.copy()
        self.start_q_ = self.zero_positions_.copy()
        self.start_kp_ = self.kp_pos_.copy()
        self.start_kd_ = self.kd_pos_.copy()
        self.elapsed_s_ = 0.0
        self.use_cosine_ramp_ = True
        self.duration_s_ = float(policy_config.get("duration_s", 2.5) or 2.5)
        self.effective_duration_s_ = self.duration_s_
        self._gain_ramp_s_ = self.duration_s_
        self._prev_state = None
        cfg_path = getattr(robot_data, 'config_file_', '')
        cfg = yaml.safe_load(open(cfg_path)) if cfg_path else {}
        if cfg.get('sdk_a_hardware', False):
            import json
            from pathlib import Path
            contract = json.loads((Path(__file__).parents[1] / 'sdk_a_to/deploy.json').read_text())
            self.zero_positions_ = np.array(contract['offset'], dtype=float)
            self.zero_positions_height_ = self.zero_positions_.copy()
            self.kp_pos_ = np.array(contract['kp'], dtype=float)
            self.kd_pos_ = np.array(contract['kd'], dtype=float)
            self.duration_s_ = float((cfg.get('sdk_a') or {}).get('zero_duration_s', 2.5))
            self.effective_duration_s_ = self.duration_s_

    def prepare_transition(self, prev_state, flag=None):
        self._prev_state = prev_state

    def on_enter(self):
        self.q_factor_ = 0.0
        self.elapsed_s_ = 0.0
        self.start_q_, self.start_kp_, self.start_kd_, from_passive = latch_handoff_state(
            self.robot_data_,
            self._prev_state,
            self.kp_pos_,
            self.kd_pos_,
            motor_num=self.motor_num_,
            max_kp=max(2000.0, float(np.max(self.kp_pos_))),
            max_kd=max(100.0, float(np.max(self.kd_pos_))),
        )
        self.effective_duration_s_ = velocity_scaled_duration(
            self.start_q_,
            self.zero_positions_,
            min_s=max(self.duration_s_, 1.5),
            max_s=self._MAX_DURATION_S,
            max_vel_rad_s=self._MAX_JOINT_VEL_RAD_S,
        )
        self._gain_ramp_s_ = self._PASSIVE_GAIN_RAMP_S if from_passive else self.effective_duration_s_
        max_delta_deg = float(np.rad2deg(np.max(np.abs(self.zero_positions_ - self.start_q_))))
        tag = f" ({self._prev_state.name} -> ZERO)" if self._prev_state in ACTIVE_CONTROL_STATES else ""
        print(
            f"[FSMStateZero] Enter zero state{tag}: smooth cosine over {self.effective_duration_s_:.2f}s "
            f"(max delta={max_delta_deg:.1f} deg)"
        )

    def run(self, flag: ControlFlag):
        if self.robot_data_ is None:
            return
        if getattr(flag, 'height_control', False):
            self.zero_positions = self.zero_positions_height_
        else:
            self.zero_positions = self.zero_positions_
        blend_q = cosine_ease(self.elapsed_s_ / max(self.effective_duration_s_, 1e-9))
        blend_g = cosine_ease(self.elapsed_s_ / max(self._gain_ramp_s_, 1e-9))
        dt = float(self.robot_data_.control_dt_ or 0.02)
        self.elapsed_s_ += dt

        pos_cmd = (1.0 - blend_q) * self.start_q_ + blend_q * self.zero_positions
        kp_cmd = (1.0 - blend_g) * self.start_kp_ + blend_g * self.kp_pos_
        kd_cmd = (1.0 - blend_g) * self.start_kd_ + blend_g * self.kd_pos_

        self.robot_data_.q_d_s_[-self.motor_num_:] = pos_cmd
        self.robot_data_.q_dot_d_s_[-self.motor_num_:] = 0.0
        self.robot_data_.tau_d_s_[-self.motor_num_:] = 0.0
        self.robot_data_.joint_kp_s_[:self.motor_num_] = kp_cmd
        self.robot_data_.joint_kd_s_[:self.motor_num_] = kd_cmd

    def on_exit(self):
        self._prev_state = None
        print("[FSMStateZero] Exit zero position control state")

    def check_transition(self, flag: ControlFlag) -> FSMStateName:
        """检查状态转换"""
        if flag.fsm_state_command == "gotoSDK_A":
            return FSMStateName.SDK_A
        elif flag.fsm_state_command == "gotoSCALEBFM":
            return FSMStateName.SCALEBFM
        elif flag.fsm_state_command == "gotoDEXAMP":
            return FSMStateName.DEXAMP
        elif flag.fsm_state_command == "gotoDEXDELTA":
            return FSMStateName.DEXDELTA
        elif flag.fsm_state_command == "gotoFIX":
            return FSMStateName.FIX
        elif flag.fsm_state_command == "gotoSTOP":
            return FSMStateName.STOP
        elif flag.fsm_state_command == "gotoWALKAMP":
            return FSMStateName.WALKAMP
        elif flag.fsm_state_command == "gotoMULTIAMP":
            return FSMStateName.MULTIAMP
        elif flag.fsm_state_command == "gotoZERO":
            return FSMStateName.ZERO
        elif flag.fsm_state_command == "gotoBEYONDZERO":
            return FSMStateName.BEYONDZERO
        elif flag.fsm_state_command == "gotoLIONZERO":
            return FSMStateName.LIONZERO
        elif flag.fsm_state_command == "gotoPASSIVE":
            return FSMStateName.PASSIVE
        else:
            return None  # 无状态转换
