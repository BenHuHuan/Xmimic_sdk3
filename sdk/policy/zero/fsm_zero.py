"""
FSM State Implementations
Concrete implementations of different FSM states
"""
import numpy as np
from FSM.fsm_base import FSMState, FSMStateName
from common.joystick import ControlFlag
from common.robot_data import RobotData
import os
import yaml


class FSMStateZero(FSMState):
    """零位状态实现（完整C++逻辑移植）"""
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
        self.zero_positions = np.zeros(self.motor_num_)
        self.start_q_ = self.zero_positions_.copy()
        self.elapsed_s_ = 0.0
        self.use_cosine_ramp_ = False
        self.duration_s_ = float(policy_config.get("duration_s", 0.0) or 0.0)
        cfg_path=getattr(robot_data,'config_file_','')
        cfg=yaml.safe_load(open(cfg_path)) if cfg_path else {}
        if cfg.get('sdk_a_hardware',False):
            import json
            from pathlib import Path
            contract=json.loads((Path(__file__).parents[1]/'sdk_a_to/deploy.json').read_text())
            self.zero_positions_=np.array(contract['offset'])
            self.zero_positions_height_=self.zero_positions_.copy()
            self.kp_pos_=np.array(contract['kp'])
            self.kd_pos_=np.array(contract['kd'])
            self.use_cosine_ramp_ = True
            self.duration_s_ = float((cfg.get('sdk_a') or {}).get('zero_duration_s', 2.5))
        elif self.duration_s_ > 0.0:
            self.use_cosine_ramp_ = True

    def on_enter(self):
        print("[FSMStateZero] Enter zero state")
        self.q_factor_ = 0.0
        self.elapsed_s_ = 0.0
        if self.robot_data_ is not None:
            qa = self.robot_data_.q_a_s_[-self.motor_num_:]
            qd = self.robot_data_.q_d_s_[-self.motor_num_:]
            self.start_q_ = (qa if np.any(qa) else qd).astype(float).copy()

    def run(self, flag: ControlFlag):
        if self.robot_data_ is None:
            return
        q_est = self.robot_data_.q_a_s_[-self.motor_num_:]  # numpy数组切片
        if getattr(flag, 'height_control', False):
            self.zero_positions = self.zero_positions_height_
        else:
            self.zero_positions = self.zero_positions_
        if self.use_cosine_ramp_ and self.duration_s_ > 0.0:
            u = min(self.elapsed_s_ / self.duration_s_, 1.0)
            blend = 0.5 * (1.0 - np.cos(np.pi * u))
            pos_cmd = (1.0 - blend) * self.start_q_ + blend * self.zero_positions
            dt = float(self.robot_data_.control_dt_ or 0.02)
            self.elapsed_s_ += dt
        elif self.q_factor_ < self.interp_max_:
            pos_cmd = (1.0 - self.q_factor_) * q_est + self.q_factor_ * self.zero_positions
            self.q_factor_ = min(self.q_factor_ + self.interp_step_, self.interp_max_)
        else:
            pos_cmd = self.zero_positions
        self.robot_data_.q_d_s_[-self.motor_num_:] = pos_cmd
        self.robot_data_.q_dot_d_s_[-self.motor_num_:] = 0
        self.robot_data_.tau_d_s_[-self.motor_num_:] = 0
        self.robot_data_.joint_kp_s_[:self.motor_num_] = self.kp_pos_
        self.robot_data_.joint_kd_s_[:self.motor_num_] = self.kd_pos_

    def on_exit(self):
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
