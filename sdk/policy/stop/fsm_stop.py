"""
FSM State Implementations
Concrete implementations of different FSM states
"""

import numpy as np

from FSM.fsm_base import FSMState, FSMStateName
from common.fsm_transition import cosine_ease, latch_handoff_state
from common.joystick import ControlFlag
from common.robot_data import RobotData
import yaml
import os


class FSMStateStop(FSMState):
    """停止状态实现：立即锁住当前实测关节角 q_a，并对刚度/阻尼做 0.25s 余弦平滑接管，避免 6x kp 冲击。"""

    _GAIN_RAMP_S = 0.25

    def __init__(self, robot_data: RobotData):
        super().__init__(robot_data)
        self.current_state_name = FSMStateName.STOP
        # 获取包路径
        current_dir = os.path.dirname(os.path.abspath(__file__))
        config_path = os.path.join(current_dir, "config", "stop.yaml")
        with open(config_path, 'r') as f:
            policy_config = yaml.safe_load(f)

        try:
            self.action_num_ = policy_config["actions_size"]
            self.motor_num_ = policy_config["motor_num"]

            # Initialize vectors
            self.hold_position_ = np.zeros(self.motor_num_)
            self.kp_pos_ = np.zeros(self.motor_num_)
            self.kd_pos_ = np.zeros(self.motor_num_)

            # Load kp and kd gains from config
            for i in range(self.motor_num_):
                self.kp_pos_[i] = policy_config["kp_pos"][i]
                self.kd_pos_[i] = policy_config["kd_pos"][i]

        except Exception as e:
            print(f"[FSMStateStop] YAML load error: {e}")
            # Set default values like C++
            self.action_num_ = 12
            self.motor_num_ = 29
            self.hold_position_ = np.zeros(self.motor_num_)
            self.kp_pos_ = np.zeros(self.motor_num_)
            self.kd_pos_ = np.zeros(self.motor_num_)

        self._prev_state = None
        self._start_kp = self.kp_pos_.copy()
        self._start_kd = self.kd_pos_.copy()
        self._elapsed_s = 0.0

    def prepare_transition(self, prev_state, flag=None):
        self._prev_state = prev_state

    def on_enter(self):
        """进入停止状态：锁住当前 q_a 并从上一状态增益平滑过渡到 STOP 保持刚度。"""
        self.hold_position_ = self.robot_data_.q_a_s_[-self.motor_num_:].copy()
        _, self._start_kp, self._start_kd, _ = latch_handoff_state(
            self.robot_data_,
            self._prev_state,
            self.kp_pos_,
            self.kd_pos_,
            motor_num=self.motor_num_,
            max_kp=max(2000.0, float(np.max(self.kp_pos_))),
            max_kd=max(100.0, float(np.max(self.kd_pos_))),
        )
        self._elapsed_s = 0.0
        print("[FSMStateStop] Enter stop state")

    def run(self, flag: ControlFlag):
        """运行停止状态：位置保持 hold_position_，增益 0.25s 余弦平滑收敛。"""
        if self.robot_data_ is None:
            return
        blend = cosine_ease(self._elapsed_s / self._GAIN_RAMP_S) if self._GAIN_RAMP_S > 1e-9 else 1.0
        dt = float(self.robot_data_.control_dt_ or 0.02)
        self._elapsed_s += dt

        self.robot_data_.q_d_s_[-self.motor_num_:] = self.hold_position_
        self.robot_data_.q_dot_d_s_[-self.motor_num_:] = 0.0
        self.robot_data_.tau_d_s_[-self.motor_num_:] = 0.0
        self.robot_data_.joint_kp_s_[:self.motor_num_] = (1.0 - blend) * self._start_kp + blend * self.kp_pos_
        self.robot_data_.joint_kd_s_[:self.motor_num_] = (1.0 - blend) * self._start_kd + blend * self.kd_pos_

    def on_exit(self):
        """退出停止状态 - 与C++版本完全一致"""
        self.hold_position_.fill(0.0)
        self._prev_state = None
        print("[FSMStateStop] Exit stop position control state")

    def check_transition(self, flag: ControlFlag) -> FSMStateName:
        """检查状态转换"""
        if flag.fsm_state_command == "gotoSDK_A":
            return FSMStateName.SDK_A
        if flag.fsm_state_command == "gotoSCALEBFM":
            return FSMStateName.SCALEBFM
        if flag.fsm_state_command == "gotoMULTIAMP":
            return FSMStateName.MULTIAMP
        if flag.fsm_state_command == "gotoDEXAMP":
            return FSMStateName.DEXAMP
        if flag.fsm_state_command == "gotoDEXDELTA":
            return FSMStateName.DEXDELTA
        if flag.fsm_state_command == "gotoFIX":
            return FSMStateName.FIX
        if flag.fsm_state_command == "gotoSTOP":
            return FSMStateName.STOP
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
