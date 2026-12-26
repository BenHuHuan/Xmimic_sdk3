"""
FSM Implementation
Complete FSM implementation with state management
"""

from typing import Dict
from policy.sdk_a_to.fsm_sdk_a import FSMStateSDKA
from .fsm_base import RobotFSM, FSMStateName
from policy.zero.fsm_zero import FSMStateZero
from policy.stop.fsm_stop import FSMStateStop
from policy.fix.fsm_fix import FSMStateFix
from policy.passive.fsm_passive import FSMStatePassive
from policy.multi_amp.fsm_multiamp import FSMStateMULTIAMP
from policy.dex_amp.fsm_dexamp import FSMStateDEXAMP
from common.robot_data import RobotData
from common.joystick import ControlFlag
import functools
import time


def timing_decorator(func):
    """
    装饰器：记录函数执行时间
    """

    @functools.wraps(func)
    def wrapper(*args, **kwargs):
        start_time = time.perf_counter()
        result = func(*args, **kwargs)
        end_time = time.perf_counter()
        execution_time = end_time - start_time
        print(f"[TIMING] {func.__name__} executed in {execution_time:.6f} seconds")
        return result

    return wrapper


class RobotFSMImpl(RobotFSM):
    """机器人FSM具体实现"""

    def __init__(self, robot_data: RobotData, config: Dict):
        super().__init__(robot_data)
        self.config = config

        # 当前状态
        self.current_state = FSMStateName.SDK_A if config.get("sdk_a_only", False) and config.get("sdk_a_autostart", True) else FSMStateName.STOP
        self.state_objects = {}
        self._last_fsm_event = None
        self._blocked_fsm_event = None

        # 初始化所有状态对象
        self._init_states()

        # 进入初始状态
        self.state_objects[self.current_state].on_enter()

    def ensure_walk(self):
        if FSMStateName.MULTIAMP in self.state_objects: return True
        from pathlib import Path
        import yaml
        folder=Path(__file__).resolve().parents[1]/'policy/multi_amp'
        cfg=yaml.safe_load((folder/'config/multi_amp.yaml').read_text())
        weight=folder/'model'/cfg['model_path']
        if not weight.is_file():
            print(f'WALK (MULTIAMP) 未启用：缺少权重 {weight}；保持当前状态。',flush=True)
            return False
        try:
            self.state_objects[FSMStateName.MULTIAMP]=FSMStateMULTIAMP(self.robot_data_)
        except Exception as exc:
            print(f'WALK (MULTIAMP) 加载失败：{exc}；保持当前状态。',flush=True);return False
        return True

    def ensure_dexamp(self):
        if FSMStateName.DEXAMP in self.state_objects: return True
        from pathlib import Path
        import yaml
        folder=Path(__file__).resolve().parents[1]/'policy/dex_amp'
        cfg=yaml.safe_load((folder/'config/dex_amp.yaml').read_text())
        weight=folder/'model'/cfg['model_path']
        if not weight.is_file():
            print(f'DEXAMP 未启用：缺少权重 {weight}；保持当前状态。',flush=True)
            return False
        try:
            self.state_objects[FSMStateName.DEXAMP]=FSMStateDEXAMP(self.robot_data_)
        except Exception as exc:
            print(f'DEXAMP 加载失败：{exc}；保持当前状态。',flush=True);return False
        return True

    def _init_states(self):
        """初始化所有状态对象"""
        self.state_objects[FSMStateName.STOP] = FSMStateStop(self.robot_data_)
        self.state_objects[FSMStateName.ZERO] = FSMStateZero(self.robot_data_)
        self.state_objects[FSMStateName.FIX] = FSMStateFix(self.robot_data_)
        if self.config.get("enable_scalebfm", False):
            from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM
            self.state_objects[FSMStateName.SCALEBFM] = FSMStateScaleBFM(self.robot_data_)
        self.state_objects[FSMStateName.PASSIVE] = FSMStatePassive(self.robot_data_)
        if self.config.get("sdk_a_only", False):
            self.state_objects[FSMStateName.SDK_A] = FSMStateSDKA(self.robot_data_)
            # Preload WALK (MULTIAMP) and DEXAMP ONNX + warmup BEFORE the 50 Hz control thread
            # starts so live free-standing transitions never stall the real-time loop.
            if self.config.get("enable_scalebfm", False) or self.config.get("preload_walk", True):
                self.ensure_walk()
            if self.config.get("enable_scalebfm", False) or self.config.get("preload_dexamp", True):
                self.ensure_dexamp()
            return
        from policy.walk_amp.fsm_walkamp import FSMStateWALKAMP
        from policy.walk_depth.fsm_walkdepth import FSMStateWALKDEPTH
        from policy.walk_depth_100hz.fsm_walkdepth_100hz import FSMStateWALKDEPTH100HZ
        from policy.dex_delta.fsm_dexdelta import FSMStateDEXDELTA
        self.state_objects[FSMStateName.WALKAMP] = FSMStateWALKAMP(self.robot_data_)
        self.state_objects[FSMStateName.WALKDEPTH] = FSMStateWALKDEPTH(self.robot_data_)
        self.state_objects[FSMStateName.WALKDEPTH100HZ] = FSMStateWALKDEPTH100HZ(
            self.robot_data_
        )
        self.state_objects[FSMStateName.MULTIAMP] = FSMStateMULTIAMP(self.robot_data_)
        self.state_objects[FSMStateName.DEXAMP] = FSMStateDEXAMP(self.robot_data_)
        self.state_objects[FSMStateName.DEXDELTA] = FSMStateDEXDELTA(self.robot_data_)
        # TODO: 添加其他状态对象

    # @timing_decorator
    def run_fsm(self, flag: ControlFlag):
        """运行FSM"""
        # 检查状态转换
        current_state_obj = self.state_objects[self.current_state]
        event = (flag.fsm_state_command, getattr(flag, "fsm_event_id", 0))
        fresh_event = event != self._last_fsm_event
        self._last_fsm_event = event
        if fresh_event:
            self._blocked_fsm_event = None

        is_internal_fallback = getattr(current_state_obj, "_force_fallback_state", None) is not None
        if is_internal_fallback:
            # Internal safety fallbacks (e.g. >35 deg tilt E-stop -> STOP or L3 -> FIX) ALWAYS take
            # precedence over any concurrent operator command on the same 50 Hz tick.
            next_state = current_state_obj.check_transition(flag)
        elif self._blocked_fsm_event == event:
            next_state = self.current_state
        elif flag.fsm_state_command == 'gotoFIX':
            next_state = FSMStateName.FIX
        elif flag.fsm_state_command == 'gotoPASSIVE' and FSMStateName.PASSIVE in self.state_objects:
            next_state = FSMStateName.PASSIVE
        else:
            next_state = current_state_obj.check_transition(flag)

        # Reselection is an event, not an exit/re-entry: preserve policy history.
        if fresh_event and next_state == self.current_state:
            handler = getattr(current_state_obj, "on_reselect", None)
            if handler is not None:
                handler(flag)

        # 如果需要状态转换
        if next_state is not None and next_state != self.current_state:
            if next_state == FSMStateName.MULTIAMP and next_state not in self.state_objects:
                self.ensure_walk()
            elif next_state == FSMStateName.DEXAMP and next_state not in self.state_objects:
                self.ensure_dexamp()
            if next_state in self.state_objects:
                next_state_obj = self.state_objects[next_state]
                if hasattr(
                    next_state_obj, "can_enter_from"
                ) and not next_state_obj.can_enter_from(self.current_state, flag):
                    reason = getattr(
                        next_state_obj, "last_block_reason", "transition guard rejected"
                    )
                    self._blocked_fsm_event = event
                    if fresh_event:
                        print(
                            f"FSM transition blocked: {self.current_state.name.replace('SDK_A','SDK-A')} -> {next_state.name.replace('SDK_A','SDK-A')}: {reason}"
                        )
                    self.state_objects[self.current_state].run(flag)
                    return

                print(f"FSM transition: {self.current_state.name.replace('SDK_A','SDK-A')} -> {next_state.name.replace('SDK_A','SDK-A')}")

                # 退出当前状态
                current_state_obj.on_exit()

                # 切换到新状态
                if hasattr(next_state_obj, "prepare_transition"):
                    next_state_obj.prepare_transition(self.current_state, flag)
                self.current_state = next_state
                # Internal safety fallbacks (e.g. tilt E-stop -> STOP or L3 -> FIX) must suppress
                # any previously latched operator command so the fallback state cannot bounce out
                # on the very next 50 Hz tick before a fresh operator command arrives.
                if is_internal_fallback:
                    self._blocked_fsm_event = event
                self.state_objects[self.current_state].on_enter()
            else:
                print(f"Warning: State {next_state.name} not implemented")

        # 运行当前状态
        self.state_objects[self.current_state].run(flag)

    def get_current_state(self) -> FSMStateName:
        """获取当前FSM状态"""
        return self.current_state


def get_robot_fsm(robot_data: RobotData, config: Dict) -> RobotFSM:
    """工厂函数，返回机器人FSM实例"""
    return RobotFSMImpl(robot_data, config)
