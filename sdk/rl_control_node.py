"""
RL Control Plugin (Python Version)
Main ROS2 node for humanoid robot RL control system
"""
import math
import json
from std_msgs.msg import String
import os
import queue
import threading
import time
import sys
import signal

import rclpy
import yaml
from rclpy.executors import ExternalShutdownException, SingleThreadedExecutor
from rclpy.node import Node
from rclpy.qos import QoSProfile, ReliabilityPolicy, HistoryPolicy
# ROS messages
from sensor_msgs.msg import Joy

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

# 调试: kill -USR1 <pid> 将所有线程栈打印到 stderr(卡死诊断).
# 放在模块级, 使 rl_control_node_sim 等入口同样生效.
import faulthandler
faulthandler.register(signal.SIGUSR1)

from common.joystick import JoystickHumanoid, ControlFlag
from common.xbox_control import XBOXController
# Local imports
from common.robot_data import RobotData
from FSM.robot_fsm import get_robot_fsm
from FSM.fsm_base import FSMStateName
from common.robot_interface import get_robot_interface
from common.stdin_keyboard_control  import KeyboardController
from common.websocket_control import WebsocketController
import functools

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


class XMIGCSControlNode(Node):
    """xMIGCS控制节点Python版本"""

    def __init__(self, debug=False, sim=None):
        super().__init__('xmigcs_control_node')

        # 配置和参数
        self.debug = debug
        self.whole_joint_num = 35
        self.pi = math.pi
        self.rpm2rps = math.pi / 30.0

        self.config = {}

        # 加载配置
        self._load_config()
        if sim is not None:
            self.sim = bool(sim)
            self.config['sim'] = bool(sim)

        # 初始化数据结构
        self._init_data_structures()

        # 双主机单主控防冲突保护（仅真机）：启动前检测 ROS_DOMAIN_ID 总线上是否已有另一台主机
        # （例如 node1 与 Thor 同时运行策略）正在发布 /leg/cmd_ctrl，防止双端抢控电机！
        if not self.sim and os.environ.get('XMIGCS_SKIP_DUP_CTRL_CHECK', '0').strip().lower() not in ('1', 'true', 'yes', 'on'):
            self._check_no_duplicate_motor_controller()

        # 机器人接口
        self.robot_interface = get_robot_interface(self.robot_data,
                                                   self.config_file)
        if sim is not None:
            self.robot_interface.sim = bool(sim)
        self.robot_interface.init(self)  # 传入node实例
        # 机器人FSM
        try:
            self.robot_fsm = get_robot_fsm(
                self.robot_data,
                self.config,
            )
        except RuntimeError as exc:
            if "[HostGuard]" in str(exc):
                self._emit_console_error(str(exc))
            raise

        # 初始化ROS接口
        self._init_ros_interfaces()
        self.performance_pub = self.create_publisher(String, "/sdk_a/performance", 10)

        # 初始化控制系统
        self._init_control_system()

        # 自动时间戳同步遥测黑匣子（纯只读，零控制指令）:
        #   - 真机默认 `outproc`（零 GIL 干扰）：进程内完全关闭 recorder 与 dashboard，仅每 50 Hz
        #     tick 末尾做一次 ~15 us 非阻塞 UDP 二进制快照发往独立黑匣子进程（默认 127.0.0.1:9770）。
        #   - 仿真默认 `inproc`（进程内录包，dashboard 默认关闭，需 --dashboard 或 XMIGCS_DASHBOARD=1 开启）。
        #   - 兼容 XMIGCS_TELEMETRY_RECORD=0/1 与 XMIGCS_TELEMETRY_MODE={auto,outproc,inproc,off}。
        self.telemetry_recorder = None
        self.telemetry_dashboard = None
        self.telemetry_sidecar_tx = None
        trec_cfg = self.config.get('telemetry_record') or {}
        tmode_raw = os.environ.get('XMIGCS_TELEMETRY_MODE', str(trec_cfg.get('mode', 'auto'))).strip().lower()
        trec_env = os.environ.get('XMIGCS_TELEMETRY_RECORD', '').strip().lower()
        dash_enabled = (
            os.environ.get('XMIGCS_DASHBOARD', '0').strip().lower() in ('1', 'true', 'on', 'yes')
            or bool(trec_cfg.get('dashboard', False))
        )
        if tmode_raw == 'auto':
            if trec_env in ('0', 'false', 'off', 'no'):
                tmode = 'outproc' if not self.sim else 'off'
            elif trec_env in ('1', 'true', 'on', 'yes'):
                tmode = 'inproc'
            else:
                tmode = 'inproc' if self.sim else 'outproc'
        else:
            tmode = tmode_raw

        sidecar_spec = os.environ.get('XMIGCS_TELEMETRY_SIDECAR', str(trec_cfg.get('sidecar_target', '127.0.0.1:9770'))).strip()
        if tmode != 'off' and sidecar_spec.lower() not in ('', '0', 'off', 'false', 'none'):
            try:
                from common.telemetry_sidecar import TelemetrySidecarTX
                self.telemetry_sidecar_tx = TelemetrySidecarTX(target=sidecar_spec)
                self.get_logger().info(
                    f"[Telemetry] Zero-overhead UDP sidecar TX -> {self.telemetry_sidecar_tx.target[0]}:{self.telemetry_sidecar_tx.target[1]} (mode={tmode})"
                )
            except Exception as exc:
                self.get_logger().warn(f"[Telemetry] Sidecar TX disabled ({exc})")

        trec_enabled = (
            tmode == 'inproc'
            and trec_env not in ('0', 'false', 'off', 'no')
            and bool(trec_cfg.get('enabled', True))
        )
        # In `outproc` mode, the optional web dashboard lives inside the isolated recorder process
        # (`robot_telemetry_probe.py --dashboard`), NEVER inside the 50 Hz real-time control process.
        inproc_dash = bool(dash_enabled and tmode == 'inproc')
        if trec_enabled or inproc_dash:
            try:
                from common.telemetry_recorder import RobotTelemetryRecorder

                self.telemetry_recorder = RobotTelemetryRecorder(
                    self,
                    out_dir=trec_cfg.get('out_dir') or os.environ.get('XMIGCS_TELEMETRY_DIR') or None,
                    enable_recording=trec_enabled,
                    enable_dashboard=inproc_dash,
                    mode='sim' if self.sim else 'hardware',
                )
                if trec_enabled:
                    self.get_logger().info(
                        f"[Telemetry] Auto timestamp-synced recording -> {self.telemetry_recorder.out_dir}"
                    )
                if inproc_dash:
                    from common.telemetry_dashboard import TelemetryDashboardServer

                    dash_port = int(os.environ.get('XMIGCS_DASHBOARD_PORT', trec_cfg.get('dashboard_port', 8766)))
                    self.telemetry_dashboard = TelemetryDashboardServer(
                        self.telemetry_recorder,
                        host='0.0.0.0',
                        port=dash_port,
                        stream_hz=10.0,
                    )
                    dash_url = self.telemetry_dashboard.start()
                    self.get_logger().info(f"[Telemetry Web UI] Open in browser: {dash_url}")
            except Exception as exc:
                self.get_logger().warn(f"[Telemetry] Auto-recorder/dashboard disabled ({exc})")

        # 零 GIL 抢占同步拉取模式（默认在无 OpenCV 主线程窗口且无进程内录包时启用）:
        #   避免主线程紧循环 rclpy.spin_once 在 1500-3500 msg/s 的高频传感器回调下
        #   反复抢占 CPython GIL（导致 50 Hz TRT 推理延迟从 1.3 ms 暴涨至 10-49 ms）。
        #   配合 sensor_qos (BEST_EFFORT, KEEP_LAST depth=1)，C++ DDS 底层持续覆盖最新
        #   1 帧，控制线程在每拍推理前同步 drain_ros_once() 仅反序列化 4 条最新帧（~0.25 ms）。
        self._sync_ros_drain = bool(
            not getattr(self.robot_interface, 'camera_debug_vis', False)
            and self.telemetry_recorder is None
            and os.environ.get('XMIGCS_SYNC_ROS_DRAIN', '1').strip().lower() not in ('0', 'false', 'off', 'no')
        )
        self._ros_executor = None
        if self._sync_ros_drain:
            self._ros_executor = SingleThreadedExecutor()
            self._ros_executor.add_node(self)
            self.get_logger().info(
                "[Control] Sync-drain ROS executor active (BEST_EFFORT depth=1, zero background GIL contention)"
            )

        # 启动控制线程
        self._start_control_thread()

        # 深度调试窗口: cv/Qt 窗口必须在主线程(spin)创建与刷新, 由 1Hz
        # 定时器驱动; 控制线程只构建图像帧(见 robot_interface.refresh_depth)
        self._debug_vis_timer = None
        if getattr(self.robot_interface, 'camera_debug_vis', False):
            self._debug_vis_timer = self.create_timer(
                0.03333, self.robot_interface.pump_debug_vis)  # 30Hz 刷新调试窗口

    def _load_config(self):
        """加载配置文件"""
        # 获取包路径
        self.config_file = os.environ.get('XMIGCS_CONFIG', os.path.join('.', 'config', 'dex_config.yaml'))

        with open(self.config_file, 'r') as f:
            self.config = yaml.safe_load(f)

        # 获取控制器类型
        self.control_tool = self.config.get('control_tool', 'keyboard')
        # 提取关键配置参数
        self.motor_num = self.config.get('motor_num')
        self.dt = self.config.get('dt')
        self.sim = self.config.get('sim')

        # 检查当前用户名，如果是ubuntu则抛出异常
        import getpass
        user_name = getpass.getuser().lower()
        if self.sim and user_name == 'ubuntu':
            raise RuntimeError("On ubuntu user, sim must be set to false")

    @staticmethod
    def _emit_console_error(msg: str) -> None:
        from common.fsm_transition import emit_console_error
        emit_console_error(msg)

    def _check_no_duplicate_motor_controller(self, discovery_timeout_s: float = 0.70, poll_dt_s: float = 0.05) -> None:
        from common.fsm_transition import check_no_duplicate_motor_controller
        check_no_duplicate_motor_controller(
            self, discovery_timeout_s=discovery_timeout_s, poll_dt_s=poll_dt_s,
        )

    def _init_data_structures(self):
        """初始化数据结构"""
        # 机器人数据
        self.robot_data = RobotData(self.motor_num, self.whole_joint_num)
        self.robot_data.control_dt_ = self.dt
        self.robot_data.config_file_ = getattr(self, 'config_file', '')

        # joysticks 消息队列
        self.queue_joy_cmd = queue.Queue(maxsize=1)
        self.queue_xbox_cmd = queue.Queue(maxsize=1)
        self.control_flag = ControlFlag()

    def _init_ros_interfaces(self):
        """初始化ROS接口（仅非电机相关）"""
        qos_profile = QoSProfile(reliability=ReliabilityPolicy.RELIABLE,
                                 history=HistoryPolicy.KEEP_LAST,
                                 depth=5)

        # 订阅者（非电机相关）
        if self.control_tool == "joystick":
            self.sub_joy_cmd = self.create_subscription(
                Joy, '/sbus_data', self._joy_callback, qos_profile)
        if self.control_tool == "xbox":
            self.sub_xbox_cmd = self.create_subscription(
                Joy, '/xbox_data', self._xbox_callback, qos_profile)

    def _init_control_system(self):
        """初始化控制系统"""

        # 手柄控制器
        if self.control_tool == "joystick":
            self.joystick_humanoid = JoystickHumanoid()
            self.joystick_humanoid.init()

        # 键盘控制器
        if self.control_tool == "keyboard":
            self.keyboard_controller = KeyboardController()
            self.keyboard_controller.init()
            # 如果使用键盘控制，启动键盘监听
            self.keyboard_controller.start()

        # Xbox控制器
        if self.control_tool == "xbox":
            self.xbox_controller = XBOXController()
            self.xbox_controller.init()

        # Websocket控制台 (mobile console, also publishes monitor data)
        if self.control_tool == "websocket":
            self.websocket_controller = WebsocketController(self.robot_data,
                                                            self.robot_fsm)
            self.websocket_controller.init()
            if self.config.get('sdk_a_only', False):
                from common.state_terminal import start_state_terminal
                self.websocket_controller.flag.fsm_state_command = 'gotoSTOP'
                if self.sim:
                    self.fix_pub = self.create_publisher(String, '/xrobot3/sim_fix', 10)
                    def request_fix(value):
                        message=String();message.data=value;self.fix_pub.publish(message)
                    self.websocket_controller.simulation_fix=request_fix
                self.state_terminal_thread = start_state_terminal(self.websocket_controller)


        # If ScaleBFM uses live PICO UDP/SDK teleop, start the receiver early so the
        # ring buffer is warm and ready before the operator enters SCALEBFM from FIX.
        _bfm_obj = self.robot_fsm.state_objects.get(FSMStateName.SCALEBFM)
        if _bfm_obj is not None and str((_bfm_obj.settings.get('teleop') or {}).get('source', '')).lower() == 'pico':
            try:
                _bfm_obj.ensure_teleop_started()
            except Exception as _exc:
                self.get_logger().warn(f"[ScaleBFM] Early PICO teleop listener start skipped: {_exc}")

        # 控制标志
        self.control_running = False
        self.control_thread = None
        ss_cfg = self.config.get('safe_shutdown') or {}
        default_ss = bool(self.config.get('sdk_a_hardware', False) or self.config.get('sdk_a_only', False))
        self.safe_shutdown_enabled = bool(ss_cfg.get('enabled', default_ss))
        self.safe_shutdown_zero_damping = bool(ss_cfg.get('zero_damping', True))
        self._safe_shutdown_requested = threading.Event()
        self._safe_shutdown_done = threading.Event()
        self._safe_shutdown_engaged = False
        self._safe_shutdown_extra_ticks = 0
        self._first_feedback_ready = threading.Event()

    def begin_safe_shutdown(self) -> bool:
        """Request smooth stow->passive ramp before exiting; return False if no ramp is needed."""
        if not self.safe_shutdown_enabled or not self.control_running:
            return False
        if not self._first_feedback_ready.is_set():
            return False
        passive_obj = self.robot_fsm.state_objects.get(FSMStateName.PASSIVE)
        if passive_obj is None:
            return False
        cur_state = self.robot_fsm.get_current_state()
        if cur_state == FSMStateName.STOP:
            return False
        if (
            cur_state == FSMStateName.PASSIVE
            and passive_obj.is_complete
            and (not self.safe_shutdown_zero_damping or passive_obj.zero_damping_active)
        ):
            return False
        self._safe_shutdown_requested.set()
        return True

    def safe_shutdown_timeout_s(self) -> float:
        passive_obj = self.robot_fsm.state_objects.get(FSMStateName.PASSIVE)
        return float(passive_obj.total_duration_s + 2.0) if passive_obj is not None else 5.0

    def _start_control_thread(self):
        """启动控制线程"""
        self.control_running = True
        self.control_thread = threading.Thread(target=self._rl_control_loop,
                                               daemon=True)
        self.control_thread.start()
        self.get_logger().info("Control thread started")

    def drain_ros_once(self, timeout_sec: float = 0.0, max_callbacks: int = 8) -> None:
        """Synchronously drain the latest depth=1 ROS 2 callbacks on the control thread."""
        ex = self._ros_executor
        if ex is None or not rclpy.ok():
            return
        t_limit = time.perf_counter() + 0.0025 if timeout_sec <= 0.0 else (time.perf_counter() + timeout_sec + 0.003)
        for i in range(max(1, int(max_callbacks))):
            if not rclpy.ok():
                break
            try:
                ex.spin_once(timeout_sec=(timeout_sec if i == 0 else 0.0))
            except Exception:
                break
            if time.perf_counter() >= t_limit:
                break

    def _rl_control_loop(self):
        """主控制循环"""
        self.get_logger().info("RL control loop starting...")

        # 等待启动信号
        # self._wait_for_start_signal()
        
        # 初始化时间戳
        time_passed = 0.0

        # Wait for first sensor feedback and latch initial state (e.g. STOP hold pose)
        # from actual measured joint positions before the first command is sent.
        try:
            if self._sync_ros_drain:
                self.drain_ros_once(timeout_sec=0.02, max_callbacks=12)
            self._update_robot_data(self.control_flag, time_passed)
            self._first_feedback_ready.set()
            self.robot_fsm.state_objects[self.robot_fsm.get_current_state()].on_enter()

            while self.control_running and rclpy.ok():

                # 刷新深度帧(orbbec 直采路径; ROS 路径为空操作),
                # 必须在 run_fsm 之前, 策略读到的是本拍最新帧
                # start_time = time.perf_counter()
                self.robot_interface.refresh_depth()

                # 运行FSM
                loop_start = time.perf_counter()
                # Pull freshest depth=1 sensor messages synchronously right before inference
                # (zero background rclpy GIL contention during TensorRT execution).
                if self._sync_ros_drain:
                    self.drain_ros_once(timeout_sec=0.0, max_callbacks=8)
                # Consume latest feedback immediately before inference, not before the
                # previous tick's sleep (which introduced one full control-tick delay).
                self._process_controller_data()
                self._update_robot_data(self.control_flag, time_passed)
                fsm_started = time.perf_counter()
                fsm_flag = self.robot_data.control_flag
                if self._safe_shutdown_requested.is_set():
                    passive_obj = self.robot_fsm.state_objects.get(FSMStateName.PASSIVE)
                    if passive_obj is not None:
                        if not self._safe_shutdown_engaged:
                            self._safe_shutdown_engaged = True
                            if self.safe_shutdown_zero_damping:
                                passive_obj.request_zero_damping_exit()
                        shutdown_flag = ControlFlag()
                        shutdown_flag.fsm_state_command = 'gotoPASSIVE'
                        fsm_flag = shutdown_flag
                self.robot_fsm.run_fsm(fsm_flag)
                fsm_ms = (time.perf_counter() - fsm_started) * 1000

                # 发布控制命令
                self.robot_interface.update_param(current_state=self.robot_fsm.get_current_state())
                self._send_control_commands(self.robot_data.control_flag)
                if self.telemetry_sidecar_tx is not None or self.telemetry_recorder is not None:
                    # Keep blackbox telemetry cleanly at ~50 Hz even when inner ankle loop runs at 100 Hz (dt=0.01)
                    if not hasattr(self, '_telemetry_tick_counter'):
                        self._telemetry_tick_counter = 0
                        self._telemetry_decim = max(1, int(round(0.02 / max(float(self.dt or 0.02), 1e-4))))
                    self._telemetry_tick_counter += 1
                    emit_telem = (self._telemetry_tick_counter % self._telemetry_decim) == 0
                    if emit_telem:
                        try:
                            cur_st = self.robot_fsm.get_current_state()
                            st_obj = self.robot_fsm.state_objects.get(cur_st)
                            if hasattr(st_obj, 'last_infer_ms'):
                                pol_ms = float(getattr(st_obj, 'last_infer_ms', 0.0))
                            else:
                                pol_ms = float(getattr(getattr(st_obj, 'backend', None), 'last_infer_ms', 0.0))
                            cmode = int(getattr(st_obj, 'active_mode', -1))
                            pl_stats = getattr(self.robot_interface, 'last_power_limit_stats', None)
                            # P0-1 fix: SDK-A 4-Comp mirrors power limiting before writing q_d_s for
                            # post-limiter writeback, so robot_interface sees an already-clamped target.
                            # Merge both layers so blackbox & dashboard record the true pre-clamp power/alpha.
                            sdka_pl = getattr(st_obj, 'power_limit_telemetry', None) if cur_st == FSMStateName.SDK_A else None
                            if isinstance(sdka_pl, dict) and sdka_pl.get('active'):
                                ri_pl = pl_stats if isinstance(pl_stats, dict) and pl_stats.get('active') else None
                                if ri_pl is None:
                                    pl_stats = dict(sdka_pl)
                                else:
                                    merged = dict(ri_pl)
                                    sdka_clip = bool(sdka_pl.get('clipped', False))
                                    ri_clip = bool(ri_pl.get('clipped', False))
                                    merged['clipped'] = sdka_clip or ri_clip
                                    merged['alpha'] = float(sdka_pl.get('alpha', 1.0)) * float(ri_pl.get('alpha', 1.0))
                                    merged['p_before_w'] = max(
                                        float(sdka_pl.get('p_before_w', 0.0)),
                                        float(ri_pl.get('p_before_w', 0.0)),
                                    )
                                    merged['p_after_w'] = float(ri_pl.get('p_after_w', sdka_pl.get('p_after_w', 0.0)))
                                    pl_stats = merged
                            pico_snap = None
                            bfm_obj = self.robot_fsm.state_objects.get(FSMStateName.SCALEBFM)
                            if bfm_obj is not None and hasattr(bfm_obj, 'telemetry_snapshot'):
                                if cur_st == FSMStateName.SCALEBFM or getattr(bfm_obj, '_teleop_started', False):
                                    pico_snap = bfm_obj.telemetry_snapshot()
                            t_mono_ns = time.monotonic_ns()
                            t_wall_ns = time.time_ns()
                            if self.telemetry_sidecar_tx is not None:
                                self.telemetry_sidecar_tx.emit(
                                    ctrl_t_mono_ns=t_mono_ns,
                                    ctrl_t_wall_ns=t_wall_ns,
                                    fsm_state_name=cur_st.name,
                                    fsm_state_id=int(cur_st.value),
                                    fsm_ms=fsm_ms,
                                    policy_infer_ms=pol_ms,
                                    control_mode=cmode,
                                    cmd_q_d_s=self.robot_data.q_d_s_[6:35],
                                    cmd_q_d_p=self.robot_data.q_d_p_[6:35],
                                    cmd_tau_d_p=self.robot_data.tau_d_p_[6:35],
                                    power_limit_stats=pl_stats,
                                    pico_state=pico_snap,
                                )
                            if self.telemetry_recorder is not None:
                                self.telemetry_recorder.record_sync_tick(
                                    robot_data=self.robot_data,
                                    fsm_state_name=cur_st.name,
                                    fsm_state_id=int(cur_st.value),
                                    fsm_ms=fsm_ms,
                                    policy_infer_ms=pol_ms,
                                    control_mode=cmode,
                                    power_limit_stats=pl_stats,
                                    sidecar={
                                        "ctrl_t_mono_ns": t_mono_ns,
                                        "ctrl_t_wall_ns": t_wall_ns,
                                        "pico_state": pico_snap,
                                    } if pico_snap is not None else None,
                                )
                        except Exception:
                            pass
                if self._safe_shutdown_requested.is_set():
                    passive_obj = self.robot_fsm.state_objects.get(FSMStateName.PASSIVE)
                    if (
                        passive_obj is not None
                        and self.robot_fsm.get_current_state() == FSMStateName.PASSIVE
                        and passive_obj.is_complete
                    ):
                        self._safe_shutdown_extra_ticks += 1
                        if self._safe_shutdown_extra_ticks >= 3:
                            self._safe_shutdown_done.set()
                            break
                if self.control_tool == 'websocket':
                    self.websocket_controller.complete_terminal_requests()

                # Low-rate diagnostics, separate from motor commands and terminal input.
                if not hasattr(self, '_perf_window'):
                    self._perf_window = loop_start
                    self._perf_count = 0
                    self._perf_fsm_ms = 0.0
                self._perf_count += 1
                self._perf_fsm_ms += fsm_ms
                elapsed = time.perf_counter() - self._perf_window
                if elapsed >= 0.5:
                    sdka_obj = self.robot_fsm.state_objects.get(FSMStateName.SDK_A)
                    flt_alpha = float(sdka_obj.action_filter_alpha) if (sdka_obj and getattr(sdka_obj, 'action_filter_enabled', False)) else 0.0
                    prot_tele = getattr(sdka_obj, 'protection_telemetry', None) if sdka_obj else None
                    message = String()
                    message.data = json.dumps(dict(
                        control_hz=self._perf_count / elapsed,
                        fsm_ms=self._perf_fsm_ms / self._perf_count,
                        state=self.robot_fsm.get_current_state().name,
                        filter_alpha=flt_alpha,
                        protection_owner=(prot_tele or {}).get('owner') if isinstance(prot_tele, dict) else None,
                        wall_time=time.time()))
                    self.performance_pub.publish(message)
                    self._perf_window = time.perf_counter()
                    self._perf_count = 0
                    self._perf_fsm_ms = 0.0

                # 更新时间戳
                time_passed += self.dt

                # 控制频率
                self._precise_sleep_until(loop_start + self.dt)

                if not hasattr(self, "control_freq_print_counter"):
                    self.control_freq_print_counter = 0
                    self._freq_print_period = max(1, int(round(6.0 / max(float(self.dt or 0.02), 1e-4))))
                self.control_freq_print_counter += 1
                if self.control_freq_print_counter >= self._freq_print_period:
                    print(
                        f"current control freq: {1/(time.perf_counter() - loop_start):.2f} Hz"
                    )
                    self.control_freq_print_counter = 0
        except Exception as exc:
            import traceback
            from common.fsm_transition import emit_console_error
            tb = traceback.format_exc()
            emit_console_error(f"[CRITICAL] 50 Hz RL control loop aborted unexpectedly: {exc!r}")
            print(tb, flush=True)
            self.get_logger().error(f"RL control loop crashed: {exc!r}\n{tb}")
        finally:
            self.control_running = False
            # 控制线程退出前销毁本线程创建的 cv 调试窗口(同线程创建/销毁)
            try:
                self.robot_interface.finish_control()
            except Exception:
                pass
            self.get_logger().info("RL control loop ended")

    def _precise_sleep_until(self, target_time):
        """精确睡眠到目标时间"""
        current_time = time.perf_counter()
        sleep_time = target_time - current_time
        
        if sleep_time <= 0:
            return  # 已经超时，立即返回
        
        # 分级睡眠策略
        if sleep_time > 0.003:  # 3ms以上使用混合睡眠
            # 先睡眠大部分时间
            time.sleep(sleep_time * 0.9)
            # 剩余时间忙等待
            while time.perf_counter() < target_time:
                pass
        else:  # 3ms以内纯忙等待
            while time.perf_counter() < target_time:
                pass

    def _wait_for_start_signal(self):
        """等待启动信号"""
        start_file = "/tmp/rl_start_signal"
        self.get_logger().info("Waiting for start signal...")
        self.get_logger().info("Run: touch /tmp/rl_start_signal")

        # 删除可能存在的旧文件
        if os.path.exists(start_file):
            os.remove(start_file)

        # 等待启动文件出现
        while not os.path.exists(start_file) and rclpy.ok():
            time.sleep(0.5)

        self.get_logger().info("Start signal received, beginning RL control!")

    # @timing_decorator
    def _process_controller_data(self):
        # 处理控制器输入
        if self.control_tool == "joystick":
            # 处理手柄输入
            while not self.queue_joy_cmd.empty():
                try:
                    msg = self.queue_joy_cmd.get_nowait()
                    self.joystick_humanoid.joy_map_read(msg)
                    self.joystick_humanoid.joy_flag_update()
                    break
                except queue.Empty:
                    break
        if self.control_tool == "xbox":
            while not self.queue_xbox_cmd.empty():
                try:
                    msg = self.queue_xbox_cmd.get_nowait()
                    self.xbox_controller.xbox_map_read(msg)
                    self.xbox_controller.xbox_flag_update()
                    break
                except queue.Empty:
                    break

        if self.control_tool == "keyboard":
            self.keyboard_controller.update_flag()
            flag = self.keyboard_controller.get_keyboard_flag()
        elif self.control_tool == "websocket":
            self.websocket_controller.update_flag()
            flag = self.websocket_controller.get_ws_flag()
        elif self.control_tool == "joystick":
            flag = self.joystick_humanoid.get_joy_flag()
        elif self.control_tool == "xbox":
            flag = self.xbox_controller.get_xbox_flag()
        else:
            print("[ERROR] No control tool specified")
        # print('*' * 30 + f"current flag: {flag}" + '*' * 30)
        self.control_flag = flag

    # @timing_decorator
    def _update_robot_data(self, flag: ControlFlag, time_passed: float):
        """更新机器人数据"""
        self.robot_interface.update_robot_data(flag, time_passed)

    # @timing_decorator
    def _send_control_commands(self, flag: ControlFlag):
        """发布控制命令"""
        # 通过robot_interface发布控制命令
        self.robot_interface.send_motor_commands(flag)

    def _joy_callback(self, msg):
        """云卓手柄输入回调"""
        try:
            self.queue_joy_cmd.put_nowait(msg)
        except queue.Full:
            try:
                self.queue_joy_cmd.get_nowait()  # 移除旧数据
                self.queue_joy_cmd.put_nowait(msg)  # 加入新数据
            except:
                pass  # 如果仍然无法加入，忽略

    def _xbox_callback(self, msg):
        """xbox手柄输入回调"""
        try:
            self.queue_xbox_cmd.put_nowait(msg)
        except queue.Full:
            try:
                self.queue_xbox_cmd.get_nowait()  # 移除旧数据
                self.queue_xbox_cmd.put_nowait(msg)  # 加入新数据
            except:
                pass  # 如果仍然无法加入，忽略

    def destroy_node(self):
        """节点销毁"""
        self.control_running = False
        # # 先停止键盘控制器（重要！）
        if hasattr(self,
                   'keyboard_controller') and self.control_tool == "keyboard":
            self.keyboard_controller.stop()

        if hasattr(self,
                   'websocket_controller') and self.control_tool == "websocket":
            self.websocket_controller.stop()

        if self.control_thread and self.control_thread.is_alive():
            self.control_thread.join(timeout=1.0)
        if getattr(self, '_ros_executor', None) is not None:
            try:
                self._ros_executor.remove_node(self)
                self._ros_executor.shutdown(timeout_sec=0.5)
            except Exception:
                pass
            self._ros_executor = None

        if getattr(self, 'telemetry_sidecar_tx', None) is not None:
            try:
                self.telemetry_sidecar_tx.close()
            except Exception:
                pass
            self.telemetry_sidecar_tx = None
        if getattr(self, 'telemetry_dashboard', None) is not None:
            try:
                self.telemetry_dashboard.stop()
            except Exception:
                pass
            self.telemetry_dashboard = None

        if getattr(self, 'telemetry_recorder', None) is not None:
            try:
                saved_dir = self.telemetry_recorder.stop()
                if saved_dir is not None:
                    self.get_logger().info(f"[Telemetry] Saved synchronized flight log -> {saved_dir}")
            except Exception:
                pass
            self.telemetry_recorder = None

        # 控制线程已停止, 再关闭相机子进程/共享内存(阻塞最长 3s)
        self.robot_interface.shutdown()

        # 主线程销毁调试窗口(与创建同线程, Qt 要求), 并停掉显示定时器
        try:
            self.robot_interface.close_debug_window()
        except Exception:
            pass
        if self._debug_vis_timer is not None:
            self._debug_vis_timer.cancel()
            self._debug_vis_timer = None

        super().destroy_node()


def main(args=None):
    """主函数"""
    from rclpy.signals import SignalHandlerOptions
    rclpy.init(args=args, signal_handler_options=SignalHandlerOptions.NO)
    node = None
    stop = threading.Event()
    force_exit = threading.Event()
    sig_count = [0]
    console_fd_env = os.environ.get('TG_CONSOLE_FD')
    console_fd = int(console_fd_env) if console_fd_env else 2

    def _console_write(msg: bytes):
        try:
            os.write(console_fd, msg)
        except OSError:
            pass

    def _handle_sig(*_):
        sig_count[0] += 1
        if sig_count[0] == 1:
            stop.set()
            _console_write(b"\n[Shutdown] Stopping cleanly (safe stow->passive if active; press Ctrl+C again to force quit)...\n")
        elif sig_count[0] == 2:
            force_exit.set()
            _console_write(b"\n[Shutdown] Forced immediate exit (press Ctrl+C once more to hard-kill)...\n")
            def _watchdog():
                time.sleep(2.5)
                os._exit(130)
            threading.Thread(target=_watchdog, daemon=True).start()
        else:
            _console_write(b"\n[Shutdown] Hard kill (os._exit).\n")
            os._exit(130)
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _handle_sig)
    try:
        node = XMIGCSControlNode(debug=False)
        while rclpy.ok() and not stop.is_set() and node.control_running:
            if node._sync_ros_drain:
                stop.wait(timeout=0.05)
            else:
                rclpy.spin_once(node, timeout_sec=0.1)
        if stop.is_set() and not force_exit.is_set() and rclpy.ok() and node.begin_safe_shutdown():
            deadline = time.monotonic() + node.safe_shutdown_timeout_s()
            while (
                rclpy.ok()
                and not force_exit.is_set()
                and node.control_running
                and not node._safe_shutdown_done.is_set()
                and time.monotonic() < deadline
            ):
                if node._sync_ros_drain:
                    node._safe_shutdown_done.wait(timeout=0.05)
                else:
                    rclpy.spin_once(node, timeout_sec=0.02)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    except RuntimeError:
        # SIGTERM 关闭 context 后, spin 中未完成的订阅 take 会抛
        # "Unable to convert call argument"; 上下文仍在则属真实错误, 放行
        if rclpy.ok():
            raise
    finally:
        if node is not None:
            try:
                node.destroy_node()
            except Exception:
                pass
        rclpy.try_shutdown()




if __name__ == '__main__':
    main()
