"""Automatic, strictly READ-ONLY, timestamp-synchronized telemetry recorder for Tiangong 3.

SAFETY GUARANTEE:
  Creates ONLY ROS 2 subscribers (ZERO publishers, ZERO service clients, ZERO motor commands).
  Safe to run standalone before enabling motors, AND automatically embedded in every SDK run
  with <0.05 ms overhead on the 50 Hz control loop.

Captures & synchronizes on a unified timestamp grid (`t_mono_ns`, `t_wall_ns`, `t_rel_s`, plus
exact per-channel hardware `ros_stamp_ns` and `age_ms` skew):
  - 31 motors (`/{leg,arm,waist,head}/status` at 400-1000 Hz):
      pos (rad), vel (rad/s), RPM, current (A), motor temp (C), error code
  - 31 motor thermal telemetry (`/{leg,arm,waist,head}/motor_status`, MotorStatusMsg1):
      winding `motortemperature` (C) & inverter `mostemperature` (C)
  - Parallel ankle FK (`PurePythonFuncSPTrans` / `sptlib_python`):
      raw parallel [55,56,65,66] + converted serial [l_pitch, l_roll, r_pitch, r_roll] pos/vel/tau
  - Multi-IMU (`/imu/status` 500 Hz, `/imu` 500 Hz, `/livox/imu` 200 Hz):
      quat (wxyz), euler (rad/deg), gyro (rad/s), accel (m/s^2 or g), tilt, error
  - Global SLAM / Odometry (`/hric/loc/pose`, `/hric/lidar_slam_debug/lidar_odometry`):
      pos (xyz), quat (wxyz), lin_vel (xyz), ang_vel (xyz)
  - Power / Battery / E-Stop / Remote / System:
      `/power/battery/status`, `/power/board/status`, `/power/board/key_status`,
      `/sbus_data/event`, `/sbus_data`, `/x86_temperature`, `/bodycontrol_state`,
      `/robotcontrol_state`, `/alarm`, `/leg/alarm`, `/arm/alarm`
  - Optional SDK control loop targets (when running inside `XMIGCSControlNode`):
      `fsm_state`, `fsm_ms`, `cmd_q_d_s`, `cmd_q_d_p`, `cmd_tau_d_p`, `policy_infer_ms`

Outputs on every run to `<out_dir>/`:
  - `synced_telemetry.npz` : full synchronized NumPy time-series arrays (all 31 motors + sensors)
  - `synced_summary.csv`   : Excel / PlotJuggler-ready CSV of key synchronized signals
  - `meta.json`            : schema, CAN IDs, topic rates, sync skew stats, alarms, errors
"""

from __future__ import annotations

import csv
import datetime
import json
import math
import os
import queue
import threading
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


RAD_S_TO_RPM = 60.0 / (2.0 * math.pi)

# Ordered 31-motor CAN ID table (29 body DOF + 2 head motors)
MOTOR_CATALOG: List[Tuple[int, str, str]] = [
    # Left leg (0..5)
    (51, "l_hip_pitch", "left_leg"),
    (52, "l_hip_roll", "left_leg"),
    (53, "l_hip_yaw", "left_leg"),
    (54, "l_knee", "left_leg"),
    (55, "l_ankle_p1", "left_leg"),
    (56, "l_ankle_p2", "left_leg"),
    # Right leg (6..11)
    (61, "r_hip_pitch", "right_leg"),
    (62, "r_hip_roll", "right_leg"),
    (63, "r_hip_yaw", "right_leg"),
    (64, "r_knee", "right_leg"),
    (65, "r_ankle_p1", "right_leg"),
    (66, "r_ankle_p2", "right_leg"),
    # Waist (12..14)
    (33, "waist_yaw", "waist"),
    (32, "waist_roll", "waist"),
    (31, "waist_pitch", "waist"),
    # Left arm (15..21)
    (11, "l_shoulder_pitch", "left_arm"),
    (12, "l_shoulder_roll", "left_arm"),
    (13, "l_shoulder_yaw", "left_arm"),
    (14, "l_elbow", "left_arm"),
    (15, "l_wrist_yaw", "left_arm"),
    (16, "l_wrist_pitch", "left_arm"),
    (17, "l_wrist_roll", "left_arm"),
    # Right arm (22..28)
    (21, "r_shoulder_pitch", "right_arm"),
    (22, "r_shoulder_roll", "right_arm"),
    (23, "r_shoulder_yaw", "right_arm"),
    (24, "r_elbow", "right_arm"),
    (25, "r_wrist_yaw", "right_arm"),
    (26, "r_wrist_pitch", "right_arm"),
    (27, "r_wrist_roll", "right_arm"),
    # Head (29..30)
    (1, "head_motor_1", "head"),
    (2, "head_motor_2", "head"),
]
NUM_MOTORS = len(MOTOR_CATALOG)
CAN_ID_TO_SLOT: Dict[int, int] = {cid: idx for idx, (cid, _, _) in enumerate(MOTOR_CATALOG)}
CAN_ID_TO_INFO: Dict[int, Tuple[str, str]] = {cid: (name, grp) for cid, name, grp in MOTOR_CATALOG}

SYNC_CHANNELS: Tuple[str, ...] = (
    "/leg/status",
    "/arm/status",
    "/waist/status",
    "/head/status",
    "/imu/status",
    "/livox/imu",
    "/hric/loc/pose",
    "/sbus_data/event",
    "/power/board/key_status",
    "/power/battery/status",
    "/power/board/status",
)
CHANNEL_TO_IDX: Dict[str, int] = {ch: i for i, ch in enumerate(SYNC_CHANNELS)}


def _header_stamp_ns(msg: Any) -> int:
    hdr = getattr(msg, "header", None)
    st = getattr(hdr, "stamp", None) if hdr is not None else getattr(msg, "stamp", None)
    if st is None:
        return 0
    return int(getattr(st, "sec", 0)) * 1_000_000_000 + int(getattr(st, "nanosec", 0))


def _quat_wxyz_to_euler_rad(w: float, x: float, y: float, z: float) -> Tuple[float, float, float]:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return 0.0, 0.0, 0.0
    w, x, y, z = w / n, x / n, y / n, z / n
    roll = math.atan2(2.0 * (w * x + y * z), 1.0 - 2.0 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2.0 * (w * y - z * x))))
    yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
    return roll, pitch, yaw


def _quat_tilt_deg(w: float, x: float, y: float, z: float) -> float:
    n = math.sqrt(w * w + x * x + y * y + z * z)
    if n < 1e-8:
        return float("nan")
    w, x, y, z = w / n, x / n, y / n, z / n
    cos_t = max(-1.0, min(1.0, 1.0 - 2.0 * (x * x + y * y)))
    return math.degrees(math.acos(cos_t))


def _safe_import_msg(type_str: str) -> Any:
    try:
        pkg, _, name = type_str.split("/")
        mod = __import__(f"{pkg}.msg", fromlist=[name])
        return getattr(mod, name)
    except Exception:
        return None


def _pick_qos_for_topic(node: Any, topic: str) -> Tuple[Any, str]:
    from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy

    pubs = node.get_publishers_info_by_topic(topic)
    rel = ReliabilityPolicy.BEST_EFFORT
    dur = DurabilityPolicy.VOLATILE
    if pubs:
        pq = pubs[0].qos_profile
        if pq.reliability == ReliabilityPolicy.RELIABLE:
            rel = ReliabilityPolicy.RELIABLE
        if pq.durability == DurabilityPolicy.TRANSIENT_LOCAL:
            dur = DurabilityPolicy.TRANSIENT_LOCAL
    qos = QoSProfile(
        reliability=rel,
        durability=dur,
        history=HistoryPolicy.KEEP_LAST,
        depth=10,
    )
    return qos, ("RELIABLE" if rel == ReliabilityPolicy.RELIABLE else "BEST_EFFORT")


def _build_ankle_solver() -> Tuple[Any, str]:
    try:
        from .parallel_ankle import ACTIVE_ANKLE_BACKEND, FuncSPTrans

        return FuncSPTrans(), ACTIVE_ANKLE_BACKEND
    except Exception:
        try:
            from common.parallel_ankle import ACTIVE_ANKLE_BACKEND, FuncSPTrans

            return FuncSPTrans(), ACTIVE_ANKLE_BACKEND
        except Exception:
            return None, "unavailable"


def default_telemetry_dir(base_dir: Optional[Path | str] = None, prefix: str = "run") -> Path:
    root = Path(base_dir) if base_dir else (Path(__file__).resolve().parents[2] / "output" / "telemetry")
    stamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    return root / f"{stamp}_{prefix}_{os.getpid()}"


class RobotTelemetryRecorder:
    """Strictly read-only ROS 2 telemetry collector + timestamp-synchronized recorder."""

    WATCH_SPECS: List[Tuple[str, str, str]] = [
        # High-rate motor kinematics & current (400 - 1000 Hz)
        ("/leg/status", "bodyctrl_msgs/msg/MotorStatusMsg", "motor"),
        ("/arm/status", "bodyctrl_msgs/msg/MotorStatusMsg", "motor"),
        ("/waist/status", "bodyctrl_msgs/msg/MotorStatusMsg", "motor"),
        ("/head/status", "bodyctrl_msgs/msg/MotorStatusMsg", "motor"),
        # Extended motor winding + MOSFET thermal status
        ("/leg/motor_status", "bodyctrl_msgs/msg/MotorStatusMsg1", "motor_temp"),
        ("/arm/motor_status", "bodyctrl_msgs/msg/MotorStatusMsg1", "motor_temp"),
        ("/waist/motor_status", "bodyctrl_msgs/msg/MotorStatusMsg1", "motor_temp"),
        ("/head/motor_status", "bodyctrl_msgs/msg/MotorStatusMsg1", "motor_temp"),
        # Multi-IMU (/imu/status already carries full quat+euler+gyro+acc at 500 Hz; skip duplicate /imu to save CPU)
        ("/imu/status", "bodyctrl_msgs/msg/Imu", "body_imu"),
        ("/livox/imu", "sensor_msgs/msg/Imu", "livox_imu"),
        # SLAM / Odometry
        ("/hric/loc/pose", "nav_msgs/msg/Odometry", "odom"),
        ("/hric/lidar_slam_debug/lidar_odometry", "nav_msgs/msg/Odometry", "lidar_odom"),
        # Power, battery, E-stop keys, remote, CPU temp, states, alarms
        ("/power/battery/status", "bodyctrl_msgs/msg/PowerBatteryStatus", "battery"),
        ("/power/board/status", "bodyctrl_msgs/msg/PowerStatus", "power_board"),
        ("/power/board/key_status", "bodyctrl_msgs/msg/PowerBoardKeyStatus", "power_key"),
        ("/sbus_data/event", "bodyctrl_msgs/msg/SbusData", "sbus"),
        ("/sbus_data", "sensor_msgs/msg/Joy", "joy"),
        ("/x86_temperature", "xsys_msgs/msg/X86CpuTemperature", "x86_temp"),
        ("/bodycontrol_state", "bodyctrl_msgs/msg/NodeState", "node_state"),
        ("/robotcontrol_state", "bodyctrl_msgs/msg/NodeState", "node_state"),
        ("/nvidia/node/status", "bodyctrl_msgs/msg/NodeState", "node_state"),
        ("/alarm", "bodyctrl_msgs/msg/Alarm", "alarm"),
        ("/leg/alarm", "bodyctrl_msgs/msg/Alarm", "alarm"),
        ("/arm/alarm", "bodyctrl_msgs/msg/Alarm", "alarm"),
    ]

    def __init__(
        self,
        node: Any,
        *,
        out_dir: Optional[Path | str] = None,
        enable_recording: bool = True,
        enable_dashboard: bool = False,
        chunk_frames: int = 250,
        mode: str = "readonly_probe",
        max_queue: int = 2048,
    ) -> None:
        self.node = node
        self.mode = str(mode)
        self.enable_recording = bool(enable_recording)
        self.enable_dashboard = bool(enable_dashboard)
        self.chunk_frames = max(0, int(chunk_frames))
        self.out_dir = Path(out_dir) if out_dir else default_telemetry_dir(prefix=mode)
        self.start_mono_ns = time.monotonic_ns()
        self.start_wall_ns = time.time_ns()
        self.start_iso = datetime.datetime.now().isoformat(timespec="seconds")

        self._lock = threading.Lock()
        self._ankle_solver, self._ankle_backend = _build_ankle_solver()

        # Topic health stats
        self.subs: List[Any] = []
        self.topic_qos: Dict[str, str] = {}
        self.topic_counts: Dict[str, int] = defaultdict(int)
        self.topic_first_ns: Dict[str, int] = {}
        self.topic_last_ns: Dict[str, int] = {}
        self.topic_last_wall_ns: Dict[str, int] = {}
        self.topic_last_ros_ns: Dict[str, int] = {}
        self.topic_clock_offset_ms: Dict[str, float] = {}

        # Latest-value atomic state arrays (updated in O(1) inside ROS callbacks)
        self._motor_seen = np.zeros(NUM_MOTORS, dtype=bool)
        self._motor_pos = np.full(NUM_MOTORS, np.nan, dtype=np.float64)
        self._motor_vel = np.full(NUM_MOTORS, np.nan, dtype=np.float64)
        self._motor_curr = np.full(NUM_MOTORS, np.nan, dtype=np.float64)
        self._motor_temp = np.full(NUM_MOTORS, np.nan, dtype=np.float64)
        self._motor_mos_temp = np.full(NUM_MOTORS, np.nan, dtype=np.float64)
        self._motor_err = np.zeros(NUM_MOTORS, dtype=np.int64)
        self._extra_motors: Dict[int, Dict[str, Any]] = {}

        self._imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._imu_euler = np.zeros(3, dtype=np.float64)
        self._imu_ang_vel = np.zeros(3, dtype=np.float64)
        self._imu_lin_acc = np.zeros(3, dtype=np.float64)
        self._imu_err = 0
        self._imu_frame = ""
        self._imu_seen = False

        self._std_imu_seen = False
        self._std_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._std_imu_acc = np.zeros(3, dtype=np.float64)

        self._livox_seen = False
        self._livox_ang_vel = np.zeros(3, dtype=np.float64)
        self._livox_lin_acc = np.zeros(3, dtype=np.float64)

        self._odom_seen = False
        self._odom_source = ""
        self._odom_pos = np.zeros(3, dtype=np.float64)
        self._odom_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._odom_lin_vel = np.zeros(3, dtype=np.float64)
        self._odom_ang_vel = np.zeros(3, dtype=np.float64)

        # Battery: [master_v, master_a, master_pct, master_pcb_c, little_v, little_pct]
        self._battery_seen = False
        self._battery_vec = np.full(6, np.nan, dtype=np.float64)
        # PowerBoard: [bus_v, leg_a_v, leg_b_v, arm_a_v, arm_b_v, waist_v, leg_a_a, leg_b_a, arm_a_a, arm_b_a, waist_a, head_a]
        self._power_board_seen = False
        self._power_board_vec = np.full(12, np.nan, dtype=np.float64)
        self._power_board_temps = np.full(5, np.nan, dtype=np.float64)  # waist, leg_a, leg_b, arm_a, arm_b
        self._power_board_ver = ("", "")
        # Power keys: [is_estop, is_remote_estop, is_power_on, is_shutting_down, is_battery_unlock, work_time]
        self._power_key_seen = False
        self._power_key_vec = np.zeros(6, dtype=np.int64)

        self._sbus_seen = False
        self._sbus_sticks = np.zeros(4, dtype=np.float64)
        self._sbus_buttons = np.zeros(8, dtype=np.int32)
        self._sbus_event = 0

        self._x86_temp_c = float("nan")
        self._node_states: Dict[str, int] = {}
        self._alarms: List[Dict[str, Any]] = []

        # Background synchronized recorder state
        self._queue: queue.Queue = queue.Queue(maxsize=max_queue)
        self._dropped_ticks = 0
        self._recorded_ticks = 0
        self._stop_ev = threading.Event()
        self._writer_thread: Optional[threading.Thread] = None
        self._records: List[Dict[str, Any]] = []
        self._chunk_files: List[Path] = []
        self._chunk_idx: int = 0
        self._last_ctrl_summary: Optional[Dict[str, Any]] = None
        self._last_pico_summary: Optional[Dict[str, Any]] = None
        self._recent_lock = threading.Lock()
        self._recent_frames: List[Dict[str, Any]] = []
        self._recent_seq: int = 0
        self._recent_max = 300  # 6 seconds @ 50 Hz for live dashboard plots
        self._csv_file: Any = None
        self._csv_writer: Any = None
        self._stopped = False

        self._setup_subscriptions()
        if self.enable_recording:
            self._start_writer()

    def _setup_subscriptions(self) -> None:
        for topic, type_str, kind in self.WATCH_SPECS:
            msg_cls = _safe_import_msg(type_str)
            if msg_cls is None:
                continue
            qos, rel_name = _pick_qos_for_topic(self.node, topic)
            self.topic_qos[topic] = rel_name
            sub = self.node.create_subscription(msg_cls, topic, self._make_cb(topic, kind), qos)
            self.subs.append(sub)

    def _make_cb(self, topic: str, kind: str) -> Any:
        def _cb(msg: Any) -> None:
            now_ns = time.monotonic_ns()
            wall_ns = time.time_ns()
            ros_ns = _header_stamp_ns(msg)
            with self._lock:
                self.topic_counts[topic] += 1
                if topic not in self.topic_first_ns:
                    self.topic_first_ns[topic] = now_ns
                self.topic_last_ns[topic] = now_ns
                self.topic_last_wall_ns[topic] = wall_ns
                if ros_ns > 0:
                    self.topic_last_ros_ns[topic] = ros_ns
                    self.topic_clock_offset_ms[topic] = (ros_ns - wall_ns) * 1e-6

                try:
                    if kind == "motor":
                        for st in getattr(msg, "status", []):
                            cid = int(st.name)
                            slot = CAN_ID_TO_SLOT.get(cid)
                            if slot is not None:
                                self._motor_seen[slot] = True
                                self._motor_pos[slot] = float(st.pos)
                                self._motor_vel[slot] = float(st.speed)
                                self._motor_curr[slot] = float(st.current)
                                self._motor_temp[slot] = float(st.temperature)
                                self._motor_err[slot] = int(st.error)
                            else:
                                self._extra_motors[cid] = {
                                    "id": cid,
                                    "topic": topic,
                                    "pos": float(st.pos),
                                    "speed": float(st.speed),
                                    "current": float(st.current),
                                    "temperature": float(st.temperature),
                                    "error": int(st.error),
                                }
                    elif kind == "motor_temp":
                        for st in getattr(msg, "status", []):
                            cid = int(st.name)
                            slot = CAN_ID_TO_SLOT.get(cid)
                            if slot is not None:
                                mt = float(getattr(st, "motortemperature", float("nan")))
                                mos = float(getattr(st, "mostemperature", float("nan")))
                                if math.isfinite(mt):
                                    self._motor_temp[slot] = mt
                                if math.isfinite(mos):
                                    self._motor_mos_temp[slot] = mos
                    elif kind == "body_imu":
                        q = msg.orientation
                        w_v = msg.angular_velocity
                        a_v = msg.linear_acceleration
                        eul = msg.euler
                        self._imu_seen = True
                        self._imu_frame = str(getattr(msg.header, "frame_id", ""))
                        self._imu_quat[:] = (float(q.w), float(q.x), float(q.y), float(q.z))
                        self._imu_euler[:] = (float(eul.roll), float(eul.pitch), float(eul.yaw))
                        self._imu_ang_vel[:] = (float(w_v.x), float(w_v.y), float(w_v.z))
                        self._imu_lin_acc[:] = (float(a_v.x), float(a_v.y), float(a_v.z))
                        self._imu_err = int(getattr(msg, "error", 0))
                    elif kind == "std_imu":
                        q = msg.orientation
                        a_v = msg.linear_acceleration
                        self._std_imu_seen = True
                        self._std_imu_quat[:] = (float(q.w), float(q.x), float(q.y), float(q.z))
                        self._std_imu_acc[:] = (float(a_v.x), float(a_v.y), float(a_v.z))
                    elif kind == "livox_imu":
                        w_v = msg.angular_velocity
                        a_v = msg.linear_acceleration
                        self._livox_seen = True
                        self._livox_ang_vel[:] = (float(w_v.x), float(w_v.y), float(w_v.z))
                        self._livox_lin_acc[:] = (float(a_v.x), float(a_v.y), float(a_v.z))
                    elif kind in ("odom", "lidar_odom"):
                        if kind == "odom" or not self._odom_seen:
                            p = msg.pose.pose.position
                            q = msg.pose.pose.orientation
                            lv = msg.twist.twist.linear
                            av = msg.twist.twist.angular
                            self._odom_seen = True
                            self._odom_source = topic
                            self._odom_pos[:] = (float(p.x), float(p.y), float(p.z))
                            self._odom_quat[:] = (float(q.w), float(q.x), float(q.y), float(q.z))
                            self._odom_lin_vel[:] = (float(lv.x), float(lv.y), float(lv.z))
                            self._odom_ang_vel[:] = (float(av.x), float(av.y), float(av.z))
                    elif kind == "battery":
                        self._battery_seen = True
                        self._battery_vec[:] = (
                            float(getattr(msg, "master_battery_voltage", float("nan"))),
                            float(getattr(msg, "master_battery_current", float("nan"))),
                            float(getattr(msg, "master_battery_power", float("nan"))),
                            float(getattr(msg, "master_battery_pcbtemp", float("nan"))),
                            float(getattr(msg, "little_battery_voltage", float("nan"))),
                            float(getattr(msg, "little_battery_power", float("nan"))),
                        )
                    elif kind == "power_board":
                        self._power_board_seen = True
                        self._power_board_vec[:] = (
                            float(getattr(msg, "bus_volt", float("nan"))),
                            float(getattr(msg, "leg_a_volt", float("nan"))),
                            float(getattr(msg, "leg_b_volt", float("nan"))),
                            float(getattr(msg, "arm_a_volt", float("nan"))),
                            float(getattr(msg, "arm_b_volt", float("nan"))),
                            float(getattr(msg, "waist_volt", float("nan"))),
                            float(getattr(msg, "leg_a_curr", float("nan"))),
                            float(getattr(msg, "leg_b_curr", float("nan"))),
                            float(getattr(msg, "arm_a_curr", float("nan"))),
                            float(getattr(msg, "arm_b_curr", float("nan"))),
                            float(getattr(msg, "waist_curr", float("nan"))),
                            float(getattr(msg, "head_curr", float("nan"))),
                        )
                        self._power_board_temps[:] = (
                            float(getattr(msg, "waist_temp", float("nan"))),
                            float(getattr(msg, "leg_a_temp", float("nan"))),
                            float(getattr(msg, "leg_b_temp", float("nan"))),
                            float(getattr(msg, "arm_a_temp", float("nan"))),
                            float(getattr(msg, "arm_b_temp", float("nan"))),
                        )
                        self._power_board_ver = (
                            str(getattr(msg, "software_version", "")),
                            str(getattr(msg, "hardware_version", "")),
                        )
                    elif kind == "power_key":
                        def _bval(field: str) -> int:
                            raw = getattr(msg, field, None)
                            if raw is None:
                                return 0
                            return int(bool(getattr(raw, "data", raw)))
                        self._power_key_seen = True
                        self._power_key_vec[:] = (
                            _bval("is_estop"),
                            _bval("is_remote_estop"),
                            _bval("is_power_on"),
                            _bval("is_shutting_down"),
                            _bval("is_battery_unlock"),
                            int(getattr(msg, "work_time", 0)),
                        )
                    elif kind == "sbus":
                        self._sbus_seen = True
                        self._sbus_sticks[:] = (float(msg.x1), float(msg.y1), float(msg.x2), float(msg.y2))
                        self._sbus_buttons[:] = tuple(int(getattr(msg, f"button_{k}")) for k in "abcdefgh")
                        self._sbus_event = int(msg.key_event_new)
                    elif kind == "joy":
                        if not self._sbus_seen and len(msg.axes) >= 4:
                            self._sbus_sticks[:] = [float(x) for x in msg.axes[:4]]
                    elif kind == "x86_temp":
                        self._x86_temp_c = float(getattr(msg, "x86_temperature", float("nan")))
                    elif kind == "node_state":
                        self._node_states[topic] = int(getattr(msg, "state", -1))
                    elif kind == "alarm":
                        self._alarms.append(
                            {
                                "t_mono_ns": now_ns,
                                "t_rel_s": round((now_ns - self.start_mono_ns) * 1e-9, 4),
                                "ros_stamp_ns": ros_ns,
                                "topic": topic,
                                "node_name": str(getattr(msg, "node_name", "")),
                                "error_code": int(getattr(msg, "error_code", 0)),
                                "level": int(getattr(msg, "level", 0)),
                                "description": str(getattr(msg, "description", "")),
                            }
                        )
                        if len(self._alarms) > 200:
                            self._alarms = self._alarms[-200:]
                except Exception as exc:
                    seen_errs = getattr(self, "_cb_error_topics", None)
                    if seen_errs is None:
                        seen_errs = set()
                        self._cb_error_topics = seen_errs
                    if topic not in seen_errs:
                        seen_errs.add(topic)
                        try:
                            self.node.get_logger().warn(f"[Telemetry] Ignoring callback error on {topic}: {exc}")
                        except Exception:
                            pass

        return _cb

    def _compute_parallel_ankle(
        self, pos: np.ndarray, vel: np.ndarray, curr: np.ndarray, seen: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
        """Compute serial ankle (l_pitch, l_roll, r_pitch, r_roll) from slots [4, 5, 10, 11]."""
        nan4 = np.full(4, np.nan, dtype=np.float64)
        slots = (4, 5, 10, 11)
        if self._ankle_solver is None or not all(bool(seen[s]) for s in slots):
            return nan4, nan4.copy(), nan4.copy(), False
        q_p = pos[list(slots)]
        qd_p = vel[list(slots)]
        tau_p = curr[list(slots)]
        if not (np.isfinite(q_p).all() and np.isfinite(qd_p).all() and np.isfinite(tau_p).all()):
            return nan4, nan4.copy(), nan4.copy(), False
        try:
            self._ankle_solver.set_p_est(q_p, qd_p, tau_p)
            self._ankle_solver.calcFK()
            self._ankle_solver.calcIK()
            ok, q_s, qd_s, tau_s = self._ankle_solver.get_s_state()
            if ok:
                return np.asarray(q_s, dtype=np.float64), np.asarray(qd_s, dtype=np.float64), np.asarray(tau_s, dtype=np.float64), True
        except Exception:
            pass
        return nan4, nan4.copy(), nan4.copy(), False

    def record_sync_tick(
        self,
        *,
        robot_data: Any = None,
        fsm_state_name: str = "READ_ONLY",
        fsm_state_id: int = -1,
        fsm_ms: float = 0.0,
        policy_infer_ms: float = 0.0,
        control_mode: int = -1,
        power_limit_stats: Optional[Dict[str, Any]] = None,
        sidecar: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """Capture one timestamp-synchronized frame across ALL sensors, commands & PICO teleop.

        When `enable_dashboard=False` (default headless blackbox mode), skips constructing the
        UI plot dictionary to minimize CPU/GC load.
        """
        t_mono_ns = time.monotonic_ns()
        t_wall_ns = time.time_ns()
        t_rel_s = (t_mono_ns - self.start_mono_ns) * 1e-9

        sc = sidecar or {}
        if sidecar is not None:
            if "fsm_state_name" in sc and fsm_state_name == "READ_ONLY":
                fsm_state_name = str(sc["fsm_state_name"])
            if "fsm_state_id" in sc and fsm_state_id == -1:
                fsm_state_id = int(sc["fsm_state_id"])
            if "fsm_ms" in sc and fsm_ms == 0.0:
                fsm_ms = float(sc["fsm_ms"])
            if "policy_infer_ms" in sc and policy_infer_ms == 0.0:
                policy_infer_ms = float(sc["policy_infer_ms"])
            if "control_mode" in sc and control_mode == -1:
                control_mode = int(sc["control_mode"])
            if power_limit_stats is None and sc.get("power_limit_stats"):
                power_limit_stats = sc["power_limit_stats"]

        ctrl_tick_seq = int(sc.get("tick_seq", 0))
        ctrl_t_mono_ns = int(sc.get("ctrl_t_mono_ns", 0))
        ctrl_t_wall_ns = int(sc.get("ctrl_t_wall_ns", 0))
        rx_mono_ns = int(sc.get("rx_mono_ns", 0))
        if ctrl_t_mono_ns > 0 and abs(t_mono_ns - ctrl_t_mono_ns) < 60_000_000_000:
            # Same-host monotonic clock: exact control-to-sensor skew in ms
            ctrl_skew_ms = (t_mono_ns - ctrl_t_mono_ns) * 1e-6
        elif rx_mono_ns > 0:
            # Cross-host sidecar (e.g. Thor -> laptop): local reception age in ms
            ctrl_skew_ms = (t_mono_ns - rx_mono_ns) * 1e-6
        else:
            ctrl_skew_ms = float("nan")

        with self._lock:
            seen = self._motor_seen.copy()
            m_pos = self._motor_pos.copy()
            m_vel = self._motor_vel.copy()
            m_curr = self._motor_curr.copy()
            m_temp = self._motor_temp.copy()
            m_mos = self._motor_mos_temp.copy()
            m_err = self._motor_err.copy()

            imu_q = self._imu_quat.copy()
            imu_eul = self._imu_euler.copy()
            imu_w = self._imu_ang_vel.copy()
            imu_a = self._imu_lin_acc.copy()
            imu_err = int(self._imu_err)

            livox_w = self._livox_ang_vel.copy()
            livox_a = self._livox_lin_acc.copy()

            odom_p = self._odom_pos.copy()
            odom_q = self._odom_quat.copy()
            odom_lv = self._odom_lin_vel.copy()
            odom_av = self._odom_ang_vel.copy()

            bat = self._battery_vec.copy()
            pboard = self._power_board_vec.copy()
            pboard_t = self._power_board_temps.copy()
            pkey = self._power_key_vec.copy()
            sbus_st = self._sbus_sticks.copy()
            sbus_bt = self._sbus_buttons.copy()
            x86_t = float(self._x86_temp_c)

            ch_ros_ns = np.zeros(len(SYNC_CHANNELS), dtype=np.int64)
            ch_recv_mono_ns = np.zeros(len(SYNC_CHANNELS), dtype=np.int64)
            ch_age_ms = np.full(len(SYNC_CHANNELS), np.nan, dtype=np.float64)
            for idx, ch in enumerate(SYNC_CHANNELS):
                ch_ros_ns[idx] = int(self.topic_last_ros_ns.get(ch, 0))
                last_ns = self.topic_last_ns.get(ch)
                if last_ns is not None:
                    ch_recv_mono_ns[idx] = int(last_ns)
                    ch_age_ms[idx] = (t_mono_ns - last_ns) * 1e-6

        m_rpm = m_vel * RAD_S_TO_RPM
        ank_s_pos, ank_s_vel, ank_s_tau, ank_ok = self._compute_parallel_ankle(m_pos, m_vel, m_curr, seen)

        cmd_q_d_s = np.full(29, np.nan, dtype=np.float64)
        cmd_q_d_p = np.full(29, np.nan, dtype=np.float64)
        cmd_tau_d_p = np.full(29, np.nan, dtype=np.float64)
        if robot_data is not None:
            try:
                cmd_q_d_s[:] = np.asarray(robot_data.q_d_s_[6:35], dtype=np.float64)
                cmd_q_d_p[:] = np.asarray(robot_data.q_d_p_[6:35], dtype=np.float64)
                cmd_tau_d_p[:] = np.asarray(robot_data.tau_d_p_[6:35], dtype=np.float64)
            except Exception:
                pass
        elif "cmd_q_d_s" in sc:
            try:
                cmd_q_d_s[:] = np.asarray(sc["cmd_q_d_s"], dtype=np.float64).reshape(29)
                cmd_q_d_p[:] = np.asarray(sc["cmd_q_d_p"], dtype=np.float64).reshape(29)
                cmd_tau_d_p[:] = np.asarray(sc["cmd_tau_d_p"], dtype=np.float64).reshape(29)
            except Exception:
                pass

        # Power-limiter structured arrays
        pl_dict = dict(power_limit_stats) if power_limit_stats else {}
        pl_active_b = bool(pl_dict.get("active", False))
        pl_clipped_b = bool(pl_dict.get("clipped", False))
        pl_alpha_f = float(pl_dict["alpha"]) if pl_dict.get("alpha") is not None else float("nan")
        pl_br_alpha_f = float(pl_dict["branch_alpha"]) if pl_dict.get("branch_alpha") is not None else float("nan")
        pl_p_before_f = float(pl_dict["p_before_w"]) if pl_dict.get("p_before_w") is not None else float("nan")
        pl_p_after_f = float(pl_dict["p_after_w"]) if pl_dict.get("p_after_w") is not None else float("nan")
        pl_peak_f = float(pl_dict["peak_power_w"]) if pl_dict.get("peak_power_w") is not None else float("nan")
        pl_br_curr = np.full(5, np.nan, dtype=np.float64)
        raw_br = pl_dict.get("branch_currents_a")
        if isinstance(raw_br, dict):
            for bi, bk in enumerate(("left_leg", "right_leg", "waist", "left_arm", "right_arm")):
                if raw_br.get(bk) is not None:
                    pl_br_curr[bi] = float(raw_br[bk])
        elif raw_br is not None:
            arr_br = np.asarray(raw_br, dtype=np.float64).ravel()
            pl_br_curr[: min(5, arr_br.size)] = arr_br[: min(5, arr_br.size)]

        # Optional ScaleBFM + PICO full 14-link & timestamp snapshot
        ps = sc.get("pico_state") or {}
        pico_connected = bool(ps.get("connected", False))
        pico_paused = bool(ps.get("teleop_paused", False))
        pico_t_mono_ns = int(ps.get("pico_t_mono_ns", 0))
        pico_t_wall_ns = int(ps.get("pico_t_wall_ns", 0))
        pico_age_ms = float(ps.get("pico_age_ms", float("nan")))
        pico_retarget_ms = float(ps.get("retarget_ms", float("nan")))
        pico_ref_pelvis_z = float(ps.get("ref_pelvis_z", float("nan")))
        pico_blend_u = float(ps.get("blend_u", float("nan")))
        pico_right_a_seq = int(ps.get("right_a_seq", 0))
        pico_valid = np.zeros(14, dtype=bool)
        if ps.get("valid_mask") is not None:
            try:
                pico_valid[:] = np.asarray(ps["valid_mask"], dtype=bool).reshape(14)
            except Exception:
                pass
        pico_ret_pos = np.full((14, 3), np.nan, dtype=np.float32)
        pico_ret_quat = np.full((14, 4), np.nan, dtype=np.float32)
        pico_raw_pos = np.full((14, 3), np.nan, dtype=np.float32)
        pico_raw_quat = np.full((14, 4), np.nan, dtype=np.float32)
        if ps.get("ret_pos_w") is not None:
            pico_ret_pos[:] = np.asarray(ps["ret_pos_w"], dtype=np.float32).reshape(14, 3)
        if ps.get("ret_quat_wxyz") is not None:
            pico_ret_quat[:] = np.asarray(ps["ret_quat_wxyz"], dtype=np.float32).reshape(14, 4)
        if ps.get("raw_pos") is not None:
            pico_raw_pos[:] = np.asarray(ps["raw_pos"], dtype=np.float32).reshape(14, 3)
        if ps.get("raw_quat_wxyz") is not None:
            pico_raw_quat[:] = np.asarray(ps["raw_quat_wxyz"], dtype=np.float32).reshape(14, 4)

        frame = {
            "t_mono_ns": t_mono_ns,
            "t_wall_ns": t_wall_ns,
            "t_rel_s": t_rel_s,
            "ctrl_tick_seq": ctrl_tick_seq,
            "ctrl_t_mono_ns": ctrl_t_mono_ns,
            "ctrl_t_wall_ns": ctrl_t_wall_ns,
            "ctrl_skew_ms": ctrl_skew_ms,
            "motor_pos_rad": m_pos,
            "motor_vel_rad_s": m_vel,
            "motor_rpm": m_rpm,
            "motor_current_a": m_curr,
            "motor_temp_c": m_temp,
            "motor_mos_temp_c": m_mos,
            "motor_error": m_err,
            "ankle_serial_pos_rad": ank_s_pos,
            "ankle_serial_vel_rad_s": ank_s_vel,
            "ankle_serial_tau_nm": ank_s_tau,
            "ankle_fk_ok": ank_ok,
            "imu_quat_wxyz": imu_q,
            "imu_euler_rad": imu_eul,
            "imu_ang_vel_rad_s": imu_w,
            "imu_lin_acc_m_s2": imu_a,
            "imu_error": imu_err,
            "livox_ang_vel_rad_s": livox_w,
            "livox_lin_acc_g": livox_a,
            "odom_pos_xyz": odom_p,
            "odom_quat_wxyz": odom_q,
            "odom_lin_vel_xyz": odom_lv,
            "odom_ang_vel_xyz": odom_av,
            "battery": bat,
            "power_board": pboard,
            "power_board_temps_c": pboard_t,
            "power_keys": pkey,
            "sbus_sticks": sbus_st,
            "sbus_buttons": sbus_bt,
            "x86_temp_c": x86_t,
            "channel_ros_stamp_ns": ch_ros_ns,
            "channel_recv_mono_ns": ch_recv_mono_ns,
            "channel_age_ms": ch_age_ms,
            "cmd_q_d_s": cmd_q_d_s,
            "cmd_q_d_p": cmd_q_d_p,
            "cmd_tau_d_p": cmd_tau_d_p,
            "fsm_state_name": str(fsm_state_name),
            "fsm_state_id": int(fsm_state_id),
            "fsm_ms": float(fsm_ms),
            "policy_infer_ms": float(policy_infer_ms),
            "control_mode": int(control_mode),
            "power_limit_stats": pl_dict,
            "pl_active": pl_active_b,
            "pl_clipped": pl_clipped_b,
            "pl_alpha": pl_alpha_f,
            "pl_branch_alpha": pl_br_alpha_f,
            "pl_p_before_w": pl_p_before_f,
            "pl_p_after_w": pl_p_after_f,
            "pl_peak_w": pl_peak_f,
            "pl_branch_curr_a": pl_br_curr,
            "pico_connected": pico_connected,
            "pico_teleop_paused": pico_paused,
            "pico_t_mono_ns": pico_t_mono_ns,
            "pico_t_wall_ns": pico_t_wall_ns,
            "pico_age_ms": pico_age_ms,
            "pico_retarget_ms": pico_retarget_ms,
            "pico_ref_pelvis_z": pico_ref_pelvis_z,
            "pico_blend_u": pico_blend_u,
            "pico_right_a_seq": pico_right_a_seq,
            "pico_valid_mask": pico_valid,
            "pico_ret_pos_w": pico_ret_pos,
            "pico_ret_quat_wxyz": pico_ret_quat,
            "pico_raw_pos": pico_raw_pos,
            "pico_raw_quat_wxyz": pico_raw_quat,
        }

        if ctrl_tick_seq > 0 or fsm_state_id >= 0:
            self._last_ctrl_summary = {
                "tick_seq": ctrl_tick_seq,
                "fsm_state": str(fsm_state_name),
                "fsm_state_id": int(fsm_state_id),
                "control_mode": int(control_mode),
                "fsm_ms": round(float(fsm_ms), 2),
                "policy_infer_ms": round(float(policy_infer_ms), 2),
                "ctrl_skew_ms": round(float(ctrl_skew_ms), 2) if math.isfinite(ctrl_skew_ms) else None,
                "pl_p_before_w": round(pl_p_before_f, 1) if math.isfinite(pl_p_before_f) else None,
                "pl_p_after_w": round(pl_p_after_f, 1) if math.isfinite(pl_p_after_f) else None,
                "pl_alpha": round(pl_alpha_f, 4) if math.isfinite(pl_alpha_f) else None,
            }
        if ps:
            self._last_pico_summary = {
                "connected": pico_connected,
                "teleop_paused": pico_paused,
                "blend_mode": str(ps.get("blend_mode", "")),
                "pico_age_ms": round(pico_age_ms, 2) if math.isfinite(pico_age_ms) else None,
                "retarget_ms": round(pico_retarget_ms, 2) if math.isfinite(pico_retarget_ms) else None,
                "ref_pelvis_z": round(pico_ref_pelvis_z, 3) if math.isfinite(pico_ref_pelvis_z) else None,
                "right_a_seq": pico_right_a_seq,
                "valid_links": int(np.count_nonzero(pico_valid)),
            }

        if self.enable_recording and not self._stopped:
            try:
                self._queue.put_nowait(frame)
            except queue.Full:
                self._dropped_ticks += 1

        if not self.enable_dashboard:
            return frame

        # Compact live plot point for optional web dashboard (only constructed when UI enabled)
        q = frame["imu_quat_wxyz"]
        eul = frame["imu_euler_rad"]
        ank = frame["ankle_serial_pos_rad"]
        rpm = frame["motor_rpm"]
        curr = frame["motor_current_a"]
        mtemp = frame["motor_temp_c"]
        mos = frame["motor_mos_temp_c"]
        age = frame["channel_age_ms"]
        pt = {
            "t": round(float(t_rel_s), 3),
            "fsm": frame["fsm_state_name"],
            "fsm_ms": round(float(fsm_ms), 2),
            "infer_ms": round(float(policy_infer_ms), 2),
            "ctrl_skew": round(float(ctrl_skew_ms), 2) if math.isfinite(ctrl_skew_ms) else None,
            "pico_age": round(float(pico_age_ms), 2) if math.isfinite(pico_age_ms) else None,
            "pico_z": round(float(pico_ref_pelvis_z), 3) if math.isfinite(pico_ref_pelvis_z) else None,
            "pl_w": round(float(pl_p_after_f), 1) if math.isfinite(pl_p_after_f) else None,
            "roll": round(math.degrees(float(eul[0])), 2),
            "pitch": round(math.degrees(float(eul[1])), 2),
            "yaw": round(math.degrees(float(eul[2])), 2),
            "tilt": round(_quat_tilt_deg(q[0], q[1], q[2], q[3]), 2),
            "wx": round(float(frame["imu_ang_vel_rad_s"][0]), 3),
            "wy": round(float(frame["imu_ang_vel_rad_s"][1]), 3),
            "wz": round(float(frame["imu_ang_vel_rad_s"][2]), 3),
            "l_ap": round(math.degrees(float(ank[0])), 2) if math.isfinite(ank[0]) else None,
            "l_ar": round(math.degrees(float(ank[1])), 2) if math.isfinite(ank[1]) else None,
            "r_ap": round(math.degrees(float(ank[2])), 2) if math.isfinite(ank[2]) else None,
            "r_ar": round(math.degrees(float(ank[3])), 2) if math.isfinite(ank[3]) else None,
            "max_rpm": round(float(np.nanmax(np.abs(rpm))), 2) if np.isfinite(rpm).any() else 0.0,
            "max_curr": round(float(np.nanmax(np.abs(curr))), 2) if np.isfinite(curr).any() else 0.0,
            "max_temp": round(float(np.nanmax(mtemp)), 1) if np.isfinite(mtemp).any() else 0.0,
            "max_mos": round(float(np.nanmax(mos)), 1) if np.isfinite(mos).any() else 0.0,
            "odom": [round(float(x), 4) for x in frame["odom_pos_xyz"]],
            "leg_age": round(float(age[CHANNEL_TO_IDX["/leg/status"]]), 2) if math.isfinite(age[CHANNEL_TO_IDX["/leg/status"]]) else None,
            "imu_age": round(float(age[CHANNEL_TO_IDX["/imu/status"]]), 2) if math.isfinite(age[CHANNEL_TO_IDX["/imu/status"]]) else None,
            "pos": [round(float(x), 4) if math.isfinite(x) else None for x in frame["motor_pos_rad"]],
            "rpm": [round(float(x), 2) if math.isfinite(x) else None for x in rpm],
            "curr": [round(float(x), 2) if math.isfinite(x) else None for x in curr],
        }
        with self._recent_lock:
            self._recent_seq += 1
            pt["seq"] = self._recent_seq
            self._recent_frames.append(pt)
            if len(self._recent_frames) > self._recent_max:
                del self._recent_frames[: len(self._recent_frames) - self._recent_max]
        return frame

    def get_recent_history(self, limit: int = 250, since_seq: int = 0) -> List[Dict[str, Any]]:
        """Return synchronized 50 Hz plot frames; pass `since_seq` for ultra-light delta SSE."""
        with self._recent_lock:
            if since_seq > 0:
                delta = [p for p in self._recent_frames if int(p.get("seq", 0)) > since_seq]
                return delta[-limit:] if (limit > 0 and len(delta) > limit) else delta
            if limit <= 0 or limit >= len(self._recent_frames):
                return list(self._recent_frames)
            return list(self._recent_frames[-limit:])

    def _start_writer(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        csv_path = self.out_dir / "synced_summary.csv"
        self._csv_file = csv_path.open("w", newline="", encoding="utf-8")
        self._csv_writer = csv.writer(self._csv_file)
        self._csv_writer.writerow(
            [
                "t_rel_s",
                "t_wall_ns",
                "leg_ros_stamp_ns",
                "imu_ros_stamp_ns",
                "leg_age_ms",
                "arm_age_ms",
                "waist_age_ms",
                "imu_age_ms",
                "odom_age_ms",
                "fsm_state",
                "fsm_ms",
                "policy_infer_ms",
                "imu_roll_deg",
                "imu_pitch_deg",
                "imu_yaw_deg",
                "imu_tilt_deg",
                "imu_wx",
                "imu_wy",
                "imu_wz",
                "imu_acc_z",
                "l_ankle_pitch_deg",
                "l_ankle_roll_deg",
                "r_ankle_pitch_deg",
                "r_ankle_roll_deg",
                "max_abs_rpm",
                "max_abs_curr_a",
                "max_motor_temp_c",
                "max_mos_temp_c",
                "motor_err_count",
                "odom_x",
                "odom_y",
                "odom_z",
                "is_estop",
                "is_remote_estop",
                "is_power_on",
                "battery_v",
                "battery_a",
                "battery_pct",
                "bus_volt_v",
                "branch_leg_a_a",
                "branch_leg_b_a",
                "branch_arm_a_a",
                "branch_arm_b_a",
                "branch_waist_a",
                "branch_head_a",
                "top1_curr_id",
                "top1_curr_a",
                "top1_curr_rpm",
                "top2_curr_id",
                "top2_curr_a",
                "top2_curr_rpm",
                "pl_active",
                "pl_clipped",
                "pl_alpha",
                "pl_p_before_w",
                "pl_p_after_w",
                "pl_peak_w",
                "x86_temp_c",
                "ctrl_tick_seq",
                "ctrl_skew_ms",
                "pico_connected",
                "pico_teleop_paused",
                "pico_age_ms",
                "pico_retarget_ms",
                "pico_ref_pelvis_z",
                "pico_right_a_seq",
                "pl_branch_alpha",
            ]
        )
        self._writer_thread = threading.Thread(target=self._writer_loop, name="xmimic-telemetry-writer", daemon=True)
        self._writer_thread.start()

    def _write_csv_row(self, f: Dict[str, Any]) -> None:
        if self._csv_writer is None:
            return
        q = f["imu_quat_wxyz"]
        eul = f["imu_euler_rad"]
        ank = f["ankle_serial_pos_rad"]
        rpm = f["motor_rpm"]
        curr = f["motor_current_a"]
        mtemp = f["motor_temp_c"]
        mos = f["motor_mos_temp_c"]
        age = f["channel_age_ms"]
        ros = f["channel_ros_stamp_ns"]
        pk = f["power_keys"]

        def _nanmax_abs(a: np.ndarray) -> float:
            v = a[np.isfinite(a)]
            return float(np.max(np.abs(v))) if v.size else float("nan")

        def _nanmax(a: np.ndarray) -> float:
            v = a[np.isfinite(a)]
            return float(np.max(v)) if v.size else float("nan")

        def _fmt_f(val: float, digits: int = 2) -> str:
            return f"{val:.{digits}f}" if math.isfinite(val) else ""

        def _fmt_pl(pl_dict: Dict[str, Any], key: str, digits: int = 1) -> str:
            raw = pl_dict.get(key)
            if raw is None:
                return ""
            val = float(raw)
            return f"{val:.{digits}f}" if math.isfinite(val) else ""

        finite_curr_idx = np.flatnonzero(np.isfinite(curr))
        if finite_curr_idx.size > 0:
            order = finite_curr_idx[np.argsort(-np.abs(curr[finite_curr_idx]))]
            i1 = int(order[0])
            top1_id, top1_a, top1_rpm = str(MOTOR_CATALOG[i1][0]), _fmt_f(float(curr[i1]), 2), _fmt_f(float(rpm[i1]), 1)
            if order.size > 1:
                i2 = int(order[1])
                top2_id, top2_a, top2_rpm = str(MOTOR_CATALOG[i2][0]), _fmt_f(float(curr[i2]), 2), _fmt_f(float(rpm[i2]), 1)
            else:
                top2_id, top2_a, top2_rpm = "", "", ""
        else:
            top1_id = top1_a = top1_rpm = top2_id = top2_a = top2_rpm = ""

        pb = f["power_board"]
        pl = f.get("power_limit_stats") or {}
        pl_active = "1" if pl.get("active") else "0"
        pl_clipped = "1" if pl.get("clipped") else "0"
        pl_alpha = _fmt_pl(pl, "alpha", 4)
        pl_p_before = _fmt_pl(pl, "p_before_w", 1)
        pl_p_after = _fmt_pl(pl, "p_after_w", 1)
        pl_peak = _fmt_pl(pl, "peak_power_w", 1)

        self._csv_writer.writerow(
            [
                f"{f['t_rel_s']:.4f}",
                int(f["t_wall_ns"]),
                int(ros[CHANNEL_TO_IDX["/leg/status"]]),
                int(ros[CHANNEL_TO_IDX["/imu/status"]]),
                f"{age[CHANNEL_TO_IDX['/leg/status']]:.2f}",
                f"{age[CHANNEL_TO_IDX['/arm/status']]:.2f}",
                f"{age[CHANNEL_TO_IDX['/waist/status']]:.2f}",
                f"{age[CHANNEL_TO_IDX['/imu/status']]:.2f}",
                f"{age[CHANNEL_TO_IDX['/hric/loc/pose']]:.2f}",
                f["fsm_state_name"],
                f"{f['fsm_ms']:.3f}",
                f"{f['policy_infer_ms']:.3f}",
                f"{math.degrees(eul[0]):.2f}",
                f"{math.degrees(eul[1]):.2f}",
                f"{math.degrees(eul[2]):.2f}",
                f"{_quat_tilt_deg(q[0], q[1], q[2], q[3]):.2f}",
                f"{f['imu_ang_vel_rad_s'][0]:.4f}",
                f"{f['imu_ang_vel_rad_s'][1]:.4f}",
                f"{f['imu_ang_vel_rad_s'][2]:.4f}",
                f"{f['imu_lin_acc_m_s2'][2]:.4f}",
                f"{math.degrees(ank[0]):.2f}" if math.isfinite(ank[0]) else "",
                f"{math.degrees(ank[1]):.2f}" if math.isfinite(ank[1]) else "",
                f"{math.degrees(ank[2]):.2f}" if math.isfinite(ank[2]) else "",
                f"{math.degrees(ank[3]):.2f}" if math.isfinite(ank[3]) else "",
                f"{_nanmax_abs(rpm):.2f}",
                f"{_nanmax_abs(curr):.2f}",
                f"{_nanmax(mtemp):.1f}",
                f"{_nanmax(mos):.1f}",
                int(np.count_nonzero(f["motor_error"])),
                f"{f['odom_pos_xyz'][0]:.4f}",
                f"{f['odom_pos_xyz'][1]:.4f}",
                f"{f['odom_pos_xyz'][2]:.4f}",
                int(pk[0]),
                int(pk[1]),
                int(pk[2]),
                f"{f['battery'][0]:.2f}" if math.isfinite(f["battery"][0]) else "",
                _fmt_f(float(f["battery"][1]), 2),
                f"{f['battery'][2]:.1f}" if math.isfinite(f["battery"][2]) else "",
                f"{pb[0]:.2f}" if math.isfinite(pb[0]) else "",
                _fmt_f(float(pb[6]), 2),
                _fmt_f(float(pb[7]), 2),
                _fmt_f(float(pb[8]), 2),
                _fmt_f(float(pb[9]), 2),
                _fmt_f(float(pb[10]), 2),
                _fmt_f(float(pb[11]), 2),
                top1_id,
                top1_a,
                top1_rpm,
                top2_id,
                top2_a,
                top2_rpm,
                pl_active,
                pl_clipped,
                pl_alpha,
                pl_p_before,
                pl_p_after,
                pl_peak,
                f"{f['x86_temp_c']:.2f}" if math.isfinite(f["x86_temp_c"]) else "",
                str(int(f.get("ctrl_tick_seq", 0))),
                _fmt_f(float(f.get("ctrl_skew_ms", float("nan"))), 2),
                "1" if f.get("pico_connected") else "0",
                "1" if f.get("pico_teleop_paused") else "0",
                _fmt_f(float(f.get("pico_age_ms", float("nan"))), 2),
                _fmt_f(float(f.get("pico_retarget_ms", float("nan"))), 2),
                _fmt_f(float(f.get("pico_ref_pelvis_z", float("nan"))), 3),
                str(int(f.get("pico_right_a_seq", 0))),
                _fmt_pl(pl, "branch_alpha", 4),
            ]
        )

    @staticmethod
    def _pack_records_to_arrays(records: List[Dict[str, Any]]) -> Dict[str, np.ndarray]:
        arrays: Dict[str, np.ndarray] = {}
        scalar_keys = (
            "t_mono_ns",
            "t_wall_ns",
            "t_rel_s",
            "ctrl_tick_seq",
            "ctrl_t_mono_ns",
            "ctrl_t_wall_ns",
            "ctrl_skew_ms",
            "imu_error",
            "x86_temp_c",
            "fsm_state_id",
            "fsm_ms",
            "policy_infer_ms",
            "control_mode",
            "ankle_fk_ok",
            "pl_active",
            "pl_clipped",
            "pl_alpha",
            "pl_branch_alpha",
            "pl_p_before_w",
            "pl_p_after_w",
            "pl_peak_w",
            "pico_connected",
            "pico_teleop_paused",
            "pico_t_mono_ns",
            "pico_t_wall_ns",
            "pico_age_ms",
            "pico_retarget_ms",
            "pico_ref_pelvis_z",
            "pico_blend_u",
            "pico_right_a_seq",
        )
        vec_keys = (
            "motor_pos_rad",
            "motor_vel_rad_s",
            "motor_rpm",
            "motor_current_a",
            "motor_temp_c",
            "motor_mos_temp_c",
            "motor_error",
            "ankle_serial_pos_rad",
            "ankle_serial_vel_rad_s",
            "ankle_serial_tau_nm",
            "imu_quat_wxyz",
            "imu_euler_rad",
            "imu_ang_vel_rad_s",
            "imu_lin_acc_m_s2",
            "livox_ang_vel_rad_s",
            "livox_lin_acc_g",
            "odom_pos_xyz",
            "odom_quat_wxyz",
            "odom_lin_vel_xyz",
            "odom_ang_vel_xyz",
            "battery",
            "power_board",
            "power_board_temps_c",
            "power_keys",
            "sbus_sticks",
            "sbus_buttons",
            "channel_ros_stamp_ns",
            "channel_recv_mono_ns",
            "channel_age_ms",
            "cmd_q_d_s",
            "cmd_q_d_p",
            "cmd_tau_d_p",
            "pl_branch_curr_a",
            "pico_valid_mask",
            "pico_ret_pos_w",
            "pico_ret_quat_wxyz",
            "pico_raw_pos",
            "pico_raw_quat_wxyz",
        )
        for k in scalar_keys:
            arrays[k] = np.asarray([r[k] for r in records])
        for k in vec_keys:
            arrays[k] = np.stack([r[k] for r in records], axis=0)
        arrays["fsm_state_name"] = np.asarray([r["fsm_state_name"] for r in records], dtype=object)
        return arrays

    def _flush_chunk(self) -> None:
        if not self._records:
            return
        chunk_dir = self.out_dir / "chunks"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        chunk_path = chunk_dir / f"part_{self._chunk_idx:05d}.npz"
        arrays = self._pack_records_to_arrays(self._records)
        np.savez(chunk_path, **arrays)
        self._chunk_files.append(chunk_path)
        self._chunk_idx += 1
        self._records.clear()

    def _writer_loop(self) -> None:
        last_flush = time.monotonic()
        dirty = False
        while not self._stop_ev.is_set() or not self._queue.empty():
            try:
                frame = self._queue.get(timeout=0.1)
            except queue.Empty:
                if dirty and self._csv_file is not None and time.monotonic() - last_flush >= 0.2:
                    self._csv_file.flush()
                    last_flush = time.monotonic()
                    dirty = False
                continue
            self._records.append(frame)
            self._write_csv_row(frame)
            self._recorded_ticks += 1
            dirty = True
            if self.chunk_frames > 0 and len(self._records) >= self.chunk_frames:
                try:
                    self._flush_chunk()
                except Exception:
                    pass
            now = time.monotonic()
            if now - last_flush >= 0.2 and self._csv_file is not None:
                self._csv_file.flush()
                last_flush = now
                dirty = False

    def snapshot_summary(self) -> Dict[str, Any]:
        """Return a structured summary of current live telemetry & topic health."""
        now_ns = time.monotonic_ns()
        with self._lock:
            topic_stats = {}
            for topic, _, _ in self.WATCH_SPECS:
                cnt = self.topic_counts.get(topic, 0)
                if cnt == 0:
                    continue
                dt_s = max((self.topic_last_ns[topic] - self.topic_first_ns[topic]) * 1e-9, 1e-6)
                hz = (cnt - 1) / dt_s if cnt > 1 else 0.0
                age_ms = (now_ns - self.topic_last_ns[topic]) * 1e-6
                # Rate-aware health: a 1 Hz topic naturally has age_ms up to ~1000 ms between ticks!
                expected_period_ms = (1000.0 / hz) if hz >= 0.2 else 2000.0
                ok_thresh = max(2.5 * expected_period_ms, 60.0)
                warn_thresh = max(6.0 * expected_period_ms, 250.0)
                if age_ms <= ok_thresh:
                    health = "ok"
                elif age_ms <= warn_thresh:
                    health = "warn"
                else:
                    health = "stale"
                clk_off = self.topic_clock_offset_ms.get(topic)
                topic_stats[topic] = {
                    "count": cnt,
                    "hz": round(hz, 1),
                    "period_ms": round(expected_period_ms, 1),
                    "age_ms": round(age_ms, 2),
                    "health": health,
                    "ros_stamp_ns": int(self.topic_last_ros_ns.get(topic, 0)),
                    "clock_offset_ms": round(float(clk_off), 2) if clk_off is not None else None,
                    "qos": self.topic_qos.get(topic, "?"),
                }

            motors = []
            for idx, (cid, name, grp) in enumerate(MOTOR_CATALOG):
                if not self._motor_seen[idx]:
                    continue
                vel = float(self._motor_vel[idx])
                motors.append(
                    {
                        "id": cid,
                        "name": name,
                        "group": grp,
                        "pos_rad": float(self._motor_pos[idx]),
                        "pos_deg": math.degrees(float(self._motor_pos[idx])),
                        "vel_rad_s": vel,
                        "rpm": vel * RAD_S_TO_RPM,
                        "current_a": float(self._motor_curr[idx]),
                        "temp_c": float(self._motor_temp[idx]),
                        "mos_temp_c": float(self._motor_mos_temp[idx]),
                        "error": int(self._motor_err[idx]),
                    }
                )

            ank_pos, ank_vel, ank_tau, ank_ok = self._compute_parallel_ankle(
                self._motor_pos, self._motor_vel, self._motor_curr, self._motor_seen
            )
            parallel_ankle = None
            if ank_ok:
                parallel_ankle = {
                    "backend": self._ankle_backend,
                    "raw_parallel_rad": [round(float(self._motor_pos[s]), 4) for s in (4, 5, 10, 11)],
                    "serial_pos_rad": [round(float(x), 4) for x in ank_pos],
                    "serial_pos_deg": [round(math.degrees(float(x)), 2) for x in ank_pos],
                    "serial_vel_rad_s": [round(float(x), 4) for x in ank_vel],
                }

            imu_info = None
            if self._imu_seen:
                q = self._imu_quat
                eul_q = _quat_wxyz_to_euler_rad(q[0], q[1], q[2], q[3])
                imu_info = {
                    "frame_id": self._imu_frame,
                    "quat_wxyz": [round(float(x), 5) for x in q],
                    "quat_norm": round(float(np.linalg.norm(q)), 5),
                    "euler_deg": [round(math.degrees(float(x)), 2) for x in self._imu_euler],
                    "quat_euler_deg": [round(math.degrees(x), 2) for x in eul_q],
                    "tilt_deg": round(_quat_tilt_deg(q[0], q[1], q[2], q[3]), 2),
                    "ang_vel_rad_s": [round(float(x), 4) for x in self._imu_ang_vel],
                    "lin_acc_m_s2": [round(float(x), 4) for x in self._imu_lin_acc],
                    "acc_norm_m_s2": round(float(np.linalg.norm(self._imu_lin_acc)), 3),
                    "error": int(self._imu_err),
                }

            livox_info = None
            if self._livox_seen:
                livox_info = {
                    "ang_vel_rad_s": [round(float(x), 4) for x in self._livox_ang_vel],
                    "lin_acc_g": [round(float(x), 4) for x in self._livox_lin_acc],
                    "acc_norm_g": round(float(np.linalg.norm(self._livox_lin_acc)), 3),
                }

            odom_info = None
            if self._odom_seen:
                q = self._odom_quat
                eul = _quat_wxyz_to_euler_rad(q[0], q[1], q[2], q[3])
                odom_info = {
                    "source": self._odom_source,
                    "pos_xyz": [round(float(x), 4) for x in self._odom_pos],
                    "euler_deg": [round(math.degrees(x), 2) for x in eul],
                    "lin_vel_xyz": [round(float(x), 4) for x in self._odom_lin_vel],
                }

            power_keys = None
            if self._power_key_seen:
                pk = self._power_key_vec
                power_keys = {
                    "is_estop": bool(pk[0]),
                    "is_remote_estop": bool(pk[1]),
                    "is_power_on": bool(pk[2]),
                    "is_shutting_down": bool(pk[3]),
                    "is_battery_unlock": bool(pk[4]),
                    "work_time": int(pk[5]),
                }

            battery = None
            if self._battery_seen:
                b = self._battery_vec
                battery = {
                    "master_voltage_v": round(float(b[0]), 2),
                    "master_current_a": round(float(b[1]), 2),
                    "master_power_pct": round(float(b[2]), 1),
                    "master_pcb_temp_c": round(float(b[3]), 1),
                    "little_voltage_v": round(float(b[4]), 2),
                    "little_power_pct": round(float(b[5]), 1),
                }

            power_board = None
            if self._power_board_seen:
                pb = self._power_board_vec
                pt = self._power_board_temps
                power_board = {
                    "bus_volt_v": round(float(pb[0]), 2),
                    "branch_volts_v": {
                        "leg_a": round(float(pb[1]), 2),
                        "leg_b": round(float(pb[2]), 2),
                        "arm_a": round(float(pb[3]), 2),
                        "arm_b": round(float(pb[4]), 2),
                        "waist": round(float(pb[5]), 2),
                    },
                    "branch_currs_a": {
                        "leg_a": round(float(pb[6]), 2),
                        "leg_b": round(float(pb[7]), 2),
                        "arm_a": round(float(pb[8]), 2),
                        "arm_b": round(float(pb[9]), 2),
                        "waist": round(float(pb[10]), 2),
                        "head": round(float(pb[11]), 2),
                    },
                    "mos_temps_c": {
                        "waist": round(float(pt[0]), 1),
                        "leg_a": round(float(pt[1]), 1),
                        "leg_b": round(float(pt[2]), 1),
                        "arm_a": round(float(pt[3]), 1),
                        "arm_b": round(float(pt[4]), 1),
                    },
                    "sw_version": self._power_board_ver[0],
                    "hw_version": self._power_board_ver[1],
                }

            sbus = None
            if self._sbus_seen:
                sbus = {
                    "sticks": [round(float(x), 3) for x in self._sbus_sticks],
                    "buttons": {k: int(self._sbus_buttons[i]) for i, k in enumerate("abcdefgh")},
                    "key_event_new": int(self._sbus_event),
                }

            alarms = list(self._alarms)
            node_states = dict(self._node_states)
            x86_temp = None if not math.isfinite(self._x86_temp_c) else round(self._x86_temp_c, 2)

        try:
            all_discovered = len(self.node.get_topic_names_and_types())
        except Exception:
            all_discovered = len(topic_stats)
        return {
            "mode": self.mode,
            "start_iso": self.start_iso,
            "elapsed_s": round((now_ns - self.start_mono_ns) * 1e-9, 2),
            "ros_distro": os.environ.get("ROS_DISTRO", "unknown"),
            "ros_domain_id": os.environ.get("ROS_DOMAIN_ID", "0"),
            "total_discovered_topics": all_discovered,
            "recorded_ticks": self._recorded_ticks,
            "dropped_ticks": self._dropped_ticks,
            "out_dir": str(self.out_dir) if self.enable_recording else None,
            "active_topics": topic_stats,
            "node_states": node_states,
            "motor_count": len(motors),
            "motors_with_errors": [m for m in motors if m["error"] != 0],
            "motors": motors,
            "parallel_ankle": parallel_ankle,
            "imu_status": imu_info,
            "livox_imu": livox_info,
            "odometry": odom_info,
            "power_keys": power_keys,
            "battery": battery,
            "power_board": power_board,
            "sbus": sbus,
            "x86_temp_c": x86_temp,
            "alarms": alarms,
            "ctrl_state": self._last_ctrl_summary,
            "pico_teleop": self._last_pico_summary,
        }

    def stop(self) -> Optional[Path]:
        """Flush writer thread and write `synced_telemetry.npz` + `meta.json`."""
        if self._stopped:
            return self.out_dir if self.enable_recording else None
        self._stopped = True
        self._stop_ev.set()
        if self._writer_thread is not None and self._writer_thread.is_alive():
            self._writer_thread.join(timeout=3.0)
        if self._csv_file is not None:
            try:
                self._csv_file.flush()
                self._csv_file.close()
            except Exception:
                pass
            self._csv_file = None
            self._csv_writer = None

        if not self.enable_recording:
            return None

        self.out_dir.mkdir(parents=True, exist_ok=True)
        has_npz = False
        if self._chunk_files:
            if self._records:
                self._flush_chunk()
            merged = merge_telemetry_chunks(self.out_dir, cleanup_chunks=True)
            has_npz = merged is not None
        elif self._records:
            arrays = self._pack_records_to_arrays(self._records)
            arrays["motor_can_ids"] = np.asarray([cid for cid, _, _ in MOTOR_CATALOG], dtype=np.int32)
            arrays["motor_names"] = np.asarray([name for _, name, _ in MOTOR_CATALOG], dtype=object)
            arrays["sync_channel_names"] = np.asarray(SYNC_CHANNELS, dtype=object)
            np.savez(self.out_dir / "synced_telemetry.npz", **arrays)
            self._records.clear()
            has_npz = True

        meta = self.snapshot_summary()
        meta["motor_catalog"] = [{"slot": i, "id": c, "name": n, "group": g} for i, (c, n, g) in enumerate(MOTOR_CATALOG)]
        meta["sync_channels"] = list(SYNC_CHANNELS)
        meta["files"] = {
            "npz": "synced_telemetry.npz" if has_npz else None,
            "csv": "synced_summary.csv",
            "meta": "meta.json",
        }
        (self.out_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
        return self.out_dir


def merge_telemetry_chunks(
    run_dir: Path | str,
    *,
    cleanup_chunks: bool = False,
    compressed: bool = False,
) -> Optional[Path]:
    """Merge crash-safe `chunks/part_*.npz` slices into a single `synced_telemetry.npz`."""
    rdir = Path(run_dir)
    cdir = rdir / "chunks"
    if not cdir.is_dir():
        npz_p = rdir / "synced_telemetry.npz"
        return npz_p if npz_p.is_file() else None
    parts = sorted(cdir.glob("part_*.npz"))
    if not parts:
        npz_p = rdir / "synced_telemetry.npz"
        return npz_p if npz_p.is_file() else None
    loaded = []
    for p in parts:
        try:
            with np.load(p, allow_pickle=True) as z:
                loaded.append({k: z[k] for k in z.files})
        except Exception:
            continue
    if not loaded:
        return None
    keys = list(loaded[0].keys())
    merged: Dict[str, np.ndarray] = {}
    for k in keys:
        merged[k] = np.concatenate([d[k] for d in loaded if k in d], axis=0)
    merged["motor_can_ids"] = np.asarray([cid for cid, _, _ in MOTOR_CATALOG], dtype=np.int32)
    merged["motor_names"] = np.asarray([name for _, name, _ in MOTOR_CATALOG], dtype=object)
    merged["sync_channel_names"] = np.asarray(SYNC_CHANNELS, dtype=object)
    out_npz = rdir / "synced_telemetry.npz"
    if compressed:
        np.savez_compressed(out_npz, **merged)
    else:
        np.savez(out_npz, **merged)
    if cleanup_chunks:
        for p in parts:
            try:
                p.unlink()
            except OSError:
                pass
        try:
            cdir.rmdir()
        except OSError:
            pass
    return out_npz
