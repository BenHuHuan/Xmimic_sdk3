"""Auto-detecting Wired/Wi-Fi Real-Hardware Telemetry Bridge for HIL Simulation (Xmimic_sdk3).

SAFETY GUARANTEE:
  100% STRICTLY READ-ONLY! Connects ONLY via HTTP GET (`/api/snapshot`, `/api/stream`)
  to the robot's read-only telemetry server (`:8766`). ZERO ROS 2 publishers, ZERO HTTP
  POST/PUT endpoints, ZERO motor commands ever transmitted to the real robot.

Auto-detection priority:
  1. Explicit `--hil-url` or `XMIGCS_HIL_URL`
  2. Wired real robot motherboard (`192.168.41.1:8766`)
  3. Wired onboard Jetson Thor (`192.168.41.2:8766`)
  4. Wi-Fi / hotspot edge board (`XMIGCS_WIFI_ROBOT_IP` or `172.20.10.14:8766`)
  5. Localhost onboard telemetry (`127.0.0.1:8766`)
"""

from __future__ import annotations

import gzip
import json
import math
import os
import time
import urllib.request
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from .body_id_map import BodyServoIdMap
from .parallel_ankle import FuncSPTrans
from .telemetry_tui import RemoteTelemetryClient

DEFAULT_HIL_PROBES: Tuple[Tuple[str, str], ...] = (
    ("http://192.168.41.1:8766", "wired_motherboard"),
    ("http://192.168.41.2:8766", "wired_thor"),
    ("http://172.20.10.14:8766", "wifi_edge"),
    ("http://127.0.0.1:8766", "local_board"),
)


@dataclass(frozen=True)
class HilEndpoint:
    url: str
    transport: str
    latency_ms: float
    motor_count: int
    active_topic_count: int
    battery_pct: Optional[float]
    estop: bool
    ros_distro: str


def _normalize_url(raw: str) -> str:
    s = raw.strip().rstrip("/")
    if not s:
        return ""
    if "://" not in s:
        s = f"http://{s}"
    if ":" not in s.split("://", 1)[1]:
        s = f"{s}:8766"
    return s


def _probe_single_endpoint(url: str, transport: str, timeout: float = 0.65) -> Optional[HilEndpoint]:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    t0 = time.perf_counter()
    try:
        req = urllib.request.Request(
            f"{url}/api/snapshot",
            headers={"Accept-Encoding": "gzip", "User-Agent": "Xmimic-HIL-Probe/1.0"},
        )
        with opener.open(req, timeout=timeout) as resp:
            if resp.status != 200:
                return None
            raw = resp.read()
            if (resp.headers.get("Content-Encoding") or "").lower() == "gzip":
                raw = gzip.decompress(raw)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        payload = json.loads(raw.decode("utf-8"))
        snap = payload.get("snapshot") or {}
        if "motor_count" not in snap or "active_topics" not in snap:
            return None
        pk = snap.get("power_keys") or {}
        bat = snap.get("battery") or {}
        return HilEndpoint(
            url=url,
            transport=transport,
            latency_ms=round(latency_ms, 2),
            motor_count=int(snap.get("motor_count") or 0),
            active_topic_count=len(snap.get("active_topics") or {}),
            battery_pct=float(bat["master_power_pct"]) if bat.get("master_power_pct") is not None else None,
            estop=bool(pk.get("is_estop") or pk.get("is_remote_estop")),
            ros_distro=str(snap.get("ros_distro") or "unknown"),
        )
    except Exception:
        return None


def _classify_transport(url: str, fallback: str) -> str:
    host = url.split("://", 1)[-1].split("/", 1)[0].split(":", 1)[0]
    if host == "192.168.41.1":
        return "wired_motherboard"
    if host == "192.168.41.2":
        return "wired_thor"
    if host in ("127.0.0.1", "localhost"):
        return "local_board"
    if host.startswith("172.20.10."):
        return "wifi_edge"
    return fallback


def detect_real_hardware_endpoint(
    explicit_url: Optional[str] = None,
    extra_urls: Sequence[str] = (),
    timeout: float = 0.65,
) -> Optional[HilEndpoint]:
    """Auto-detect a reachable real robot motherboard (wired) or Wi-Fi edge board."""
    candidates: List[Tuple[str, str]] = []
    seen: set[str] = set()

    def _add(raw_url: Optional[str], transport: str) -> None:
        if not raw_url:
            return
        u = _normalize_url(raw_url)
        if u and u not in seen:
            seen.add(u)
            candidates.append((u, _classify_transport(u, transport)))

    _add(explicit_url, "explicit")
    _add(os.environ.get("XMIGCS_HIL_URL"), "env_explicit")
    for u in extra_urls:
        _add(u, "custom")

    # Standard wired robot boards first, then wireless edge board
    _add("http://192.168.41.1:8766", "wired_motherboard")
    _add("http://192.168.41.2:8766", "wired_thor")
    wifi_ip = os.environ.get("XMIGCS_WIFI_ROBOT_IP", "").strip()
    if wifi_ip:
        _add(wifi_ip, "wifi_edge")
    for u, tr in DEFAULT_HIL_PROBES:
        _add(u, tr)

    for url, transport in candidates:
        ep = _probe_single_endpoint(url, transport, timeout=timeout)
        if ep is not None:
            return ep
    return None


@dataclass
class HilHardwareStatus:
    connected: bool
    url: str
    transport: str
    motors_live: bool
    motor_count: int
    imu_live: bool
    estop: bool
    battery_pct: Optional[float]
    battery_v: Optional[float]
    max_mos_c: float
    tilt_deg: float
    kbps: float
    sbus_sticks: Tuple[float, float, float, float]
    sbus_buttons: Dict[str, int]
    snapshot_age_ms: float


class RealHardwareTelemetryBridge:
    """Streams live read-only robot telemetry into `RobotData` for HIL simulation."""

    def __init__(
        self,
        endpoint: HilEndpoint,
        *,
        stream_hz: float = 10.0,
        ankle_solver: Optional[Any] = None,
    ) -> None:
        self.endpoint = endpoint
        self.client = RemoteTelemetryClient(endpoint.url, stream_hz=stream_hz)
        self.id_map = BodyServoIdMap()
        self.id_map.body_can_id_map_init()
        self.ankle_solver = ankle_solver if ankle_solver is not None else FuncSPTrans()
        self._last_rx_ts = 0.0
        self._started = False

    def start(self) -> Optional[Dict[str, Any]]:
        snap = self.client.fetch_snapshot_once(timeout=3.0)
        self.client.start()
        self._started = True
        self._last_rx_ts = time.monotonic()
        return snap

    def stop(self) -> None:
        if self._started:
            self.client.stop()
            self._started = False

    def get_raw_snapshot(self) -> Tuple[Optional[Dict[str, Any]], Dict[str, Any]]:
        snap, _hist, meta = self.client.state()
        return snap, meta

    def populate_robot_data(self, robot_data: Any) -> HilHardwareStatus:
        """Populate `robot_data` from live hardware telemetry (strictly read-only).

        Applies real parallel-ankle FK (`#55,#56,#65,#66 -> serial L/R pitch & roll`)
        so `robot_data.q_a_s_[6:]`, `q_dot_a_s_[6:]`, `tau_a_s_[6:]` and IMU fields
        match the exact onboard `RobotInterfaceImpl` contract.
        """
        snap, meta = self.get_raw_snapshot()
        if snap is None:
            return HilHardwareStatus(
                connected=False,
                url=self.endpoint.url,
                transport=self.endpoint.transport,
                motors_live=False,
                motor_count=0,
                imu_live=False,
                estop=False,
                battery_pct=None,
                battery_v=None,
                max_mos_c=0.0,
                tilt_deg=0.0,
                kbps=float(meta.get("kbps") or 0.0),
                sbus_sticks=(0.0, 0.0, 0.0, 0.0),
                sbus_buttons={},
                snapshot_age_ms=9999.0,
            )

        motors = snap.get("motors") or []
        motors_live = len(motors) >= 12
        max_mos = 0.0
        if motors_live:
            q_p = np.zeros(29, dtype=np.float64)
            qd_p = np.zeros(29, dtype=np.float64)
            tau_p = np.zeros(29, dtype=np.float64)
            temps = np.zeros(29, dtype=np.float64)

            for m in motors:
                cid = int(m.get("id", -1))
                idx = self.id_map.get_index_by_id(cid)
                if 0 <= idx < 29:
                    q_p[idx] = float(m.get("pos_rad") or 0.0)
                    qd_p[idx] = float(m.get("vel_rad_s") or 0.0)
                    tau_p[idx] = float(m.get("current_a") or 0.0)
                    temps[idx] = float(m.get("temp_c") or 0.0)
                mos_v = m.get("mos_temp_c")
                if mos_v is not None and math.isfinite(float(mos_v)):
                    max_mos = max(max_mos, float(mos_v))

            robot_data.q_a_p_[6:35] = q_p
            robot_data.q_dot_a_p_[6:35] = qd_p
            robot_data.tau_a_p_[6:35] = tau_p
            robot_data.temperature_a[:29] = temps

            # Copy non-ankle joints directly, then run real parallel-ankle FK on [4,5,10,11]
            q_s = q_p.copy()
            qd_s = qd_p.copy()
            tau_s = tau_p.copy()
            ank_idx = (4, 5, 10, 11)
            pa_q = np.array([q_p[i] for i in ank_idx], dtype=np.float64)
            pa_qd = np.array([qd_p[i] for i in ank_idx], dtype=np.float64)
            pa_tau = np.array([tau_p[i] for i in ank_idx], dtype=np.float64)
            try:
                if (
                    self.ankle_solver.set_p_est(pa_q, pa_qd, pa_tau)
                    and self.ankle_solver.calcFK()
                    and self.ankle_solver.calcIK()
                ):
                    ok, s_q, s_qd, s_tau = self.ankle_solver.get_s_state()
                    if ok:
                        for k, j in enumerate(ank_idx):
                            q_s[j] = float(s_q[k])
                            qd_s[j] = float(s_qd[k])
                            tau_s[j] = float(s_tau[k])
            except Exception:
                pass

            robot_data.q_a_s_[6:35] = q_s
            robot_data.q_dot_a_s_[6:35] = qd_s
            robot_data.tau_a_s_[6:35] = tau_s

        # IMU state
        im = snap.get("imu_status")
        imu_live = bool(im and im.get("quat_wxyz") and len(im["quat_wxyz"]) == 4)
        tilt_deg = 0.0
        if imu_live:
            q_wxyz = np.asarray(im["quat_wxyz"], dtype=np.float64)
            qn = float(np.linalg.norm(q_wxyz))
            if qn > 1e-6:
                q_wxyz = q_wxyz / qn
            eu = np.radians(np.asarray(im.get("euler_deg") or [0.0, 0.0, 0.0], dtype=np.float64))
            gyro = np.asarray(im.get("ang_vel_rad_s") or [0.0, 0.0, 0.0], dtype=np.float64)
            acc = np.asarray(im.get("lin_acc_m_s2") or [0.0, 0.0, 9.81], dtype=np.float64)
            # RobotData.imu_data_ order: [yaw, pitch, roll, gx, gy, gz, ax, ay, az]
            robot_data.imu_data_[0] = eu[2]
            robot_data.imu_data_[1] = eu[1]
            robot_data.imu_data_[2] = eu[0]
            robot_data.imu_data_[3:6] = gyro
            robot_data.imu_data_[6:9] = acc
            robot_data.sdk_a_pelvis_quat = q_wxyz.astype(np.float32)
            robot_data.sdk_a_gyro = gyro.astype(np.float32)
            robot_data.external_pelvis_imu_override = True
            tilt_deg = float(im.get("tilt_deg") or 0.0)

        pk = snap.get("power_keys") or {}
        estop = bool(pk.get("is_estop") or pk.get("is_remote_estop"))
        bat = snap.get("battery") or {}
        sb = snap.get("sbus") or {}
        sticks_raw = sb.get("sticks") or [0.0, 0.0, 0.0, 0.0]
        sticks = tuple(float(sticks_raw[i]) if i < len(sticks_raw) else 0.0 for i in range(4))
        t_imu = (snap.get("active_topics") or {}).get("/imu/status") or {}
        age_ms = float(t_imu.get("age_ms") or 0.0)

        return HilHardwareStatus(
            connected=bool(meta.get("connected")),
            url=self.endpoint.url,
            transport=self.endpoint.transport,
            motors_live=motors_live,
            motor_count=len(motors),
            imu_live=imu_live,
            estop=estop,
            battery_pct=float(bat["master_power_pct"]) if bat.get("master_power_pct") is not None else None,
            battery_v=float(bat["master_voltage_v"]) if bat.get("master_voltage_v") is not None else None,
            max_mos_c=max_mos,
            tilt_deg=tilt_deg,
            kbps=float(meta.get("kbps") or 0.0),
            sbus_sticks=sticks,  # type: ignore[arg-type]
            sbus_buttons=dict(sb.get("buttons") or {}),
            snapshot_age_ms=age_ms,
        )
