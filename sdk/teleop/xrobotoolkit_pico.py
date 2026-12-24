"""XRoboToolkit PICO 4 Ultra (+ 2 Ankle Motion Trackers) asynchronous teleop receiver.

Runs on dedicated Thor CPU thread(s) decoupled from the 50 Hz RL control loop.
Supports two zero-dependency ingest modes:
  1. `transport="sdk"`: Direct Python bindings from `xrobotoolkit_sdk` (optional;
     gracefully raises an actionable error only when `transport="sdk"` is selected
     without the SDK installed — zero impact on standard Xmimic_sdk3 usage).
  2. `transport="udp_json"`: Lightweight UDP JSON relay (works across Wi-Fi 6E /
     wired Ethernet from a PICO/PC XRoboToolkit sender to the Jetson Thor companion
     box, or local simulation/replay injectors).

PICO 24-joint Body Tracking (XR_BD_body_tracking) -> Tiangong 3 14-link mapping:
  0:  pelvis              <- Pelvis (0)
  1:  hip_roll_l_link     <- Left_Hip (1)
  2:  knee_pitch_l_link   <- Left_Knee (4)
  3:  ankle_roll_l_link   <- Left_Ankle (7)  [overridden by Left Ankle Motion Tracker if present]
  4:  hip_roll_r_link     <- Right_Hip (2)
  5:  knee_pitch_r_link   <- Right_Knee (5)
  6:  ankle_roll_r_link   <- Right_Ankle (8) [overridden by Right Ankle Motion Tracker if present]
  7:  waist_pitch_link    <- Spine3 / Chest (9)
  8:  shoulder_roll_l     <- Left_Shoulder (16)
  9:  elbow_pitch_l       <- Left_Elbow (18)
  10: wrist_roll_l        <- Left_Wrist (20) [overridden by Left Controller if present]
  11: shoulder_roll_r     <- Right_Shoulder (17)
  12: elbow_pitch_r       <- Right_Elbow (19)
  13: wrist_roll_r        <- Right_Wrist (21) [overridden by Right Controller if present]
"""

from __future__ import annotations

import json
import os
import select
import socket
import threading
import time
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np

from .pose_ring_buffer import PoseRingBuffer
from .protocol import (
    IDX_ANKLE_L,
    IDX_ANKLE_R,
    IDX_PELVIS,
    IDX_WRIST_L,
    IDX_WRIST_R,
    ReferencePoseFrame,
    Retargeter,
    TeleopHealth,
    TeleopSource,
)
from .retarget_direct_se3 import DirectSE3Retargeter

# Standard PICO / OpenXR XR_BD_body_tracking 24-joint indices mapped to Tiangong 3 14 links.
# Note: index 9 (Spine3 / upper torso) captures full upper-body yaw/roll/pitch bending;
# DirectSE3Retargeter kinematic-chain mode anchors waist_pitch_link position to Tiangong 3's
# exact +0.1622 m socket above pelvis while preserving Spine3's full 3D torso orientation.
PICO24_TO_TIANGONG14 = (0, 1, 4, 7, 2, 5, 8, 9, 16, 18, 20, 17, 19, 21)


def _is_valid_pose7(raw: Any) -> bool:
    """Return True iff `raw` is a finite 7-vector [x,y,z,q0,q1,q2,q3] with non-zero quaternion.

    XRoboToolkit C++ bindings (`xrobotoolkit_sdk`) zero-initialize controller/tracker poses as
    `[0, 0, 0, 0, 0, 0, 0]` before a device connects; filtering on quaternion norm prevents
    disconnected controllers from overwriting valid 24-joint body-tracking wrists or faking liveness.
    """
    if raw is None or len(raw) != 7:
        return False
    arr = np.asarray(raw, dtype=np.float32)
    return bool(arr.shape == (7,) and np.isfinite(arr).all() and float(np.linalg.norm(arr[3:7])) > 0.1)


def _pose7_to_pos_quat_wxyz(pose7: Sequence[float], quat_order: str = "xyzw") -> Tuple[np.ndarray, np.ndarray]:
    """Parse [x, y, z, q0, q1, q2, q3] into (pos[3], quat_wxyz[4])."""
    arr = np.asarray(pose7, dtype=np.float32)
    pos = arr[:3]
    if quat_order == "xyzw":
        q = np.array([arr[6], arr[3], arr[4], arr[5]], dtype=np.float32)
    else:
        q = arr[3:7].copy()
    norm = float(np.linalg.norm(q))
    if norm > 1e-8:
        q /= norm
    else:
        q = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    return pos, q


def parse_xrobotoolkit_payload(
    payload: Dict[str, Any],
    *,
    quat_order: str = "xyzw",
    ankle_tracker_roles: Tuple[str, str] = ("left_ankle", "right_ankle"),
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, Dict[str, Any]]:
    """Convert an XRoboToolkit dict payload into raw (pos_14x3, quat_wxyz_14x4, valid_14, buttons).

    Accepts any combination of:
      - `body_poses`: (24, 7) or (14, 7) poses from PICO Body Tracking SDK
      - `pelvis`, `left_hand` / `left_controller`, `right_hand` / `right_controller`
      - `motion_trackers`: dict `{role_or_sn: [x,y,z,qx,qy,qz,qw]}` or `left_ankle` / `right_ankle`
      - `valid_mask`: optional explicit (14,) bool/int list
      - `buttons`: optional controller button dict (e.g. `{"calibrate": True, "estop": False}`)
    """
    pos = np.zeros((14, 3), dtype=np.float32)
    quat = np.zeros((14, 4), dtype=np.float32)
    quat[:, 0] = 1.0
    valid = np.zeros(14, dtype=bool)

    body_poses = payload.get("body_poses")
    if body_poses is not None:
        bp = np.asarray(body_poses, dtype=np.float32)
        if bp.ndim == 2 and bp.shape[1] == 7:
            if bp.shape[0] >= 22:
                for dst_i, src_i in enumerate(PICO24_TO_TIANGONG14):
                    p, q = _pose7_to_pos_quat_wxyz(bp[src_i], quat_order=quat_order)
                    pos[dst_i] = p
                    quat[dst_i] = q
                    valid[dst_i] = bool(np.isfinite(p).all() and np.linalg.norm(bp[src_i, 3:7]) > 0.1)
            elif bp.shape[0] == 14:
                for i in range(14):
                    p, q = _pose7_to_pos_quat_wxyz(bp[i], quat_order=quat_order)
                    pos[i] = p
                    quat[i] = q
                    valid[i] = bool(np.isfinite(p).all() and np.linalg.norm(bp[i, 3:7]) > 0.1)

    # Explicit tracker / controller overrides:
    # - Always honor explicit pelvis / ankle Motion Trackers (higher accuracy than IK legs).
    # - Only use handheld left/right_controller when 24-joint body_poses wrists are NOT already valid
    #   (handheld controller grip frame differs from wrist bone frame by ~7cm & ~50-90 deg).
    named_overrides = (
        (IDX_PELVIS, ("pelvis", "waist_tracker"), True),
        (IDX_WRIST_L, ("left_wrist", "left_hand", "left_controller"), False),
        (IDX_WRIST_R, ("right_wrist", "right_hand", "right_controller"), False),
        (IDX_ANKLE_L, (ankle_tracker_roles[0], "left_ankle", "left_foot"), True),
        (IDX_ANKLE_R, (ankle_tracker_roles[1], "right_ankle", "right_foot"), True),
    )
    trackers = payload.get("motion_trackers") or {}
    for dst_idx, keys, force_override in named_overrides:
        if (not force_override) and bool(valid[dst_idx]):
            continue
        for k in keys:
            raw = payload.get(k)
            if raw is None and isinstance(trackers, dict):
                raw = trackers.get(k)
            if _is_valid_pose7(raw):
                p, q = _pose7_to_pos_quat_wxyz(raw, quat_order=quat_order)
                pos[dst_idx] = p
                quat[dst_idx] = q
                valid[dst_idx] = True
                break

    if "valid_mask" in payload and len(payload["valid_mask"]) == 14:
        valid = valid & np.asarray(payload["valid_mask"], dtype=bool)

    buttons = dict(payload.get("buttons") or {})
    return pos, quat, valid, buttons


class XRoboToolkitPicoSource(TeleopSource):
    """Asynchronous XRoboToolkit PICO (+2 ankle trackers) source -> Retargeter -> PoseRingBuffer."""

    def __init__(
        self,
        *,
        retargeter: Optional[Retargeter] = None,
        transport: str = "udp_json",  # "udp_json" or "sdk"
        host: str = "0.0.0.0",
        port: int = 9765,
        quat_order: str = "xyzw",
        ankle_tracker_roles: Tuple[str, str] = ("left_ankle", "right_ankle"),
        ankle_timeout_s: float = 0.10,
        stream_timeout_s: float = 0.30,
        poll_hz: float = 90.0,
        retarget_max_hz: Optional[float] = None,
        cpu_affinity: Optional[Sequence[int]] = None,
        ring_capacity: int = 2000,
        button_debounce_s: float = 0.30,
    ):
        if transport not in ("udp_json", "sdk"):
            raise ValueError(f"Unsupported XRoboToolkit transport={transport!r}")
        self.retargeter = retargeter or DirectSE3Retargeter(input_frame="pico_yup")
        self.transport = transport
        self.host = str(host)
        self.port = int(port)
        self.quat_order = str(quat_order)
        self.ankle_tracker_roles = tuple(ankle_tracker_roles)
        self.ankle_timeout_s = float(ankle_timeout_s)
        self.stream_timeout_s = float(stream_timeout_s)
        self.poll_dt = 1.0 / max(float(poll_hz), 10.0)
        self.retarget_min_dt = (
            (1.0 / float(retarget_max_hz)) if (retarget_max_hz is not None and float(retarget_max_hz) > 0.0) else 0.0
        )
        self.cpu_affinity = list(cpu_affinity) if cpu_affinity is not None else None
        self.button_debounce_s = max(float(button_debounce_s), 0.0)

        self.buffer = PoseRingBuffer(max_frames=ring_capacity, num_bodies=14)
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._sock: Optional[socket.socket] = None
        self._xrt = None

        self._meta_lock = threading.Lock()
        self._last_link_ok_t = np.full(14, -1e9, dtype=np.float64)
        self._last_raw_pos: Optional[np.ndarray] = None
        self._last_raw_quat: Optional[np.ndarray] = None
        self._last_raw_valid: Optional[np.ndarray] = None
        self._last_ret_pos: Optional[np.ndarray] = None
        self._last_ret_quat: Optional[np.ndarray] = None
        self._last_ret_valid: Optional[np.ndarray] = None
        self._last_rx_mono_ns: int = 0
        self._last_src_wall_ns: int = 0
        self._dropped_frames = 0
        self._last_retarget_ms = 0.0
        self._pending_buttons: Dict[str, Any] = {}
        self._prev_buttons: Dict[str, bool] = {}
        self._last_button_seq: Dict[str, int] = {}
        self._last_button_fire_t: Dict[str, float] = {}

    def start(self) -> None:
        if self._running.is_set():
            return
        if self.transport == "sdk":
            try:
                import xrobotoolkit_sdk as xrt  # type: ignore[import-not-found]
            except ImportError as exc:
                raise RuntimeError(
                    "transport='sdk' requires `xrobotoolkit_sdk` installed on this host. "
                    "Alternatively use transport='udp_json' to receive from an XRoboToolkit relay."
                ) from exc
            xrt.init()
            self._xrt = xrt
        else:
            sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            sock.bind((self.host, self.port))
            sock.settimeout(0.05)
            self._sock = sock

        self._running.set()
        self._thread = threading.Thread(
            target=self._worker_loop, name="xrt-pico-retarget", daemon=True
        )
        self._thread.start()

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.5)
        self._thread = None
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._xrt is not None:
            try:
                self._xrt.close()
            except Exception:
                pass
            self._xrt = None

    def calibrate_retargeter_standing(self) -> bool:
        """Calibrate retargeter height scale & per-link standing frame offsets, and flush stale frames."""
        with self._meta_lock:
            if self._last_raw_pos is None or self._last_raw_quat is None or self._last_raw_valid is None:
                return False
            p, q, v = self._last_raw_pos.copy(), self._last_raw_quat.copy(), self._last_raw_valid.copy()
        self.retargeter.calibrate_standing(p, q, v)
        now = time.monotonic()
        ret_pos, ret_quat, ret_valid = self.retargeter.retarget(p, q, v, now)
        # Flush pre-calibration frames from ring buffer so future/current queries immediately
        # reflect the newly calibrated 0-deg / 0-mm standing alignment.
        self.buffer.clear()
        self.buffer.append(now, ret_pos, ret_quat, ret_valid, source_name="xrobotoolkit_pico")
        return True

    def _process_buttons_locked(self, buttons: Dict[str, Any], now: float) -> None:
        """Update edge-triggered / monotonic-sequence button state (caller holds `self._meta_lock`).

        Supports two complementary mechanisms:
          1. Monotonic sequence counters (`<name>_seq`, e.g. `toggle_teleop_seq`): immune to
             UDP packet drops and burst draining. First observed seq syncs silently so historical
             presses before startup never false-trigger; any subsequent increase fires exactly once
             subject to `button_debounce_s`.
          2. Legacy boolean edge detection (`False -> True`) for senders without `*_seq`, also
             protected by `button_debounce_s` so switch bounce never double-toggles.
        """
        if not buttons:
            return
        seq_managed_keys = set()
        for k, val in buttons.items():
            if not k.endswith("_seq") or isinstance(val, bool):
                continue
            try:
                seq = int(val)
            except (TypeError, ValueError):
                continue
            base_k = k[:-4]
            seq_managed_keys.add(base_k)
            prev_seq = self._last_button_seq.get(base_k)
            if prev_seq is None:
                # Sync baseline sequence from sender without firing stale pre-connect presses
                self._last_button_seq[base_k] = seq
            elif seq > prev_seq:
                self._last_button_seq[base_k] = seq
                if (now - self._last_button_fire_t.get(base_k, -1e9)) >= self.button_debounce_s:
                    self._pending_buttons[base_k] = True
                    self._last_button_fire_t[base_k] = now
            elif seq < prev_seq:
                # Sender restarted and reset its counter: re-sync silently on 0, or fire if >= 1
                self._last_button_seq[base_k] = seq
                if seq > 0 and (now - self._last_button_fire_t.get(base_k, -1e9)) >= self.button_debounce_s:
                    self._pending_buttons[base_k] = True
                    self._last_button_fire_t[base_k] = now

        for k, val in buttons.items():
            if k.endswith("_seq") or k in seq_managed_keys:
                continue
            bval = bool(val)
            if bval and not self._prev_buttons.get(k, False):
                if k == "pico_switch_a_conflict" or (now - self._last_button_fire_t.get(k, -1e9)) >= self.button_debounce_s:
                    self._pending_buttons[k] = True
                    if k != "pico_switch_a_conflict":
                        self._last_button_fire_t[k] = now
            self._prev_buttons[k] = bval

    def ingest_payload(
        self,
        payload: Dict[str, Any],
        t_mono: Optional[float] = None,
        *,
        _buttons_already_processed: bool = False,
    ) -> None:
        """Process one decoded XRoboToolkit payload (also callable directly in offline tests)."""
        now = time.monotonic() if t_mono is None else float(t_mono)
        raw_pos, raw_quat, raw_valid, buttons = parse_xrobotoolkit_payload(
            payload,
            quat_order=self.quat_order,
            ankle_tracker_roles=self.ankle_tracker_roles,
        )
        t0 = time.perf_counter()
        ret_pos, ret_quat, ret_valid = self.retargeter.retarget(raw_pos, raw_quat, raw_valid, now)
        retarget_ms = (time.perf_counter() - t0) * 1000.0

        now_ns = time.monotonic_ns()
        src_ts_raw = payload.get("timestamp")
        src_wall_ns = 0
        if src_ts_raw is not None:
            try:
                ts_f = float(src_ts_raw)
                if np.isfinite(ts_f) and ts_f > 1e8:
                    src_wall_ns = int(ts_f * 1e9) if ts_f < 1e12 else int(ts_f)
            except (TypeError, ValueError):
                src_wall_ns = 0

        with self._meta_lock:
            self._last_raw_pos = raw_pos
            self._last_raw_quat = raw_quat
            self._last_raw_valid = raw_valid
            self._last_ret_pos = ret_pos
            self._last_ret_quat = ret_quat
            self._last_ret_valid = ret_valid
            self._last_rx_mono_ns = now_ns
            if src_wall_ns > 0:
                self._last_src_wall_ns = src_wall_ns
            self._last_retarget_ms = retarget_ms
            for i in range(14):
                if bool(ret_valid[i]):
                    self._last_link_ok_t[i] = now
            if not _buttons_already_processed:
                self._process_buttons_locked(buttons, now)
            effective_valid = (now - self._last_link_ok_t) <= self.ankle_timeout_s
            effective_valid = effective_valid | ret_valid

        self.buffer.append(now, ret_pos, ret_quat, effective_valid, source_name="xrobotoolkit_pico")

    def _poll_sdk_once(self) -> Optional[Dict[str, Any]]:
        xrt = self._xrt
        if xrt is None:
            return None
        payload: Dict[str, Any] = {}
        has_pose_data = False
        if hasattr(xrt, "is_body_data_available") and xrt.is_body_data_available():
            body = xrt.get_body_joints_pose() if hasattr(xrt, "get_body_joints_pose") else None
            if body is not None:
                bp = np.asarray(body, dtype=np.float32)
                if bp.ndim == 2 and bp.shape[1] == 7 and float(np.linalg.norm(bp[:, 3:7])) > 0.1:
                    payload["body_poses"] = body
                    has_pose_data = True
        if hasattr(xrt, "get_left_controller_pose"):
            lp = xrt.get_left_controller_pose()
            if _is_valid_pose7(lp):
                payload["left_controller"] = lp
                has_pose_data = True
        if hasattr(xrt, "get_right_controller_pose"):
            rp = xrt.get_right_controller_pose()
            if _is_valid_pose7(rp):
                payload["right_controller"] = rp
                has_pose_data = True
        if hasattr(xrt, "num_motion_data_available") and xrt.num_motion_data_available() > 0:
            poses = xrt.get_motion_tracker_pose()
            sns = xrt.get_motion_tracker_serial_numbers() if hasattr(xrt, "get_motion_tracker_serial_numbers") else []
            if poses is not None:
                trackers = {}
                valid_poses = []
                for idx, p7 in enumerate(poses):
                    if not _is_valid_pose7(p7):
                        continue
                    key = str(sns[idx]) if idx < len(sns) else f"tracker_{idx}"
                    trackers[key] = p7
                    valid_poses.append(p7)
                # Map first two valid trackers if explicit serials aren't configured
                if len(valid_poses) >= 2 and self.ankle_tracker_roles[0] not in trackers:
                    trackers[self.ankle_tracker_roles[0]] = valid_poses[0]
                    trackers[self.ankle_tracker_roles[1]] = valid_poses[1]
                if trackers:
                    payload["motion_trackers"] = trackers
                    has_pose_data = True
        if not has_pose_data:
            return None
        buttons = {}
        if hasattr(xrt, "get_A_button"):
            buttons["toggle_teleop"] = bool(xrt.get_A_button())
        if buttons:
            payload["buttons"] = buttons
        return payload

    def _worker_loop(self) -> None:
        if self.cpu_affinity and hasattr(os, "sched_setaffinity"):
            try:
                os.sched_setaffinity(0, set(self.cpu_affinity))
            except Exception:
                pass

        last_retarget_t = -1e9
        while self._running.is_set():
            if self.transport == "sdk":
                t_loop = time.monotonic()
                try:
                    payload = self._poll_sdk_once()
                    if payload is not None:
                        self.ingest_payload(payload, t_mono=t_loop)
                except Exception:
                    with self._meta_lock:
                        self._dropped_frames += 1
                rem = self.poll_dt - (time.monotonic() - t_loop)
                if rem > 0.0:
                    time.sleep(rem)
            else:
                assert self._sock is not None
                try:
                    data, _addr = self._sock.recvfrom(65535)
                except socket.timeout:
                    continue
                except OSError:
                    break
                # Drain any queued UDP burst packets (common over 2.4 GHz Wi-Fi hotspots) using
                # zero-timeout select() so we NEVER block 50ms waiting for a next packet, ALWAYS
                # retarget only the freshest frame with zero backlog lag, and process button edges
                # / sequence numbers in EXACT packet arrival order (never swallowing [False, True]!).
                raw_packets = [data]
                while select.select([self._sock], [], [], 0.0)[0]:
                    try:
                        nxt, _addr2 = self._sock.recvfrom(65535)
                        raw_packets.append(nxt)
                    except OSError:
                        break
                try:
                    now_rx = time.monotonic()
                    # Process button transitions in arrival order for any intermediate drained packets
                    if len(raw_packets) > 1:
                        for raw_prev in raw_packets[:-1]:
                            try:
                                prev_p = json.loads(raw_prev.decode("utf-8"))
                                if isinstance(prev_p, dict):
                                    prev_btns = prev_p.get("buttons")
                                    if isinstance(prev_btns, dict) and prev_btns:
                                        with self._meta_lock:
                                            self._process_buttons_locked(prev_btns, now_rx)
                            except Exception:
                                pass
                    payload = json.loads(raw_packets[-1].decode("utf-8"))
                    if isinstance(payload, dict):
                        # Optional retarget rate cap (e.g. 60 Hz for 50 Hz RL): always process
                        # button events at full 120 Hz UDP rate, but throttle pure-Python SE(3)
                        # retargeting so it cuts GIL pressure in half with zero button latency.
                        if self.retarget_min_dt > 0.0 and (now_rx - last_retarget_t) < self.retarget_min_dt:
                            last_btns = payload.get("buttons")
                            if isinstance(last_btns, dict) and last_btns:
                                with self._meta_lock:
                                    self._process_buttons_locked(last_btns, now_rx)
                        else:
                            self.ingest_payload(payload, t_mono=now_rx)
                            last_retarget_t = now_rx
                except Exception:
                    with self._meta_lock:
                        self._dropped_frames += 1

    def latest_frame(self) -> Optional[ReferencePoseFrame]:
        return self.buffer.latest()

    def query_causal_future(
        self,
        future_idx: Sequence[int],
        policy_dt: float,
        now_mono: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        return self.buffer.query_causal_future(future_idx, policy_dt, now_mono=now_mono)

    def query_zero_lag_future(
        self,
        future_idx: Sequence[int],
        policy_dt: float,
        now_mono: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        return self.buffer.query_zero_lag_future(future_idx, policy_dt, now_mono=now_mono)

    def health(self, now_mono: Optional[float] = None) -> TeleopHealth:
        now = time.monotonic() if now_mono is None else float(now_mono)
        size, age, span, total = self.buffer.stats(now_mono=now)
        with self._meta_lock:
            link_ok = (now - self._last_link_ok_t) <= self.ankle_timeout_s
            dropped = self._dropped_frames
            ret_ms = self._last_retarget_ms
        return TeleopHealth(
            connected=(size > 0 and age <= self.stream_timeout_s),
            frame_age_s=age,
            buffer_span_s=span,
            pelvis_valid=bool(link_ok[IDX_PELVIS]),
            hands_valid=bool(link_ok[IDX_WRIST_L] and link_ok[IDX_WRIST_R]),
            ankles_valid=bool(link_ok[IDX_ANKLE_L] and link_ok[IDX_ANKLE_R]),
            total_frames=total,
            dropped_frames=dropped,
            retarget_ms=ret_ms,
            source_name="xrobotoolkit_pico",
        )

    def consume_button_events(self) -> dict:
        with self._meta_lock:
            out = dict(self._pending_buttons)
            self._pending_buttons.clear()
        return out

    def telemetry_snapshot(self, now_mono: Optional[float] = None) -> Dict[str, Any]:
        """O(1) non-blocking snapshot of latest PICO raw + retargeted poses & timestamps."""
        now_s = time.monotonic() if now_mono is None else float(now_mono)
        now_ns = time.monotonic_ns()
        size, age_s, _, _ = self.buffer.stats(now_mono=now_s)
        with self._meta_lock:
            rx_ns = int(self._last_rx_mono_ns)
            src_wall_ns = int(self._last_src_wall_ns)
            ret_ms = float(self._last_retarget_ms)
            raw_p = self._last_raw_pos
            raw_q = self._last_raw_quat
            ret_p = self._last_ret_pos
            ret_q = self._last_ret_quat
            valid = self._last_ret_valid if self._last_ret_valid is not None else self._last_raw_valid
            right_a_seq = int(self._last_button_seq.get("toggle_teleop", 0))
        age_ms = (now_ns - rx_ns) * 1e-6 if rx_ns > 0 else float("nan")
        return {
            "connected": bool(size > 0 and age_s <= self.stream_timeout_s),
            "pico_t_mono_ns": rx_ns,
            "pico_t_wall_ns": src_wall_ns,
            "pico_age_ms": age_ms,
            "retarget_ms": ret_ms,
            "right_a_seq": right_a_seq,
            "valid_mask": valid,
            "ret_pos_w": ret_p,
            "ret_quat_wxyz": ret_q,
            "raw_pos": raw_p,
            "raw_quat_wxyz": raw_q,
        }
