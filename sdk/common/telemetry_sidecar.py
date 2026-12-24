"""Zero-interference non-blocking binary UDP telemetry sidecar (TX & RX).

Decouples the 50 Hz real-time control process (`rl_control_node.py`) from the
isolated read-only blackbox recorder (`robot_telemetry_probe.py`) so:
  - Control loop overhead is ~15 us / tick (single non-blocking `sendto`, zero
    locks, zero extra ROS 2 subscribers, zero GIL contention, zero disk I/O).
  - Total datagram size is <= 1,280 bytes (< 1,472 B IPv4 Ethernet MTU), avoiding
    IP fragmentation over both localhost (127.0.0.1) and wired Ethernet.
  - Carries exact controller monotonic + wall timestamps (`ctrl_t_mono_ns`,
    `ctrl_t_wall_ns`, `ctrl_tick_seq`), 29-DoF command targets (`q_d_s`, `q_d_p`,
    `tau_d_p`), calibrated power-limiter telemetry, and full ScaleBFM + PICO
    14-link raw/retargeted poses & source timestamps.
"""

from __future__ import annotations

import select
import socket
import struct
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple

import numpy as np

MAGIC = b"XM3T"
VERSION = 1

FLAG_HAS_CMD = 1 << 0
FLAG_HAS_PL = 1 << 1
FLAG_HAS_PICO = 1 << 2

PICO_FLAG_CONNECTED = 1 << 0
PICO_FLAG_PAUSED = 1 << 1
PICO_FLAG_L1_DEGRADED = 1 << 2
PICO_FLAG_L2_FROZEN = 1 << 3

BLEND_MODE_TO_ID = {None: 0, "": 0, "enter_live": 1, "exit_standby": 2}
ID_TO_BLEND_MODE = {0: "", 1: "enter_live", 2: "exit_standby"}

# Header: 60 bytes
# magic(4s), version(H), flags(H), tick_seq(I), ctrl_t_mono_ns(q), ctrl_t_wall_ns(q),
# fsm_state_id(i), control_mode(i), fsm_ms(f), policy_infer_ms(f), fsm_state_name(16s)
_HDR_STRUCT = struct.Struct("<4sHHIqqiiff16s")

# Command block: 3 * 29 float32 = 348 bytes
_CMD_BYTES = 3 * 29 * 4

# Power-limit block: 44 bytes
# pl_flags(I: bit0=active, bit1=clipped), alpha(f), branch_alpha(f),
# p_before_w(f), p_after_w(f), peak_w(f), branch_curr_a[5](5f)
_PL_STRUCT = struct.Struct("<Ifffff5f")

# PICO / ScaleBFM metadata header: 44 bytes
# pico_t_mono_ns(q), pico_t_wall_ns(q), pico_age_ms(f), retarget_ms(f),
# ref_pelvis_z(f), blend_u(f), pico_flags(I), right_a_seq(I), valid_mask(I)
_PICO_HDR_STRUCT = struct.Struct("<qqffffIII")

# PICO pose arrays: ret_pos(14,3) + ret_quat(14,4) + raw_pos(14,3) + raw_quat(14,4) = 196 float32 = 784 bytes
_PICO_ARR_BYTES = (14 * 3 + 14 * 4 + 14 * 3 + 14 * 4) * 4

MAX_PACKET_BYTES = _HDR_STRUCT.size + _CMD_BYTES + _PL_STRUCT.size + _PICO_HDR_STRUCT.size + _PICO_ARR_BYTES


def parse_target_addr(spec: str, default_port: int = 9770) -> Tuple[str, int]:
    """Parse 'host:port' or 'host' into (host, port)."""
    text = str(spec).strip()
    if ":" in text:
        host, port_s = text.rsplit(":", 1)
        return host.strip() or "127.0.0.1", int(port_s)
    return text or "127.0.0.1", int(default_port)


def pack_sidecar_frame(
    *,
    tick_seq: int,
    ctrl_t_mono_ns: int,
    ctrl_t_wall_ns: int,
    fsm_state_name: str,
    fsm_state_id: int,
    fsm_ms: float,
    policy_infer_ms: float = 0.0,
    control_mode: int = -1,
    cmd_q_d_s: Optional[np.ndarray] = None,
    cmd_q_d_p: Optional[np.ndarray] = None,
    cmd_tau_d_p: Optional[np.ndarray] = None,
    power_limit_stats: Optional[Dict[str, Any]] = None,
    pico_state: Optional[Dict[str, Any]] = None,
) -> bytes:
    """Serialize one synchronized control + PICO snapshot into a <= 1,280 B binary datagram."""
    flags = 0
    chunks = []

    has_cmd = cmd_q_d_s is not None and cmd_q_d_p is not None and cmd_tau_d_p is not None
    if has_cmd:
        flags |= FLAG_HAS_CMD
        qds = np.asarray(cmd_q_d_s, dtype="<f4").reshape(29)
        qdp = np.asarray(cmd_q_d_p, dtype="<f4").reshape(29)
        tdp = np.asarray(cmd_tau_d_p, dtype="<f4").reshape(29)
        chunks.append(qds.tobytes())
        chunks.append(qdp.tobytes())
        chunks.append(tdp.tobytes())

    if power_limit_stats:
        flags |= FLAG_HAS_PL
        pl_flags = (1 if power_limit_stats.get("active") else 0) | (2 if power_limit_stats.get("clipped") else 0)
        br = power_limit_stats.get("branch_currents_a") or {}
        if isinstance(br, dict):
            br5 = [
                float(br.get("left_leg", float("nan"))),
                float(br.get("right_leg", float("nan"))),
                float(br.get("waist", float("nan"))),
                float(br.get("left_arm", float("nan"))),
                float(br.get("right_arm", float("nan"))),
            ]
        else:
            br_arr = np.asarray(br, dtype=np.float32).ravel()
            br5 = [float(br_arr[i]) if i < br_arr.size else float("nan") for i in range(5)]
        chunks.append(
            _PL_STRUCT.pack(
                pl_flags,
                float(power_limit_stats.get("alpha", 1.0)),
                float(power_limit_stats.get("branch_alpha", 1.0)),
                float(power_limit_stats.get("p_before_w", float("nan"))),
                float(power_limit_stats.get("p_after_w", float("nan"))),
                float(power_limit_stats.get("peak_power_w", float("nan"))),
                *br5,
            )
        )

    if pico_state is not None:
        flags |= FLAG_HAS_PICO
        bmode_id = BLEND_MODE_TO_ID.get(pico_state.get("blend_mode"), 0) & 0xF
        pflags = (
            (PICO_FLAG_CONNECTED if pico_state.get("connected") else 0)
            | (PICO_FLAG_PAUSED if pico_state.get("teleop_paused") else 0)
            | (PICO_FLAG_L1_DEGRADED if pico_state.get("l1_degraded") else 0)
            | (PICO_FLAG_L2_FROZEN if pico_state.get("l2_frozen") else 0)
            | (bmode_id << 4)
        )
        vmask_arr = pico_state.get("valid_mask")
        vmask_bits = 0
        if vmask_arr is not None:
            for i in range(min(14, len(vmask_arr))):
                if bool(vmask_arr[i]):
                    vmask_bits |= (1 << i)
        chunks.append(
            _PICO_HDR_STRUCT.pack(
                int(pico_state.get("pico_t_mono_ns", 0)),
                int(pico_state.get("pico_t_wall_ns", 0)),
                float(pico_state.get("pico_age_ms", float("nan"))),
                float(pico_state.get("retarget_ms", float("nan"))),
                float(pico_state.get("ref_pelvis_z", float("nan"))),
                float(pico_state.get("blend_u", 0.0)),
                int(pflags),
                int(pico_state.get("right_a_seq", 0)),
                int(vmask_bits),
            )
        )
        ret_pos = pico_state.get("ret_pos_w")
        ret_quat = pico_state.get("ret_quat_wxyz")
        raw_pos = pico_state.get("raw_pos")
        raw_quat = pico_state.get("raw_quat_wxyz")
        z_pos = np.full((14, 3), np.nan, dtype="<f4")
        z_quat = np.full((14, 4), np.nan, dtype="<f4")
        chunks.append((np.asarray(ret_pos, dtype="<f4").reshape(14, 3) if ret_pos is not None else z_pos).tobytes())
        chunks.append((np.asarray(ret_quat, dtype="<f4").reshape(14, 4) if ret_quat is not None else z_quat).tobytes())
        chunks.append((np.asarray(raw_pos, dtype="<f4").reshape(14, 3) if raw_pos is not None else z_pos).tobytes())
        chunks.append((np.asarray(raw_quat, dtype="<f4").reshape(14, 4) if raw_quat is not None else z_quat).tobytes())

    name_bytes = str(fsm_state_name).encode("ascii", "ignore")[:16].ljust(16, b"\x00")
    hdr = _HDR_STRUCT.pack(
        MAGIC,
        VERSION,
        flags,
        int(tick_seq) & 0xFFFFFFFF,
        int(ctrl_t_mono_ns),
        int(ctrl_t_wall_ns),
        int(fsm_state_id),
        int(control_mode),
        float(fsm_ms),
        float(policy_infer_ms),
        name_bytes,
    )
    return hdr + b"".join(chunks)


def unpack_sidecar_frame(data: bytes, rx_mono_ns: Optional[int] = None) -> Optional[Dict[str, Any]]:
    """Decode one binary UDP sidecar frame; returns None on malformed packets."""
    if len(data) < _HDR_STRUCT.size:
        return None
    (
        magic,
        ver,
        flags,
        tick_seq,
        ctrl_t_mono_ns,
        ctrl_t_wall_ns,
        fsm_state_id,
        control_mode,
        fsm_ms,
        policy_infer_ms,
        name_raw,
    ) = _HDR_STRUCT.unpack_from(data, 0)
    if magic != MAGIC or ver != VERSION:
        return None

    off = _HDR_STRUCT.size
    out: Dict[str, Any] = {
        "tick_seq": int(tick_seq),
        "ctrl_t_mono_ns": int(ctrl_t_mono_ns),
        "ctrl_t_wall_ns": int(ctrl_t_wall_ns),
        "rx_mono_ns": int(time.monotonic_ns() if rx_mono_ns is None else rx_mono_ns),
        "fsm_state_name": name_raw.rstrip(b"\x00").decode("ascii", "ignore") or "UNKNOWN",
        "fsm_state_id": int(fsm_state_id),
        "control_mode": int(control_mode),
        "fsm_ms": float(fsm_ms),
        "policy_infer_ms": float(policy_infer_ms),
    }

    if flags & FLAG_HAS_CMD:
        if off + _CMD_BYTES > len(data):
            return None
        cmd = np.frombuffer(data, dtype="<f4", count=3 * 29, offset=off).astype(np.float64)
        out["cmd_q_d_s"] = cmd[0:29].copy()
        out["cmd_q_d_p"] = cmd[29:58].copy()
        out["cmd_tau_d_p"] = cmd[58:87].copy()
        off += _CMD_BYTES

    if flags & FLAG_HAS_PL:
        if off + _PL_STRUCT.size > len(data):
            return None
        pl_flags, alpha, br_alpha, p_bef, p_aft, peak_w, b0, b1, b2, b3, b4 = _PL_STRUCT.unpack_from(data, off)
        off += _PL_STRUCT.size
        out["power_limit_stats"] = {
            "active": bool(pl_flags & 1),
            "clipped": bool(pl_flags & 2),
            "alpha": float(alpha),
            "branch_alpha": float(br_alpha),
            "p_before_w": float(p_bef),
            "p_after_w": float(p_aft),
            "peak_power_w": float(peak_w),
            "branch_currents_a": np.array([b0, b1, b2, b3, b4], dtype=np.float64),
        }

    if flags & FLAG_HAS_PICO:
        if off + _PICO_HDR_STRUCT.size + _PICO_ARR_BYTES > len(data):
            return None
        (
            pico_t_mono_ns,
            pico_t_wall_ns,
            pico_age_ms,
            retarget_ms,
            ref_pelvis_z,
            blend_u,
            pflags,
            right_a_seq,
            vmask_bits,
        ) = _PICO_HDR_STRUCT.unpack_from(data, off)
        off += _PICO_HDR_STRUCT.size
        arr = np.frombuffer(data, dtype="<f4", count=196, offset=off).astype(np.float32)
        off += _PICO_ARR_BYTES
        vmask = np.array([bool((vmask_bits >> i) & 1) for i in range(14)], dtype=bool)
        out["pico_state"] = {
            "pico_t_mono_ns": int(pico_t_mono_ns),
            "pico_t_wall_ns": int(pico_t_wall_ns),
            "pico_age_ms": float(pico_age_ms),
            "retarget_ms": float(retarget_ms),
            "ref_pelvis_z": float(ref_pelvis_z),
            "blend_u": float(blend_u),
            "connected": bool(pflags & PICO_FLAG_CONNECTED),
            "teleop_paused": bool(pflags & PICO_FLAG_PAUSED),
            "l1_degraded": bool(pflags & PICO_FLAG_L1_DEGRADED),
            "l2_frozen": bool(pflags & PICO_FLAG_L2_FROZEN),
            "blend_mode": ID_TO_BLEND_MODE.get((pflags >> 4) & 0xF, ""),
            "right_a_seq": int(right_a_seq),
            "valid_mask": vmask,
            "ret_pos_w": arr[0:42].reshape(14, 3).copy(),
            "ret_quat_wxyz": arr[42:98].reshape(14, 4).copy(),
            "raw_pos": arr[98:140].reshape(14, 3).copy(),
            "raw_quat_wxyz": arr[140:196].reshape(14, 4).copy(),
        }

    return out


class TelemetrySidecarTX:
    """Fire-and-forget non-blocking UDP transmitter embedded in the 50 Hz control loop."""

    def __init__(self, target: str = "127.0.0.1:9770") -> None:
        self.target: Tuple[str, int] = parse_target_addr(target)
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self._sock.setblocking(False)
        self._tick_seq = 0
        self.sent_count = 0
        self.drop_count = 0

    def emit(
        self,
        *,
        ctrl_t_mono_ns: int,
        ctrl_t_wall_ns: int,
        fsm_state_name: str,
        fsm_state_id: int,
        fsm_ms: float,
        policy_infer_ms: float = 0.0,
        control_mode: int = -1,
        cmd_q_d_s: Optional[np.ndarray] = None,
        cmd_q_d_p: Optional[np.ndarray] = None,
        cmd_tau_d_p: Optional[np.ndarray] = None,
        power_limit_stats: Optional[Dict[str, Any]] = None,
        pico_state: Optional[Dict[str, Any]] = None,
    ) -> None:
        self._tick_seq += 1
        try:
            raw = pack_sidecar_frame(
                tick_seq=self._tick_seq,
                ctrl_t_mono_ns=ctrl_t_mono_ns,
                ctrl_t_wall_ns=ctrl_t_wall_ns,
                fsm_state_name=fsm_state_name,
                fsm_state_id=fsm_state_id,
                fsm_ms=fsm_ms,
                policy_infer_ms=policy_infer_ms,
                control_mode=control_mode,
                cmd_q_d_s=cmd_q_d_s,
                cmd_q_d_p=cmd_q_d_p,
                cmd_tau_d_p=cmd_tau_d_p,
                power_limit_stats=power_limit_stats,
                pico_state=pico_state,
            )
            self._sock.sendto(raw, self.target)
            self.sent_count += 1
        except OSError:
            self.drop_count += 1

    def close(self) -> None:
        try:
            self._sock.close()
        except Exception:
            pass


class TelemetrySidecarRX:
    """Background UDP sidecar receiver for out-of-process tick-locked recording."""

    def __init__(
        self,
        host: str = "0.0.0.0",
        port: int = 9770,
        on_frame: Optional[Callable[[Dict[str, Any]], None]] = None,
    ) -> None:
        self.host = str(host)
        self.port = int(port)
        self._on_frame = on_frame
        self._sock: Optional[socket.socket] = None
        self._thread: Optional[threading.Thread] = None
        self._stop_ev = threading.Event()
        self._frame_ev = threading.Event()
        self._lock = threading.Lock()
        self._latest: Optional[Dict[str, Any]] = None
        self.rx_count = 0
        self.bad_count = 0

    def start(self) -> int:
        if self._thread is not None and self._thread.is_alive():
            return self.port
        sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        sock.bind((self.host, self.port))
        sock.settimeout(0.05)
        self._sock = sock
        self.port = int(sock.getsockname()[1])
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._loop, name="xmimic-sidecar-rx", daemon=True)
        self._thread.start()
        return self.port

    def _loop(self) -> None:
        assert self._sock is not None
        while not self._stop_ev.is_set():
            try:
                data, _ = self._sock.recvfrom(4096)
            except socket.timeout:
                continue
            except OSError:
                break
            # Drain any queued packets so we always deliver the freshest control tick
            while select.select([self._sock], [], [], 0.0)[0]:
                try:
                    data, _ = self._sock.recvfrom(4096)
                except OSError:
                    break
            rx_ns = time.monotonic_ns()
            frame = unpack_sidecar_frame(data, rx_mono_ns=rx_ns)
            if frame is None:
                self.bad_count += 1
                continue
            with self._lock:
                self._latest = frame
                self.rx_count += 1
            self._frame_ev.set()
            if self._on_frame is not None:
                try:
                    self._on_frame(frame)
                except Exception:
                    pass

    def wait_next(self, timeout_s: float) -> Optional[Dict[str, Any]]:
        """Block up to `timeout_s` waiting for a fresh 50 Hz control tick (tick-lock)."""
        if self._frame_ev.wait(timeout=max(0.001, float(timeout_s))):
            self._frame_ev.clear()
            with self._lock:
                return dict(self._latest) if self._latest is not None else None
        return None

    def latest(self, max_age_s: float = 0.25) -> Optional[Dict[str, Any]]:
        with self._lock:
            if self._latest is None:
                return None
            age_s = (time.monotonic_ns() - int(self._latest["rx_mono_ns"])) * 1e-9
            if age_s > max_age_s:
                return None
            return dict(self._latest)

    def stop(self) -> None:
        self._stop_ev.set()
        self._frame_ev.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except Exception:
                pass
            self._sock = None
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None
