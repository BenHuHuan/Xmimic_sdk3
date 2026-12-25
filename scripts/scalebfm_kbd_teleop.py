#!/usr/bin/env python3
"""ScaleBFM Keyboard Hold-to-Move Teleop Sender (PICO-free gentle locomotion mode).

Streams XRoboToolkit-compatible UDP JSON packets (`14x7 pico_yup`, `ankles_valid=False`)
directly to Jetson AGX Thor (`192.168.41.2:9765`) or local sim (`127.0.0.1:9765`).
Because `ankles_valid=False`, `FSMStateScaleBFM` automatically hot-switches to `VR-3`
(mode=2: pelvis + wrists) with ZERO changes or restarts on Thor — ScaleBFM's own
locomotion transformer generates natural balanced small steps and plants both feet
immediately on key release!

Key bindings (hold to move, release to stop immediately):
  Numpad 8 / KP_Up    (or Up / W)   : Brisk walk forward  (+vx, default 0.55 m/s + athletic gait posture)
  Numpad 2 / KP_Down  (or Down / S) : Walk backward       (-vx, default 0.45 m/s + athletic gait posture)
  Numpad 4 / KP_Left  (or Left / A) : Strafe left         (+vy, default 0.50 m/s)
  Numpad 6 / KP_Right (or Right / D): Strafe right        (-vy, default 0.50 m/s)
  F1                                : Turn CCW / left     (+wz, default 0.60 rad/s = 34 deg/s)
  F2                                : Turn CW  / right    (-wz, default 0.60 rad/s = 34 deg/s)
  Space / Numpad 5                  : Instant stop (zero all velocities & return upright)
  Enter / KP_Enter / T              : Toggle STANDBY <-> LIVE (same as PICO Right-A)
  - / + (or KP_Subtract / KP_Add)   : Adjust speed scale live (0.50x .. 2.00x, step 0.15x)
  Esc / Q                           : Return to STANDBY and exit cleanly
"""

from __future__ import annotations

import argparse
import json
import math
import os
import select
import socket
import sys
import threading
import time
from pathlib import Path
from typing import Dict, Optional, Set, Tuple

import numpy as np

# Allow running both from repo root (`python3 scripts/scalebfm_kbd_teleop.py`) and via `cli.py`
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SDK_DIR = _REPO_ROOT / "sdk"
if str(_SDK_DIR) not in sys.path:
    sys.path.insert(0, str(_SDK_DIR))

from teleop.retarget_direct_se3 import (  # noqa: E402
    R_PICO_YUP_TO_ROBOT_ZUP,
    TIANGONG3_CANONICAL_STAND_POS,
    TIANGONG3_CANONICAL_STAND_QUAT_WXYZ,
    _PICO_FIXED_ARM_ROT_OFFSETS_WXYZ,
    _TG3_LEN_FOREARM,
    _TG3_LEN_UPPER_ARM,
    _TG3_PELVIS_TO_WAIST,
    _TG3_WAIST_TO_SHDR_L,
    _TG3_WAIST_TO_SHDR_R,
)

# Inverse of R_PICO_YUP_TO_ROBOT_ZUP (orthogonal matrix -> transpose)
_R_ZUP_TO_PICO = R_PICO_YUP_TO_ROBOT_ZUP.T.astype(np.float64)


def _quat_mul_wxyz(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aw, ax, ay, az = a[..., 0], a[..., 1], a[..., 2], a[..., 3]
    bw, bx, by, bz = b[..., 0], b[..., 1], b[..., 2], b[..., 3]
    return np.stack(
        (
            aw * bw - ax * bx - ay * by - az * bz,
            aw * bx + ax * bw + ay * bz - az * by,
            aw * by - ax * bz + ay * bw + az * bx,
            aw * bz + ax * by - ay * bx + az * bw,
        ),
        axis=-1,
    )


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    out = np.asarray(q, dtype=np.float64).copy()
    out[..., 1:] *= -1.0
    return out


def _quat_apply_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    qv = q[..., 1:]
    uv = np.cross(qv, v)
    uuv = np.cross(qv, uv)
    return v + 2.0 * (q[..., :1] * uv + uuv)


def _euler_xyz_to_quat_wxyz(roll: float, pitch: float, yaw: float) -> np.ndarray:
    cr, sr = math.cos(0.5 * roll), math.sin(0.5 * roll)
    cp, sp = math.cos(0.5 * pitch), math.sin(0.5 * pitch)
    cy, sy = math.cos(0.5 * yaw), math.sin(0.5 * yaw)
    return np.array(
        [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ],
        dtype=np.float64,
    )


def _rotmat_to_quat_wxyz(m: np.ndarray) -> np.ndarray:
    """Convert 3x3 rotation matrix to unit quaternion [w, x, y, z]."""
    tr = float(m[0, 0] + m[1, 1] + m[2, 2])
    if tr > 0.0:
        s = math.sqrt(tr + 1.0) * 2.0
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    return q / max(float(np.linalg.norm(q)), 1e-12)


_Q_PICO_TO_ZUP = _rotmat_to_quat_wxyz(R_PICO_YUP_TO_ROBOT_ZUP)
_Q_ZUP_TO_PICO = _quat_conj_wxyz(_Q_PICO_TO_ZUP)
_Q_ARM_OFF_INV = _quat_conj_wxyz(_PICO_FIXED_ARM_ROT_OFFSETS_WXYZ)

# Canonical Tiangong 3 standing pose anchored at z = 0.935 m so DirectSE3Retargeter's
# auto_height_scale (0.935 / pelvis_h) yields exact scale_factor = 1.000 when ankles are masked!
_CANON_ZUP_POS = TIANGONG3_CANONICAL_STAND_POS.astype(np.float64).copy()
_CANON_ZUP_POS[:, 2] += 0.935
_CANON_ZUP_QUAT = TIANGONG3_CANONICAL_STAND_QUAT_WXYZ.astype(np.float64).copy()

# Valid mask: pelvis(0) + torso(7) + arms(8..13) = 1; legs/ankles(1..6) = 0 -> auto VR-3 (mode=2)!
_KBD_VALID_MASK = [1, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1]

# Action identifiers
ACT_FWD = "fwd"
ACT_BACK = "back"
ACT_LEFT = "left"
ACT_RIGHT = "right"
ACT_CCW = "ccw"
ACT_CW = "cw"

# Tkinter keysym -> action mapping (supports Numpad regardless of NumLock + Arrows + WASD + F1/F2)
TK_KEYSYM_TO_ACTION: Dict[str, str] = {
    "KP_8": ACT_FWD,
    "KP_Up": ACT_FWD,
    "Up": ACT_FWD,
    "w": ACT_FWD,
    "W": ACT_FWD,
    "KP_2": ACT_BACK,
    "KP_Down": ACT_BACK,
    "Down": ACT_BACK,
    "s": ACT_BACK,
    "S": ACT_BACK,
    "KP_4": ACT_LEFT,
    "KP_Left": ACT_LEFT,
    "Left": ACT_LEFT,
    "a": ACT_LEFT,
    "A": ACT_LEFT,
    "KP_6": ACT_RIGHT,
    "KP_Right": ACT_RIGHT,
    "Right": ACT_RIGHT,
    "d": ACT_RIGHT,
    "D": ACT_RIGHT,
    "F1": ACT_CCW,
    "F2": ACT_CW,
}

# Pure-terminal raw escape sequence / byte -> action mapping (for SSH / headless fallback)
TERM_SEQ_TO_ACTION: Dict[str, str] = {
    "8": ACT_FWD,
    "\x1b[A": ACT_FWD,
    "\x1bOA": ACT_FWD,
    "\x1bOx": ACT_FWD,
    "w": ACT_FWD,
    "W": ACT_FWD,
    "2": ACT_BACK,
    "\x1b[B": ACT_BACK,
    "\x1bOB": ACT_BACK,
    "\x1bOr": ACT_BACK,
    "s": ACT_BACK,
    "S": ACT_BACK,
    "4": ACT_LEFT,
    "\x1b[D": ACT_LEFT,
    "\x1bOD": ACT_LEFT,
    "\x1bOt": ACT_LEFT,
    "a": ACT_LEFT,
    "A": ACT_LEFT,
    "6": ACT_RIGHT,
    "\x1b[C": ACT_RIGHT,
    "\x1bOC": ACT_RIGHT,
    "\x1bOv": ACT_RIGHT,
    "d": ACT_RIGHT,
    "D": ACT_RIGHT,
    "\x1bOP": ACT_CCW,
    "\x1b[11~": ACT_CCW,
    "\x1b[[A": ACT_CCW,
    "\x1bOQ": ACT_CW,
    "\x1b[12~": ACT_CW,
    "\x1b[[B": ACT_CW,
}


class KeyboardTeleopState:
    """Thread-safe virtual operator pose integrator with athletic walking posture & instant stop."""

    def __init__(
        self,
        *,
        vx_mps: float = 0.55,
        vx_back_mps: Optional[float] = None,
        vy_mps: float = 0.50,
        wz_rps: float = 0.60,
        min_scale: float = 0.50,
        max_scale: float = 2.00,
        athletic_posture: bool = True,
    ):
        self.base_vx = float(vx_mps)
        self.base_vx_back = float(vx_back_mps) if vx_back_mps is not None else min(float(vx_mps), 0.45)
        self.base_vy = float(vy_mps)
        self.base_wz = float(wz_rps)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.athletic_posture = bool(athletic_posture)

        self._lock = threading.Lock()
        self.scale: float = 1.0
        self.held_actions: Set[str] = set()
        self.op_x: float = 0.0
        self.op_y: float = 0.0
        self.op_yaw: float = 0.0
        self.cur_vx: float = 0.0
        self.cur_vy: float = 0.0
        self.cur_wz: float = 0.0
        self.gait_phase: float = 0.0
        self.move_env: float = 0.0
        self.swing_env: float = 0.0
        self.toggle_teleop_seq: int = 0
        self.live_hint: bool = False
        self.packets_sent: int = 0

    def set_action(self, action: str, pressed: bool) -> None:
        with self._lock:
            if pressed:
                self.held_actions.add(action)
            else:
                self.held_actions.discard(action)

    def clear_all_actions(self) -> None:
        """Immediately zero all held motion keys (dead-man release / FocusOut / Space)."""
        with self._lock:
            self.held_actions.clear()
            self.cur_vx = 0.0
            self.cur_vy = 0.0
            self.cur_wz = 0.0

    def adjust_scale(self, delta: float) -> float:
        with self._lock:
            self.scale = float(np.clip(round(self.scale + delta, 2), self.min_scale, self.max_scale))
            return self.scale

    def toggle_live(self) -> Tuple[int, bool]:
        with self._lock:
            self.held_actions.clear()
            self.cur_vx = 0.0
            self.cur_vy = 0.0
            self.cur_wz = 0.0
            self.toggle_teleop_seq += 1
            self.live_hint = not self.live_hint
            return self.toggle_teleop_seq, self.live_hint

    def ensure_standby(self) -> int:
        with self._lock:
            self.held_actions.clear()
            self.cur_vx = 0.0
            self.cur_vy = 0.0
            self.cur_wz = 0.0
            if self.live_hint:
                self.toggle_teleop_seq += 1
                self.live_hint = False
            return self.toggle_teleop_seq

    def step(self, dt: float) -> Tuple[float, float, float, float, float, float, int]:
        """Integrate virtual operator pose by `dt` seconds. Zero held keys -> exact 0 velocity."""
        dt_c = min(max(float(dt), 0.0), 0.05)
        with self._lock:
            s = self.scale
            fwd_v = self.base_vx * s if ACT_FWD in self.held_actions else 0.0
            back_v = self.base_vx_back * s if ACT_BACK in self.held_actions else 0.0
            vx = fwd_v - back_v
            vy = ((1.0 if ACT_LEFT in self.held_actions else 0.0) - (1.0 if ACT_RIGHT in self.held_actions else 0.0)) * self.base_vy * s
            wz = ((1.0 if ACT_CCW in self.held_actions else 0.0) - (1.0 if ACT_CW in self.held_actions else 0.0)) * self.base_wz * s
            # Cap combined diagonal planar speed so holding 2 keys never exceeds brisk safe speed
            v_norm = math.hypot(vx, vy)
            v_cap = max(self.base_vx, self.base_vy) * s
            if v_norm > v_cap and v_norm > 1e-6:
                vx *= v_cap / v_norm
                vy *= v_cap / v_norm
            self.cur_vx, self.cur_vy, self.cur_wz = vx, vy, wz

            # Smooth athletic walking posture envelope (fast 0.12s rise, instant 0.07s brake decay)
            move_tgt = min(1.0, math.hypot(vx, vy) / 0.45 + abs(wz) / 0.55)
            swing_tgt = min(1.0, abs(vx) / 0.45 + abs(wz) / 0.55)  # keep arms neutral on pure lateral strafe
            if dt_c > 0.0:
                a_m = 1.0 - math.exp(-dt_c / (0.10 if move_tgt > self.move_env else 0.06))
                a_s = 1.0 - math.exp(-dt_c / (0.10 if swing_tgt > self.swing_env else 0.06))
                self.move_env += (move_tgt - self.move_env) * a_m
                self.swing_env += (swing_tgt - self.swing_env) * a_s
                if self.move_env > 0.02:
                    self.gait_phase = (self.gait_phase + 2.0 * math.pi * 1.65 * dt_c) % (2.0 * math.pi)
                else:
                    self.move_env = 0.0
                    self.swing_env = 0.0

            self.op_yaw += wz * dt_c
            cy, sy = math.cos(self.op_yaw), math.sin(self.op_yaw)
            self.op_x += (cy * vx - sy * vy) * dt_c
            self.op_y += (sy * vx + cy * vy) * dt_c
            return self.op_x, self.op_y, self.op_yaw, vx, vy, wz, self.toggle_teleop_seq

    def posture_cue(self) -> Tuple[float, float, float, float, float]:
        """Return `(move_env, swing_env, gait_phase, cur_vx, cur_vy)` for athletic gait tracking."""
        with self._lock:
            if not self.athletic_posture:
                return 0.0, 0.0, 0.0, 0.0, 0.0
            return self.move_env, self.swing_env, self.gait_phase, self.cur_vx, self.cur_vy

    def snapshot(self) -> Dict[str, object]:
        with self._lock:
            return {
                "held": set(self.held_actions),
                "scale": self.scale,
                "x": self.op_x,
                "y": self.op_y,
                "yaw_deg": math.degrees(self.op_yaw),
                "vx": self.cur_vx,
                "vy": self.cur_vy,
                "wz_dps": math.degrees(self.cur_wz),
                "live": self.live_hint,
                "seq": self.toggle_teleop_seq,
                "tx": self.packets_sent,
            }


def build_pico_yup_packet(
    op_x: float,
    op_y: float,
    op_yaw: float,
    toggle_teleop_seq: int,
    *,
    timestamp_s: Optional[float] = None,
    posture_cue: Tuple[float, float, float, float, float] = (0.0, 0.0, 0.0, 0.0, 0.0),
) -> Dict[str, object]:
    """Encode virtual operator `(op_x, op_y, op_yaw)` + optional athletic walking posture into UDP JSON.

    When moving (`move_env > 0`), applies a kinematically exact Tiangong-3 brisk walking posture
    (gentle -2.5 cm athletic crouch + step bob, slight lean into travel direction, and exact 2-link
    bent-elbow opposite-phase arm swing on forward/back/turn) so the tracking transformer strides
    briskly and straight, then decays cleanly to exact canonical standing on key release.
    """
    move_env, swing_env, gait_phase, cur_vx, cur_vy = posture_cue
    loc_pos = _CANON_ZUP_POS.copy()
    loc_quat = _CANON_ZUP_QUAT.copy()

    if move_env > 1e-3:
        # 1. Athletic pelvis crouch (-2.5 cm) + subtle double-frequency step bob (+1.2 cm)
        dz = (-0.025 + 0.012 * math.cos(2.0 * gait_phase)) * move_env
        loc_pos[:, 2] += dz

        # 2. Gentle lean into velocity (+4.5 deg pitch fwd, -2.5 deg roll lateral strafe)
        pitch_cmd = math.radians(4.5) * float(np.clip(cur_vx / 0.55, -1.0, 1.0)) * move_env
        roll_cmd = math.radians(-2.5) * float(np.clip(cur_vy / 0.50, -1.0, 1.0)) * move_env
        q_lean = _euler_xyz_to_quat_wxyz(roll_cmd, pitch_cmd, 0.0)
        loc_quat[0] = _quat_mul_wxyz(q_lean, loc_quat[0])
        loc_quat[7] = _quat_mul_wxyz(q_lean, loc_quat[7])

        # Re-anchor torso & shoulders rigidly to leaned pelvis/waist (matches DirectSE3Retargeter)
        loc_pos[7] = loc_pos[0] + _quat_apply_wxyz(loc_quat[0], _TG3_PELVIS_TO_WAIST)
        loc_pos[8] = loc_pos[7] + _quat_apply_wxyz(loc_quat[7], _TG3_WAIST_TO_SHDR_L)
        loc_pos[11] = loc_pos[7] + _quat_apply_wxyz(loc_quat[7], _TG3_WAIST_TO_SHDR_R)

        # 3. Kinematically exact 2-link bent-elbow opposite-phase arm swing on fwd/back/turn
        if swing_env > 1e-3:
            sw = math.sin(gait_phase) * swing_env
            dir_sgn = 1.0 if cur_vx >= -0.05 else -1.0
            for sh_i, el_i, wr_i, side in ((8, 9, 10, 1.0), (11, 12, 13, -1.0)):
                # Opposite phase: left arm swings forward when right swings back
                sh_pitch = (-0.12 - 0.36 * sw * dir_sgn * side) * swing_env  # neg pitch = swing forward (+X)
                el_bend = (-0.75 - 0.18 * abs(sw)) * swing_env              # athletic bent elbow
                q_ua = _euler_xyz_to_quat_wxyz(side * 0.10 * swing_env, sh_pitch, 0.0)
                q_fa = _euler_xyz_to_quat_wxyz(side * 0.10 * swing_env, sh_pitch + el_bend, 0.0)
                v_down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
                loc_pos[el_i] = loc_pos[sh_i] + _quat_apply_wxyz(q_ua, v_down) * _TG3_LEN_UPPER_ARM
                loc_pos[wr_i] = loc_pos[el_i] + _quat_apply_wxyz(q_fa, v_down) * _TG3_LEN_FOREARM
                loc_quat[el_i] = q_fa
                loc_quat[wr_i] = q_fa

    q_yaw = np.array([math.cos(0.5 * op_yaw), 0.0, 0.0, math.sin(0.5 * op_yaw)], dtype=np.float64)
    pos_zup = _quat_apply_wxyz(q_yaw[None, :], loc_pos)
    pos_zup[:, 0] += float(op_x)
    pos_zup[:, 1] += float(op_y)
    quat_zup = _quat_mul_wxyz(q_yaw[None, :], loc_quat)

    # Pre-undo fixed PICO T-pose arm offsets so DirectSE3Retargeter restores exact canonical arm quats
    quat_pre = _quat_mul_wxyz(quat_zup, _Q_ARM_OFF_INV)

    # Inverse frame conversion: Robot Z-up -> PICO Y-up
    pos_pico = pos_zup @ _R_ZUP_TO_PICO.T
    quat_pico_wxyz = _quat_mul_wxyz(_quat_mul_wxyz(_Q_ZUP_TO_PICO[None, :], quat_pre), _Q_PICO_TO_ZUP[None, :])
    qn = np.linalg.norm(quat_pico_wxyz, axis=-1, keepdims=True).clip(min=1e-12)
    quat_pico_wxyz = quat_pico_wxyz / qn

    # Pack as (14, 7) [x, y, z, qx, qy, qz, qw] (xyzw matching Thor YAML quat_order="xyzw")
    body_poses = np.empty((14, 7), dtype=np.float64)
    body_poses[:, 0:3] = pos_pico
    body_poses[:, 3] = quat_pico_wxyz[:, 1]
    body_poses[:, 4] = quat_pico_wxyz[:, 2]
    body_poses[:, 5] = quat_pico_wxyz[:, 3]
    body_poses[:, 6] = quat_pico_wxyz[:, 0]

    return {
        "timestamp": float(time.time() if timestamp_s is None else timestamp_s),
        "source": "scalebfm_keyboard_vr3",
        "body_poses": np.round(body_poses, 6).tolist(),
        "valid_mask": list(_KBD_VALID_MASK),
        "buttons": {
            "toggle_teleop_seq": int(toggle_teleop_seq),
        },
    }


def _start_tx_thread(
    state: KeyboardTeleopState,
    stop_evt: threading.Event,
    target_ip: str,
    port: int,
    hz: float,
) -> threading.Thread:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    addr = (str(target_ip), int(port))
    period = 1.0 / max(float(hz), 20.0)

    def _loop() -> None:
        t_prev = time.monotonic()
        next_t = t_prev
        try:
            while not stop_evt.is_set():
                now = time.monotonic()
                dt = now - t_prev
                t_prev = now
                op_x, op_y, op_yaw, _vx, _vy, _wz, seq = state.step(dt)
                pkt = build_pico_yup_packet(op_x, op_y, op_yaw, seq, posture_cue=state.posture_cue())
                try:
                    sock.sendto(json.dumps(pkt, separators=(",", ":")).encode("utf-8"), addr)
                    with state._lock:
                        state.packets_sent += 1
                except OSError:
                    pass
                next_t += period
                rem = next_t - time.monotonic()
                if rem > 0.0:
                    time.sleep(rem)
                else:
                    next_t = time.monotonic()
        finally:
            # Emit 3 final zero-velocity packets before closing socket
            op_x, op_y, op_yaw, _vx, _vy, _wz, seq = state.step(0.0)
            final_pkt = json.dumps(build_pico_yup_packet(op_x, op_y, op_yaw, seq), separators=(",", ":")).encode("utf-8")
            for _ in range(3):
                try:
                    sock.sendto(final_pkt, addr)
                except OSError:
                    break
                time.sleep(0.015)
            sock.close()

    th = threading.Thread(target=_loop, name="scalebfm-kbd-tx", daemon=True)
    th.start()
    return th


def _run_tk_gui(state: KeyboardTeleopState, stop_evt: threading.Event, target_ip: str, port: int, hz: float) -> None:
    import tkinter as tk

    root = tk.Tk()
    root.title("ScaleBFM 键盘小幅遥操 (VR-3 · 松手即停)")
    root.configure(bg="#0f172a")
    root.resizable(False, False)

    # X11 auto-repeat fires KeyRelease immediately followed (<10 ms) by KeyPress.
    # Debouncing KeyRelease by 28 ms gives TRUE hardware hold-to-move and <30 ms dead stop!
    pending_releases: Dict[str, str] = {}

    def _finish_release(action: str) -> None:
        pending_releases.pop(action, None)
        state.set_action(action, False)

    def _on_press(ev: tk.Event) -> str:
        ks = ev.keysym
        if ks in ("Escape", "q", "Q"):
            _on_close()
            return "break"
        if ks in ("space", "KP_5", "KP_Begin"):
            for aid in list(pending_releases.values()):
                root.after_cancel(aid)
            pending_releases.clear()
            state.clear_all_actions()
            return "break"
        if ks in ("Return", "KP_Enter", "t", "T"):
            state.toggle_live()
            return "break"
        if ks in ("plus", "equal", "KP_Add"):
            state.adjust_scale(+0.15)
            return "break"
        if ks in ("minus", "underscore", "KP_Subtract"):
            state.adjust_scale(-0.15)
            return "break"
        action = TK_KEYSYM_TO_ACTION.get(ks)
        if action is not None:
            prev_after = pending_releases.pop(action, None)
            if prev_after is not None:
                root.after_cancel(prev_after)
            state.set_action(action, True)
            return "break"
        return ""

    def _on_release(ev: tk.Event) -> str:
        action = TK_KEYSYM_TO_ACTION.get(ev.keysym)
        if action is not None:
            prev_after = pending_releases.pop(action, None)
            if prev_after is not None:
                root.after_cancel(prev_after)
            pending_releases[action] = root.after(28, lambda a=action: _finish_release(a))
            return "break"
        return ""

    def _on_focus_out(_ev: tk.Event) -> None:
        for aid in list(pending_releases.values()):
            root.after_cancel(aid)
        pending_releases.clear()
        state.clear_all_actions()

    def _on_close() -> None:
        state.ensure_standby()
        stop_evt.set()
        root.after(80, root.destroy)

    # Header
    hdr = tk.Frame(root, bg="#0f172a", padx=16, pady=12)
    hdr.pack(fill="x")
    tk.Label(
        hdr,
        text="ScaleBFM 键盘小幅遥操  (VR-3 自动接管 · 松手即停)",
        font=("DejaVu Sans", 13, "bold"),
        fg="#f8fafc",
        bg="#0f172a",
    ).pack(anchor="w")
    tk.Label(
        hdr,
        text=f"UDP 目标: {target_ip}:{port} @ {hz:.0f} Hz   |   Enter 切入/退出 LIVE   |   Space 急停   |   -/+ 调速",
        font=("DejaVu Sans Mono", 9),
        fg="#94a3b8",
        bg="#0f172a",
    ).pack(anchor="w", pady=(3, 0))

    # Status pill row
    stat_f = tk.Frame(root, bg="#1e293b", padx=14, pady=10, highlightbackground="#334155", highlightthickness=1)
    stat_f.pack(fill="x", padx=16, pady=(0, 10))
    lbl_mode = tk.Label(stat_f, text="STANDBY (按 Enter 切入 LIVE)", font=("DejaVu Sans", 11, "bold"), fg="#fbbf24", bg="#1e293b")
    lbl_mode.pack(side="left")
    lbl_scale = tk.Label(stat_f, text="幅度: 1.00x", font=("DejaVu Sans Mono", 10, "bold"), fg="#38bdf8", bg="#1e293b")
    lbl_scale.pack(side="right")

    # 6-key live indicator grid
    grid = tk.Frame(root, bg="#0f172a", padx=16, pady=4)
    grid.pack()
    tiles: Dict[str, tk.Label] = {}

    def _make_tile(r: int, c: int, act: str, title: str, sub: str) -> None:
        lbl = tk.Label(
            grid,
            text=f"{title}\n{sub}",
            width=15,
            height=3,
            font=("DejaVu Sans", 10, "bold"),
            fg="#cbd5e1",
            bg="#1e293b",
            relief="flat",
            highlightbackground="#475569",
            highlightthickness=1,
        )
        lbl.grid(row=r, column=c, padx=6, pady=6)
        tiles[act] = lbl

    _make_tile(0, 0, ACT_CCW, "F1  逆时针左转", f"+{math.degrees(state.base_wz):.0f} deg/s")
    _make_tile(0, 1, ACT_FWD, "小键盘 8 / ↑", f"往前走 +{state.base_vx:.2f} m/s")
    _make_tile(0, 2, ACT_CW, "F2  顺时针右转", f"-{math.degrees(state.base_wz):.0f} deg/s")
    _make_tile(1, 0, ACT_LEFT, "小键盘 4 / ←", f"左横移 +{state.base_vy:.2f} m/s")
    stop_lbl = tk.Label(
        grid,
        text="小键盘 5 / Space\n松手即停",
        width=15,
        height=3,
        font=("DejaVu Sans", 10, "bold"),
        fg="#fca5a5",
        bg="#2b1721",
        highlightbackground="#7f1d1d",
        highlightthickness=1,
    )
    stop_lbl.grid(row=1, column=1, padx=6, pady=6)
    _make_tile(1, 2, ACT_RIGHT, "小键盘 6 / →", f"右横移 -{state.base_vy:.2f} m/s")
    _make_tile(2, 1, ACT_BACK, "小键盘 2 / ↓", f"往后走 -{state.base_vx_back:.2f} m/s")

    # Telemetry footer
    foot = tk.Frame(root, bg="#0f172a", padx=16, pady=12)
    foot.pack(fill="x")
    lbl_cmd = tk.Label(
        foot,
        text="CMD  vx=+0.00  vy=+0.00 m/s  wz=+0.0 d/s   |   Pose (0.00, 0.00)m  0.0d",
        font=("DejaVu Sans Mono", 9),
        fg="#e2e8f0",
        bg="#0f172a",
    )
    lbl_cmd.pack(anchor="w")

    def _refresh() -> None:
        if stop_evt.is_set():
            return
        snap = state.snapshot()
        held = snap["held"]
        assert isinstance(held, set)
        if snap["live"]:
            lbl_mode.configure(text=f"● LIVE 遥操激活中 (seq={snap['seq']} · 按 Enter 暂停)", fg="#34d399")
        else:
            lbl_mode.configure(text=f"● STANDBY 站立待机 (seq={snap['seq']} · 按 Enter 切入 LIVE)", fg="#fbbf24")
        lbl_scale.configure(text=f"幅度: {snap['scale']:.2f}x  |  TX {snap['tx']}")
        for act, tile in tiles.items():
            if act in held:
                tile.configure(bg="#059669", fg="#ffffff", highlightbackground="#34d399")
            else:
                tile.configure(bg="#1e293b", fg="#cbd5e1", highlightbackground="#475569")
        lbl_cmd.configure(
            text=(
                f"CMD  vx={snap['vx']:+5.2f}  vy={snap['vy']:+5.2f} m/s  wz={snap['wz_dps']:+5.1f} d/s   |   "
                f"Virtual ({snap['x']:+5.2f}, {snap['y']:+5.2f})m  {snap['yaw_deg']:+5.1f}d"
            )
        )
        root.after(40, _refresh)

    root.bind_all("<KeyPress>", _on_press)
    root.bind_all("<KeyRelease>", _on_release)
    root.bind("<FocusOut>", _on_focus_out)
    root.protocol("WM_DELETE_WINDOW", _on_close)
    root.focus_force()
    _refresh()
    root.mainloop()


def _run_terminal_fallback(state: KeyboardTeleopState, stop_evt: threading.Event, target_ip: str, port: int, hz: float) -> None:
    """Raw ANSI stdin dead-man hold fallback when running over SSH without X11 DISPLAY."""
    import termios
    import tty

    if not sys.stdin.isatty():
        raise RuntimeError("Terminal mode requires an interactive TTY (use `ssh -t ...` or run on laptop GUI).")

    fd = sys.stdin.fileno()
    old_attr = termios.tcgetattr(fd)
    last_hit: Dict[str, float] = {}
    hit_count: Dict[str, int] = {}

    print(
        "\n=================================================================\n"
        f"  ScaleBFM 键盘小幅遥操 (纯终端模式 -> {target_ip}:{port} @ {hz:.0f} Hz)\n"
        "  小键盘 8/2/4/6 (或方向键/WASD) : 前/后/左横/右横 (长按走，松手即停)\n"
        "  F1 / F2                        : 逆时针左转 / 顺时针右转\n"
        "  Enter / T                      : 切入/退出 LIVE (等效右手 A 键)\n"
        "  Space / 5                      : 立刻清零停稳   |   -/+ : 微调幅度\n"
        "  Q / Ctrl+C                     : 回 STANDBY 并退出\n"
        "=================================================================",
        flush=True,
    )

    try:
        tty.setraw(fd)
        while not stop_evt.is_set():
            now = time.monotonic()
            rlist, _, _ = select.select([fd], [], [], 0.03)
            if rlist:
                ch = os.read(fd, 16).decode("utf-8", errors="ignore")
                if not ch:
                    continue
                if ch in ("\x03", "q", "Q"):
                    break
                if ch in ("\r", "\n", "t", "T"):
                    last_hit.clear()
                    hit_count.clear()
                    state.toggle_live()
                elif ch in (" ", "5"):
                    last_hit.clear()
                    hit_count.clear()
                    state.clear_all_actions()
                elif ch in ("+", "="):
                    state.adjust_scale(+0.15)
                elif ch in ("-", "_"):
                    state.adjust_scale(-0.15)
                else:
                    act = TERM_SEQ_TO_ACTION.get(ch)
                    if act is not None:
                        prev_t = last_hit.get(act, -1e9)
                        hit_count[act] = (hit_count.get(act, 0) + 1) if (now - prev_t) < 0.60 else 1
                        last_hit[act] = now
                        state.set_action(act, True)

            # Adaptive dead-man release: 0.45s on initial key-repeat gap, then crisp 0.16s once repeating!
            now = time.monotonic()
            for act in list(last_hit.keys()):
                timeout = 0.16 if hit_count.get(act, 1) >= 2 else 0.45
                if (now - last_hit[act]) > timeout:
                    last_hit.pop(act, None)
                    hit_count.pop(act, None)
                    state.set_action(act, False)

            snap = state.snapshot()
            held_s = ",".join(sorted(snap["held"])) if snap["held"] else "STOP"  # type: ignore[arg-type]
            mode_s = "LIVE   " if snap["live"] else "STANDBY"
            sys.stdout.write(
                f"\r[{mode_s}] held={held_s:<10s} scale={snap['scale']:.2f}x "
                f"cmd=({snap['vx']:+.2f},{snap['vy']:+.2f}m/s,{snap['wz_dps']:+5.1f}d/s) "
                f"tx={snap['tx']}   "
            )
            sys.stdout.flush()
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_attr)
        state.ensure_standby()
        stop_evt.set()
        print("\n[scalebfm_kbd_teleop] Stopped cleanly.", flush=True)


def parse_args(argv: Optional[list[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(description="ScaleBFM keyboard hold-to-move gentle teleop (PICO-free VR-3 mode)")
    ap.add_argument("--target-ip", default="192.168.41.2", help="Thor IP (default: 192.168.41.2; use 127.0.0.1 for local sim)")
    ap.add_argument("--port", type=int, default=9765, help="ScaleBFM UDP teleop port (default: 9765)")
    ap.add_argument("--hz", type=float, default=60.0, help="UDP stream rate in Hz (default: 60)")
    ap.add_argument("--vx", type=float, default=0.55, help="Walk forward speed m/s (default: 0.55)")
    ap.add_argument("--vx-back", type=float, default=0.45, help="Walk backward speed m/s (default: 0.45)")
    ap.add_argument("--vy", type=float, default=0.50, help="Left/right strafe speed m/s (default: 0.50)")
    ap.add_argument("--wz", type=float, default=0.60, help="F1/F2 yaw turn rate rad/s (default: 0.60 ~ 34 deg/s)")
    ap.add_argument("--no-athletic-posture", action="store_true", help="Disable brisk walking arm-swing/lean posture cue")
    ap.add_argument("--terminal", action="store_true", help="Force raw terminal mode instead of X11 Tkinter hold window")
    return ap.parse_args(argv)


def main(argv: Optional[list[str]] = None) -> int:
    args = parse_args(argv)
    state = KeyboardTeleopState(
        vx_mps=args.vx,
        vx_back_mps=args.vx_back,
        vy_mps=args.vy,
        wz_rps=args.wz,
        athletic_posture=(not args.no_athletic_posture),
    )
    stop_evt = threading.Event()
    tx_th = _start_tx_thread(state, stop_evt, args.target_ip, args.port, args.hz)

    use_gui = (not args.terminal) and bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    if use_gui:
        try:
            _run_tk_gui(state, stop_evt, args.target_ip, args.port, args.hz)
        except Exception as exc:
            print(f"[scalebfm_kbd_teleop] GUI unavailable ({exc}); falling back to terminal mode.", flush=True)
            _run_terminal_fallback(state, stop_evt, args.target_ip, args.port, args.hz)
    else:
        _run_terminal_fallback(state, stop_evt, args.target_ip, args.port, args.hz)

    stop_evt.set()
    tx_th.join(timeout=1.0)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
