"""Thread-safe monotonic ring buffer with vectorized SLERP for causal ScaleBFM teleop.

Implements ScaleBridge's causal lookahead strategy:
  Given future_idx = [0, 1, 2, 3, 4, 10] and policy_dt = 0.02s (200ms lookahead),
  queries [t_now - 0.20, t_now - 0.18, ..., t_now - 0.12, t_now] so the policy
  receives exact, zero-extrapolation future human motion while keeping the 50 Hz
  control loop O(K) and lock-light (< 0.05 ms).
"""

from __future__ import annotations

import bisect
import threading
import time
from typing import Optional, Sequence, Tuple

import numpy as np

from .protocol import ReferencePoseFrame


def batch_slerp_wxyz(q0: np.ndarray, q1: np.ndarray, u: float) -> np.ndarray:
    """Vectorized shortest-arc SLERP for wxyz quaternions of shape (B, 4)."""
    dot = np.sum(q0 * q1, axis=-1, keepdims=True)
    q1_adj = np.where(dot < 0.0, -q1, q1)
    dot_abs = np.clip(np.abs(dot), 0.0, 1.0)

    close = dot_abs > 0.9995
    theta = np.arccos(dot_abs)
    sin_theta = np.sin(theta)
    sin_safe = np.where(sin_theta < 1e-12, 1.0, sin_theta)
    a = np.sin((1.0 - u) * theta) / sin_safe
    b = np.sin(u * theta) / sin_safe
    q_slerp = a * q0 + b * q1_adj

    q_lerp = (1.0 - u) * q0 + u * q1_adj
    q_lerp = q_lerp / np.linalg.norm(q_lerp, axis=-1, keepdims=True).clip(min=1e-12)

    out = np.where(close, q_lerp, q_slerp)
    out = out / np.linalg.norm(out, axis=-1, keepdims=True).clip(min=1e-12)
    return out.astype(np.float32)


class PoseRingBuffer:
    """Fixed-capacity thread-safe ring buffer for 14-body reference poses."""

    def __init__(self, max_frames: int = 2000, num_bodies: int = 14):
        self.max_frames = int(max_frames)
        self.num_bodies = int(num_bodies)
        self._lock = threading.Lock()
        self._ts = np.zeros(self.max_frames, dtype=np.float64)
        self._pos = np.zeros((self.max_frames, self.num_bodies, 3), dtype=np.float32)
        self._quat = np.zeros((self.max_frames, self.num_bodies, 4), dtype=np.float32)
        self._quat[..., 0] = 1.0
        self._valid = np.zeros((self.max_frames, self.num_bodies), dtype=bool)
        self._size = 0
        self._head = 0
        self._total_written = 0
        self._source_name = "unknown"

    def clear(self) -> None:
        with self._lock:
            self._size = 0
            self._head = 0

    def append(
        self,
        t_mono: float,
        pos: np.ndarray,
        quat_wxyz: np.ndarray,
        valid_mask: np.ndarray,
        source_name: str = "unknown",
    ) -> None:
        pos_f = np.asarray(pos, dtype=np.float32)
        quat_f = np.asarray(quat_wxyz, dtype=np.float32)
        valid_b = np.asarray(valid_mask, dtype=bool)
        if pos_f.shape != (self.num_bodies, 3) or quat_f.shape != (self.num_bodies, 4):
            raise ValueError(f"Expected ({self.num_bodies},3)/(4), got {pos_f.shape}/{quat_f.shape}")
        if not (np.isfinite(pos_f).all() and np.isfinite(quat_f).all()):
            return
        qn = np.linalg.norm(quat_f, axis=-1, keepdims=True).clip(min=1e-8)
        quat_f = quat_f / qn

        with self._lock:
            # Enforce strictly non-decreasing monotonic timestamps
            if self._size > 0:
                last_idx = (self._head - 1) % self.max_frames
                if t_mono <= self._ts[last_idx]:
                    t_mono = self._ts[last_idx] + 1e-6
            idx = self._head
            self._ts[idx] = float(t_mono)
            self._pos[idx] = pos_f
            self._quat[idx] = quat_f
            self._valid[idx] = valid_b
            self._head = (idx + 1) % self.max_frames
            if self._size < self.max_frames:
                self._size += 1
            self._total_written += 1
            self._source_name = source_name

    def latest(self) -> Optional[ReferencePoseFrame]:
        with self._lock:
            if self._size == 0:
                return None
            idx = (self._head - 1) % self.max_frames
            return ReferencePoseFrame(
                t_mono=float(self._ts[idx]),
                body_pos_w=self._pos[idx].copy(),
                body_quat_wxyz=self._quat[idx].copy(),
                valid_mask=self._valid[idx].copy(),
                source_name=self._source_name,
            )

    def stats(self, now_mono: Optional[float] = None) -> Tuple[int, float, float, int]:
        """Return (size, frame_age_s, buffer_span_s, total_written)."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        with self._lock:
            if self._size == 0:
                return 0, float("inf"), 0.0, self._total_written
            newest = (self._head - 1) % self.max_frames
            oldest = (self._head - self._size) % self.max_frames
            age = max(0.0, now - float(self._ts[newest]))
            span = max(0.0, float(self._ts[newest] - self._ts[oldest]))
            return self._size, age, span, self._total_written

    def _ordered_indices_and_ts_unlocked(self) -> Tuple[np.ndarray, np.ndarray]:
        if self._size < self.max_frames:
            order = np.arange(self._size, dtype=np.int64)
            return order, self._ts[: self._size]
        order = np.concatenate(
            (np.arange(self._head, self.max_frames, dtype=np.int64), np.arange(0, self._head, dtype=np.int64))
        )
        return order, self._ts[order]

    def recent_motion_span_m(self, window_s: float = 0.45) -> Optional[float]:
        """Return max abs 3D position change (meters) across all 14 links over the last `window_s`.

        Returns ``None`` if the buffer has fewer than 2 frames or spans less than ``0.7 * window_s``,
        so freshly started streams are never falsely flagged as frozen.
        """
        with self._lock:
            n = self._size
            if n < 2:
                return None
            order, ts = self._ordered_indices_and_ts_unlocked()
            t_newest = float(ts[-1])
            if (t_newest - float(ts[0])) < 0.7 * float(window_s):
                return None
            t_target = t_newest - float(window_s)
            idx_old = int(np.searchsorted(ts, t_target, side="left"))
            idx_old = max(0, min(idx_old, n - 2))
            p_old = self._pos[order[idx_old]]
            p_new = self._pos[order[-1]]
            return float(np.max(np.abs(p_new - p_old)))

    def interpolate_batch(self, query_times: Sequence[float]) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]]:
        """Interpolate (pos, quat_wxyz) at each timestamp in query_times."""
        qt = np.asarray(query_times, dtype=np.float64)
        k = int(qt.shape[0])
        with self._lock:
            if self._size == 0:
                return None
            order, ts = self._ordered_indices_and_ts_unlocked()
            newest_valid = self._valid[order[-1]].copy()
            pos_out = np.empty((k, self.num_bodies, 3), dtype=np.float32)
            quat_out = np.empty((k, self.num_bodies, 4), dtype=np.float32)
            n = len(ts)
            ts_list = ts.tolist()

            for i, t in enumerate(qt):
                if n == 1 or t <= ts[0]:
                    idx0 = order[0]
                    pos_out[i] = self._pos[idx0]
                    quat_out[i] = self._quat[idx0]
                elif t >= ts[-1]:
                    idx1 = order[-1]
                    pos_out[i] = self._pos[idx1]
                    quat_out[i] = self._quat[idx1]
                else:
                    hi = bisect.bisect_right(ts_list, float(t))
                    lo = hi - 1
                    i0, i1 = order[lo], order[hi]
                    denom = max(float(ts[hi] - ts[lo]), 1e-9)
                    u = float(np.clip((t - ts[lo]) / denom, 0.0, 1.0))
                    pos_out[i] = (1.0 - u) * self._pos[i0] + u * self._pos[i1]
                    quat_out[i] = batch_slerp_wxyz(self._quat[i0], self._quat[i1], u)

            return pos_out, quat_out, newest_valid

    def query_causal_future(
        self,
        future_idx: Sequence[int],
        policy_dt: float,
        now_mono: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        """Exact ScaleBridge causal lookahead query returning (pos, quat, time_offsets_sec, valid_mask, age_s)."""
        now = time.monotonic() if now_mono is None else float(now_mono)
        fidx = [int(x) for x in future_idx]
        max_offset = fidx[-1]
        with self._lock:
            if self._size == 0:
                return None
            newest_idx = (self._head - 1) % self.max_frames
            latest_t = float(self._ts[newest_idx])
            age_s = max(0.0, now - latest_t)

        # Anchor window to min(now, latest_t) so slight network jitter doesn't stall the last frame
        anchor_t = min(now, latest_t)
        query_times = np.array(
            [anchor_t - (max_offset - off) * policy_dt for off in fidx],
            dtype=np.float64,
        )
        # Dynamic last-frame clamp matching ScaleBridge motion_tracking_xsens.py L74-78
        # Also safe for duplicate/short-horizon profiles like [0,1,1,2,3,4] or [0,0,1,1,2,3].
        if len(fidx) >= 2:
            last_q = min(float(query_times[-1]), latest_t)
            last_off = int(np.floor((last_q - query_times[0]) / policy_dt + 1e-6))
            min_last_off = min(fidx[-2] + 1, max_offset)
            last_off = int(np.clip(last_off, min_last_off, max_offset))
            query_times[-1] = query_times[0] + last_off * policy_dt
            eff_offsets = fidx[:-1] + [last_off]
        else:
            eff_offsets = list(fidx)

        res = self.interpolate_batch(query_times)
        if res is None:
            return None
        pos_k, quat_k, valid_mask = res
        time_offsets_sec = (np.asarray(eff_offsets, dtype=np.float32) * float(policy_dt))[:, None]
        return pos_k, quat_k, time_offsets_sec, valid_mask, age_s

    def query_zero_lag_future(
        self,
        future_idx: Sequence[int],
        policy_dt: float,
        *,
        now_mono: Optional[float] = None,
        pelvis_vel_window_s: float = 0.10,
        limb_vel_window_s: float = 0.06,
        pelvis_extrap_max_s: float = 0.10,
        limb_extrap_max_s: float = 0.05,
        limb_extrap_damping: float = 0.45,
        pelvis_vel_deadzone_mps: float = 0.05,
        lateral_vel_deadzone_mps: float = 0.10,
        lateral_vel_damping: float = 0.15,
        limb_vel_deadzone_mps: float = 0.06,
        pelvis_vel_max_mps: float = 1.00,
        limb_vel_max_mps: float = 1.40,
        yaw_extrap_max_s: float = 0.08,
        yaw_rate_deadzone_rps: float = 0.12,
        yaw_rate_max_rps: float = 1.20,
        yaw_extrap_damping: float = 0.45,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        """Zero-artificial-delay lookahead query: anchors slot 0 at exact `latest_t` (0 ms lag).

        Decomposes pelvis XY velocity in the operator's heading frame so clean forward drive
        is preserved while noisy lateral stepping sway is strongly damped (`lateral_vel_damping`),
        and applies phase-aligned damped yaw extrapolation to `quat_k` so translation and heading
        never desynchronize during turns.
        """
        now = time.monotonic() if now_mono is None else float(now_mono)
        fidx = [int(x) for x in future_idx]
        with self._lock:
            if self._size == 0:
                return None
            newest_idx = (self._head - 1) % self.max_frames
            oldest_idx = (self._head - self._size) % self.max_frames
            latest_t = float(self._ts[newest_idx])
            oldest_t = float(self._ts[oldest_idx])
            age_s = max(0.0, now - latest_t)

        t_pel_prev = max(oldest_t, latest_t - float(pelvis_vel_window_s))
        t_limb_prev = max(oldest_t, latest_t - float(limb_vel_window_s))
        res = self.interpolate_batch([t_pel_prev, t_limb_prev, latest_t])
        if res is None:
            return None
        p_hist, q_hist, valid_mask = res
        p_pel_prev, p_limb_prev, p_now = p_hist[0], p_hist[1], p_hist[2]
        q_pel_prev, q_now = q_hist[0], q_hist[2]

        # Current pelvis heading yaw for forward/lateral velocity decomposition
        qw, qx, qy, qz = float(q_now[0, 0]), float(q_now[0, 1]), float(q_now[0, 2]), float(q_now[0, 3])
        yaw_now = float(np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)))
        pw, px, py, pz = float(q_pel_prev[0, 0]), float(q_pel_prev[0, 1]), float(q_pel_prev[0, 2]), float(q_pel_prev[0, 3])
        yaw_prev = float(np.arctan2(2.0 * (pw * pz + px * py), 1.0 - 2.0 * (py * py + pz * pz)))

        # Pelvis horizontal XY velocity (heading-aligned: preserve forward drive, damp noisy lateral sway)
        dt_pel = latest_t - t_pel_prev
        yaw_rate = 0.0
        if dt_pel >= 0.025:
            v_raw = (p_now[0, :2] - p_pel_prev[0, :2]) / float(dt_pel)
            cy, sy = float(np.cos(yaw_now)), float(np.sin(yaw_now))
            v_fwd = cy * float(v_raw[0]) + sy * float(v_raw[1])
            v_lat = -sy * float(v_raw[0]) + cy * float(v_raw[1])
            if abs(v_fwd) < pelvis_vel_deadzone_mps:
                v_fwd = 0.0
            if abs(v_lat) < lateral_vel_deadzone_mps:
                v_lat = 0.0
            else:
                v_lat *= float(lateral_vel_damping)
            v_xy = np.array([cy * v_fwd - sy * v_lat, sy * v_fwd + cy * v_lat], dtype=np.float32)
            spd = float(np.linalg.norm(v_xy))
            if spd > pelvis_vel_max_mps:
                v_xy = (v_xy * (pelvis_vel_max_mps / spd)).astype(np.float32)

            dyaw = ((yaw_now - yaw_prev + np.pi) % (2.0 * np.pi)) - np.pi
            yr = float(dyaw) / float(dt_pel)
            if abs(yr) >= yaw_rate_deadzone_rps:
                yaw_rate = float(np.clip(yr, -yaw_rate_max_rps, yaw_rate_max_rps)) * float(yaw_extrap_damping)
        else:
            v_xy = np.zeros(2, dtype=np.float32)

        # Pelvis-relative limb velocity (damped & capped to eliminate overshoot/noise amplification)
        dt_limb = latest_t - t_limb_prev
        if dt_limb >= 0.020:
            rel_now = p_now - p_now[0:1]
            rel_prev = p_limb_prev - p_limb_prev[0:1]
            v_rel = (rel_now - rel_prev) / float(dt_limb)
            v_rel[0] = 0.0
            rel_spd = np.linalg.norm(v_rel, axis=-1, keepdims=True)
            v_rel = np.where(rel_spd < limb_vel_deadzone_mps, 0.0, v_rel)
            scale = np.minimum(1.0, limb_vel_max_mps / np.maximum(rel_spd, 1e-6))
            v_rel = (v_rel * scale).astype(np.float32)
        else:
            v_rel = np.zeros_like(p_now, dtype=np.float32)

        k_len = len(fidx)
        pos_k = np.repeat(p_now[None, :, :], k_len, axis=0).astype(np.float32)
        quat_k = np.repeat(q_now[None, :, :], k_len, axis=0).astype(np.float32)
        offs = np.asarray(fidx, dtype=np.float32) * float(policy_dt)
        for i, off_s in enumerate(offs):
            if off_s > 0.0:
                dt_p = min(float(off_s), float(pelvis_extrap_max_s))
                pos_k[i, :, :2] += v_xy[None, :] * dt_p
                dt_l = min(float(off_s), float(limb_extrap_max_s)) * float(limb_extrap_damping)
                if dt_l > 0.0:
                    pos_k[i] += v_rel * dt_l
                if abs(yaw_rate) > 1e-4:
                    ang = yaw_rate * min(float(off_s), float(yaw_extrap_max_s))
                    ca, sa = float(np.cos(0.5 * ang)), float(np.sin(0.5 * ang))
                    # Left-multiply all 14 body quats by pure world-Z yaw delta [ca, 0, 0, sa]
                    w0, x0, y0, z0 = quat_k[i, :, 0], quat_k[i, :, 1], quat_k[i, :, 2], quat_k[i, :, 3]
                    quat_k[i] = np.stack(
                        (
                            ca * w0 - sa * z0,
                            ca * x0 - sa * y0,
                            ca * y0 + sa * x0,
                            ca * z0 + sa * w0,
                        ),
                        axis=-1,
                    ).astype(np.float32)

        time_offsets_sec = offs[:, None].astype(np.float32)
        return pos_k, quat_k, time_offsets_sec, valid_mask, age_s
