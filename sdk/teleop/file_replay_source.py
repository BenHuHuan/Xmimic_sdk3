"""Offline `.npz` motion clip replay TeleopSource for Sim2Sim and fault-injection testing.

Feeds a recorded Tiangong 3 14-body trajectory (`body_pos_w`, `body_quat_wxyz`, `fps`)
through the exact same asynchronous `PoseRingBuffer` + causal SLERP pipeline as live
XRoboToolkit PICO streaming. Supports deterministic fault injection (`drop_ankles_window_s`,
`disconnect_after_s`) to verify L1/L2/L3 safety degradation without physical VR hardware.
"""

from __future__ import annotations

import threading
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

from .pose_ring_buffer import PoseRingBuffer
from .protocol import (
    IDX_ANKLE_L,
    IDX_ANKLE_R,
    IDX_PELVIS,
    IDX_WRIST_L,
    IDX_WRIST_R,
    ReferencePoseFrame,
    TeleopHealth,
    TeleopSource,
)


class FileReplayTeleopSource(TeleopSource):
    """Real-time or step-driven `.npz` motion replay source for Sim2Sim verification."""

    def __init__(
        self,
        motion_npz: Path | str,
        *,
        loop: bool = True,
        stream_timeout_s: float = 0.30,
        drop_ankles_window_s: Optional[Tuple[float, float]] = None,
        disconnect_after_s: Optional[float] = None,
        manual_step: bool = False,
    ):
        self.motion_npz = Path(motion_npz)
        data = np.load(self.motion_npz)
        self.body_pos_w = np.asarray(data["body_pos_w"], dtype=np.float32)  # (T, 14, 3)
        q_key = "body_quat_wxyz" if "body_quat_wxyz" in data else "body_quat_w"
        self.body_quat_wxyz = np.asarray(data[q_key], dtype=np.float32)  # (T, 14, 4)
        self.fps = float(data["fps"]) if "fps" in data else 50.0
        assert self.body_pos_w.ndim == 3 and self.body_pos_w.shape[1:] == (14, 3)
        assert self.body_quat_wxyz.shape == (self.body_pos_w.shape[0], 14, 4)

        self.loop = bool(loop)
        self.stream_timeout_s = float(stream_timeout_s)
        self.drop_ankles_window_s = drop_ankles_window_s
        self.disconnect_after_s = disconnect_after_s
        self.manual_step = bool(manual_step)

        self.buffer = PoseRingBuffer(max_frames=2000, num_bodies=14)
        self._running = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._frame_idx = 0
        self._t0 = 0.0
        self._last_valid = np.ones(14, dtype=bool)
        self._lock = threading.Lock()

    def push_next_frame(self, t_mono: Optional[float] = None) -> bool:
        """Push one frame into the ring buffer (returns False if disconnected/finished)."""
        now = time.monotonic() if t_mono is None else float(t_mono)
        if self._t0 == 0.0:
            self._t0 = now
        elapsed = now - self._t0
        if self.disconnect_after_s is not None and elapsed >= self.disconnect_after_s:
            return False

        n_frames = self.body_pos_w.shape[0]
        if self._frame_idx >= n_frames:
            if not self.loop:
                return False
            self._frame_idx = 0

        valid = np.ones(14, dtype=bool)
        if self.drop_ankles_window_s is not None:
            t_s, t_e = self.drop_ankles_window_s
            if t_s <= elapsed <= t_e:
                valid[IDX_ANKLE_L] = False
                valid[IDX_ANKLE_R] = False

        idx = self._frame_idx
        self._frame_idx += 1
        with self._lock:
            self._last_valid = valid
        self.buffer.append(
            now,
            self.body_pos_w[idx],
            self.body_quat_wxyz[idx],
            valid,
            source_name=f"file:{self.motion_npz.name}",
        )
        return True

    def start(self) -> None:
        if self.manual_step or self._running.is_set():
            return
        self._t0 = time.monotonic()
        self._running.set()
        self._thread = threading.Thread(
            target=self._run_loop, name="scalebfm-file-replay", daemon=True
        )
        self._thread.start()

    def _run_loop(self) -> None:
        dt = 1.0 / max(self.fps, 1.0)
        next_t = time.monotonic()
        while self._running.is_set():
            now = time.monotonic()
            if not self.push_next_frame(t_mono=now):
                time.sleep(dt)
                continue
            next_t += dt
            sleep_s = next_t - time.monotonic()
            if sleep_s > 0.0:
                time.sleep(sleep_s)

    def stop(self) -> None:
        self._running.clear()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        self._thread = None

    def latest_frame(self) -> Optional[ReferencePoseFrame]:
        return self.buffer.latest()

    def query_causal_future(
        self,
        future_idx: Sequence[int],
        policy_dt: float,
        now_mono: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        return self.buffer.query_causal_future(future_idx, policy_dt, now_mono=now_mono)

    def health(self, now_mono: Optional[float] = None) -> TeleopHealth:
        now = time.monotonic() if now_mono is None else float(now_mono)
        size, age, span, total = self.buffer.stats(now_mono=now)
        with self._lock:
            v = self._last_valid.copy()
        connected = size > 0 and age <= self.stream_timeout_s
        return TeleopHealth(
            connected=connected,
            frame_age_s=age,
            buffer_span_s=span,
            pelvis_valid=bool(connected and v[IDX_PELVIS]),
            hands_valid=bool(connected and v[IDX_WRIST_L] and v[IDX_WRIST_R]),
            ankles_valid=bool(connected and v[IDX_ANKLE_L] and v[IDX_ANKLE_R]),
            total_frames=total,
            dropped_frames=0,
            retarget_ms=0.0,
            source_name=f"file:{self.motion_npz.name}",
        )
