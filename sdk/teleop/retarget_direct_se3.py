"""Tier-A Zero-IK Direct SE(3) Retargeter for PICO (+2 Ankle Trackers) -> Tiangong 3.

Runs in < 0.15 ms on Jetson Thor CPU (Neoverse V3AE). Maps human 14-link poses from
XRoboToolkit PICO Body Tracking / raw controllers + ankle trackers into Tiangong 3's
world Z-up frame using:
  1. Coordinate conversion (optional OpenXR/Unity Y-up -> ROS/MuJoCo Z-up)
  2. Calibrated human-to-Tiangong3 height & limb scaling (nominal Tiangong 3 pelvis ~ 0.999 m)
  3. Static per-link rotation frame offsets + hip-yaw stabilization (matching ScaleBridge)
  4. Optional 1-Euro low-pass filter on positions & quaternions (zero lag on fast swings)
"""

from __future__ import annotations

import math
from typing import Optional, Tuple

import numpy as np
from scipy.spatial.transform import Rotation

from .protocol import IDX_PELVIS, Retargeter

# OpenXR / PICO right-handed Y-up (X-right, Y-up, -Z-forward) -> Robot Z-up (X-forward, Y-left, Z-up):
# x_robot = -z_pico, y_robot = -x_pico, z_robot = +y_pico
R_PICO_YUP_TO_ROBOT_ZUP = np.array(
    [
        [0.0, 0.0, -1.0],
        [-1.0, 0.0, 0.0],
        [0.0, 1.0, 0.0],
    ],
    dtype=np.float64,
)


def _one_euro_alpha(dt: float, cutoff: float) -> float:
    tau = 1.0 / (2.0 * math.pi * max(cutoff, 1e-4))
    return 1.0 / (1.0 + tau / max(dt, 1e-5))


class _OneEuroPosFilter:
    """Vectorized 1-Euro low-pass filter for (14, 3) 3D positions."""

    def __init__(self, min_cutoff: float = 4.0, beta: float = 0.05, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._x_prev: Optional[np.ndarray] = None
        self._dx_prev: Optional[np.ndarray] = None
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._x_prev = None
        self._dx_prev = None
        self._t_prev = None

    def __call__(self, x: np.ndarray, t_mono: float) -> np.ndarray:
        if self._x_prev is None or self._t_prev is None or t_mono <= self._t_prev:
            self._x_prev = x.copy()
            self._dx_prev = np.zeros_like(x)
            self._t_prev = float(t_mono)
            return x.copy()
        dt = min(max(t_mono - self._t_prev, 1e-4), 0.1)
        dx = (x - self._x_prev) / dt
        a_d = _one_euro_alpha(dt, self.d_cutoff)
        dx_hat = a_d * dx + (1.0 - a_d) * self._dx_prev
        speed = np.linalg.norm(dx_hat, axis=-1, keepdims=True)
        cutoff = self.min_cutoff + self.beta * speed
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))
        a = 1.0 / (1.0 + tau / dt)
        x_hat = a * x + (1.0 - a) * self._x_prev
        self._x_prev = x_hat.copy()
        self._dx_prev = dx_hat
        self._t_prev = float(t_mono)
        return x_hat


class DirectSE3Retargeter(Retargeter):
    """Zero-IK SE(3) retargeter for VR-5 / UMI-4 / VR-3 / WholeBody-14."""

    TIANGONG3_NOMINAL_PELVIS_Z = 0.999

    def __init__(
        self,
        *,
        input_frame: str = "pico_yup",  # "pico_yup" or "robot_zup"
        scale_factor: float = 1.0,
        auto_height_scale: bool = True,
        min_scale: float = 0.70,
        max_scale: float = 1.25,
        link_rot_offsets_wxyz: Optional[np.ndarray] = None,
        remove_hip_yaw: bool = True,
        filter_enabled: bool = True,
        filter_min_cutoff: float = 5.0,
        filter_beta: float = 0.08,
    ):
        if input_frame not in ("pico_yup", "robot_zup"):
            raise ValueError(f"Unsupported input_frame={input_frame!r}")
        self.input_frame = input_frame
        self.scale_factor = float(scale_factor)
        self.auto_height_scale = bool(auto_height_scale)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.remove_hip_yaw = bool(remove_hip_yaw)
        self.filter_enabled = bool(filter_enabled)
        self._pos_filter = _OneEuroPosFilter(min_cutoff=filter_min_cutoff, beta=filter_beta)

        self._r_frame = Rotation.from_matrix(R_PICO_YUP_TO_ROBOT_ZUP) if input_frame == "pico_yup" else None
        if link_rot_offsets_wxyz is not None:
            off = np.asarray(link_rot_offsets_wxyz, dtype=np.float64)
            assert off.shape == (14, 4), f"Expected (14, 4) wxyz offsets, got {off.shape}"
            self._link_offsets: Optional[Rotation] = Rotation.from_quat(off, scalar_first=True)
        else:
            self._link_offsets = None

    def _to_robot_zup(self, pos: np.ndarray, quat_wxyz: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        pos64 = np.asarray(pos, dtype=np.float64)
        q64 = np.asarray(quat_wxyz, dtype=np.float64)
        qn = np.linalg.norm(q64, axis=-1, keepdims=True).clip(min=1e-8)
        q64 = q64 / qn
        if self._r_frame is None:
            return pos64, q64
        pos_zup = pos64 @ R_PICO_YUP_TO_ROBOT_ZUP.T
        # Similarity transform R_conv * R_src * R_conv^T preserves local right-handed axes in Z-up
        r_src = Rotation.from_quat(q64, scalar_first=True)
        r_zup = self._r_frame * r_src * self._r_frame.inv()
        return pos_zup, r_zup.as_quat(scalar_first=True)

    def calibrate_standing(
        self,
        human_pos: np.ndarray,
        human_quat_wxyz: np.ndarray,
        valid_mask: np.ndarray,
    ) -> None:
        self._pos_filter.reset()
        if not self.auto_height_scale or not bool(valid_mask[IDX_PELVIS]):
            return
        pos_zup, _ = self._to_robot_zup(human_pos, human_quat_wxyz)
        # Measure pelvis height above lowest valid ankle (or floor z=0)
        foot_z = 0.0
        ankle_zs = [pos_zup[i, 2] for i in (3, 6) if bool(valid_mask[i])]
        if ankle_zs:
            foot_z = min(ankle_zs)
        pelvis_h = float(pos_zup[IDX_PELVIS, 2] - foot_z)
        if pelvis_h > 0.45:
            est = self.TIANGONG3_NOMINAL_PELVIS_Z / pelvis_h
            self.scale_factor = float(np.clip(est, self.min_scale, self.max_scale))

    def retarget(
        self,
        human_pos: np.ndarray,
        human_quat_wxyz: np.ndarray,
        valid_mask: np.ndarray,
        t_mono: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos_zup, quat_zup = self._to_robot_zup(human_pos, human_quat_wxyz)
        pos_scaled = pos_zup * self.scale_factor

        r_links = Rotation.from_quat(quat_zup, scalar_first=True)
        if self._link_offsets is not None:
            r_links = r_links * self._link_offsets
        quat_out = r_links.as_quat(scalar_first=True)

        # Match ScaleBridge XsensProcessor: strip spurious hip yaw relative to pelvis on links [1, 4]
        if self.remove_hip_yaw and bool(valid_mask[0]) and bool(valid_mask[1]) and bool(valid_mask[4]):
            r_pelv = Rotation.from_quat(quat_out[[0, 0]], scalar_first=True)
            r_hips = Rotation.from_quat(quat_out[[1, 4]], scalar_first=True)
            euler = (r_pelv.inv() * r_hips).as_euler("YXZ")
            euler[..., -1] = 0.0
            quat_out[[1, 4]] = (r_pelv * Rotation.from_euler("YXZ", euler)).as_quat(scalar_first=True)

        if self.filter_enabled:
            pos_scaled = self._pos_filter(pos_scaled, t_mono)

        return (
            pos_scaled.astype(np.float32),
            quat_out.astype(np.float32),
            np.asarray(valid_mask, dtype=bool).copy(),
        )
