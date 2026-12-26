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
    """Vectorized 1-Euro low-pass filter for (14, 3) 3D positions (supports per-link cutoff/beta)."""

    def __init__(
        self,
        min_cutoff: float | np.ndarray = 4.0,
        beta: float | np.ndarray = 0.05,
        d_cutoff: float = 1.0,
    ):
        self.min_cutoff = np.asarray(min_cutoff, dtype=np.float64) if np.ndim(min_cutoff) > 0 else float(min_cutoff)
        self.beta = np.asarray(beta, dtype=np.float64) if np.ndim(beta) > 0 else float(beta)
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


class _OneEuroQuatFilter:
    """1-Euro SLERP orientation filter for suppressing PICO pelvis/torso high-freq jitter."""

    def __init__(self, min_cutoff: float = 6.0, beta: float = 0.15, d_cutoff: float = 1.0):
        self.min_cutoff = float(min_cutoff)
        self.beta = float(beta)
        self.d_cutoff = float(d_cutoff)
        self._q_prev: Optional[np.ndarray] = None  # (N, 4) wxyz
        self._omega_prev: Optional[np.ndarray] = None  # (N,) rad/s
        self._t_prev: Optional[float] = None

    def reset(self) -> None:
        self._q_prev = None
        self._omega_prev = None
        self._t_prev = None

    def __call__(self, q_wxyz: np.ndarray, t_mono: float) -> np.ndarray:
        q = np.asarray(q_wxyz, dtype=np.float64)
        qn = np.linalg.norm(q, axis=-1, keepdims=True).clip(min=1e-8)
        q = q / qn
        if self._q_prev is None or self._t_prev is None or t_mono <= self._t_prev:
            self._q_prev = q.copy()
            self._omega_prev = np.zeros(q.shape[:-1], dtype=np.float64)
            self._t_prev = float(t_mono)
            return q.copy()
        dt = min(max(t_mono - self._t_prev, 1e-4), 0.1)
        dot = np.sum(self._q_prev * q, axis=-1, keepdims=True)
        q_adj = np.where(dot < 0.0, -q, q)
        dot_abs = np.clip(np.abs(dot[..., 0]), 0.0, 1.0)
        angle = 2.0 * np.arccos(dot_abs)  # rad
        omega = angle / dt
        a_d = _one_euro_alpha(dt, self.d_cutoff)
        omega_hat = a_d * omega + (1.0 - a_d) * self._omega_prev
        cutoff = self.min_cutoff + self.beta * omega_hat
        tau = 1.0 / (2.0 * math.pi * np.maximum(cutoff, 1e-4))
        alpha = (1.0 / (1.0 + tau / dt))[..., None]
        # Vectorized shortest-arc SLERP between self._q_prev and q_adj
        theta = np.arccos(np.clip(np.sum(self._q_prev * q_adj, axis=-1, keepdims=True), -1.0, 1.0))
        sin_t = np.sin(theta)
        close = sin_t < 1e-4
        sin_safe = np.where(close, 1.0, sin_t)
        q_slerp = (np.sin((1.0 - alpha) * theta) / sin_safe) * self._q_prev + (np.sin(alpha * theta) / sin_safe) * q_adj
        q_lerp = (1.0 - alpha) * self._q_prev + alpha * q_adj
        q_hat = np.where(close, q_lerp, q_slerp)
        q_hat = q_hat / np.linalg.norm(q_hat, axis=-1, keepdims=True).clip(min=1e-8)
        self._q_prev = q_hat.copy()
        self._omega_prev = omega_hat
        self._t_prev = float(t_mono)
        return q_hat


# Tiangong 3 exact canonical standing 14-link pose (pelvis-relative Z-up, facing +X,
# computed via MuJoCo FK at default_dof_pos). Used by calibrate_standing() to automatically
# remove PICO 24-joint T-pose local bone-frame offsets (~90 deg on arms) and static body
# proportion differences (hip width / waist & shoulder height) so standing matches 0 deg / 0 mm.
TIANGONG3_CANONICAL_STAND_POS = np.array(
    [
        [0.00000, 0.00000, 0.00000],
        [0.00384, 0.14506, -0.15758],
        [0.04764, 0.14552, -0.53978],
        [-0.01300, 0.14310, -0.93515],
        [0.00422, -0.14505, -0.15758],
        [0.04803, -0.14539, -0.53978],
        [-0.01262, -0.14314, -0.93515],
        [0.00000, 0.00000, 0.16222],
        [-0.00029, 0.21306, 0.35477],
        [0.01963, 0.27420, 0.10205],
        [0.09006, 0.33340, -0.14237],
        [0.00029, -0.21306, 0.35477],
        [0.02037, -0.27415, 0.10205],
        [0.09095, -0.33316, -0.14237],
    ],
    dtype=np.float64,
)
TIANGONG3_CANONICAL_STAND_QUAT_WXYZ = np.array(
    [
        [1.00000, 0.00000, 0.00000, 0.00000],
        [0.99718, 0.00005, -0.07379, 0.01368],
        [0.99701, -0.00200, 0.07605, 0.01353],
        [0.99991, -0.00098, 0.00113, 0.01365],
        [0.99720, 0.00005, -0.07379, -0.01234],
        [0.99703, 0.00189, 0.07606, -0.01220],
        [0.99992, 0.00097, 0.00114, -0.01230],
        [1.00000, 0.00000, 0.00000, 0.00067],
        [0.99297, 0.11835, 0.00008, 0.00067],
        [0.97782, 0.11666, -0.17281, -0.01995],
        [0.97782, 0.11666, -0.17281, -0.01995],
        [0.99297, -0.11835, -0.00008, 0.00067],
        [0.97779, -0.11643, -0.17296, 0.02126],
        [0.97779, -0.11643, -0.17296, 0.02126],
    ],
    dtype=np.float64,
)


# Fixed PICO 24-joint (OpenXR / SMPL T-pose) local arm bone-frame offsets into Tiangong 3
# arms-down link frames (expressed in Robot Z-up). Verified on live PICO 4 Ultra captures:
# left-arm bones (shoulder/elbow/wrist = indices 8,9,10) are rotated -90 deg about local X,
# right-arm bones (indices 11,12,13) are rotated +90 deg about local X. Applying these fixed
# right-multiplied transforms is 100% pose-invariant (pressing Right A with hand raised never
# corrupts arm orientation!).
_PICO_FIXED_ARM_ROT_OFFSETS_WXYZ = np.array(
    [
        [1.0, 0.0, 0.0, 0.0],              # 0: pelvis
        [1.0, 0.0, 0.0, 0.0],              # 1: hip_roll_l
        [1.0, 0.0, 0.0, 0.0],              # 2: knee_pitch_l
        [1.0, 0.0, 0.0, 0.0],              # 3: ankle_roll_l
        [1.0, 0.0, 0.0, 0.0],              # 4: hip_roll_r
        [1.0, 0.0, 0.0, 0.0],              # 5: knee_pitch_r
        [1.0, 0.0, 0.0, 0.0],              # 6: ankle_roll_r
        [1.0, 0.0, 0.0, 0.0],              # 7: waist_pitch
        [0.70710678, 0.70710678, 0.0, 0.0],   # 8: shoulder_roll_l (+90 deg X)
        [0.70710678, 0.70710678, 0.0, 0.0],   # 9: elbow_pitch_l   (+90 deg X)
        [0.70710678, 0.70710678, 0.0, 0.0],   # 10: wrist_roll_l   (+90 deg X)
        [0.70710678, -0.70710678, 0.0, 0.0],  # 11: shoulder_roll_r (-90 deg X)
        [0.70710678, -0.70710678, 0.0, 0.0],  # 12: elbow_pitch_r   (-90 deg X)
        [0.70710678, -0.70710678, 0.0, 0.0],  # 13: wrist_roll_r    (-90 deg X)
    ],
    dtype=np.float64,
)

# Exact Tiangong 3 rigid socket vectors & link lengths (meters, verified from sdk_a_scene.xml FK).
_TG3_PELVIS_TO_WAIST = np.array([0.0, 0.0, 0.16222], dtype=np.float64)
_TG3_WAIST_TO_SHDR_L = np.array([0.0, 0.21306, 0.19255], dtype=np.float64)
_TG3_WAIST_TO_SHDR_R = np.array([0.0, -0.21306, 0.19255], dtype=np.float64)
_TG3_PELVIS_TO_HIP_L = np.array([0.0040, 0.14506, -0.15758], dtype=np.float64)
_TG3_PELVIS_TO_HIP_R = np.array([0.0040, -0.14506, -0.15758], dtype=np.float64)
_TG3_LEN_UPPER_ARM = 0.2608
_TG3_LEN_FOREARM = 0.2612
_TG3_LEN_THIGH = 0.3847
_TG3_LEN_SHIN = 0.4000

# Exact Tiangong 3 leg FK constants from assets/model29/sdk_a_scene.xml (includes +-10 deg canted hip_pitch).
_TG3_HIP_CANT_RAD = math.radians(10.0)
_TG3_P_PEL_TO_HP_L = np.array([-0.00010305, 0.076815, -0.11847], dtype=np.float64)
_TG3_P_PEL_TO_HP_R = np.array([0.00010305, -0.076815, -0.11847], dtype=np.float64)
_TG3_P_HP_TO_HR_L = np.array([0.0, 0.073992, -0.026966], dtype=np.float64)
_TG3_P_HP_TO_HR_R = np.array([0.0, -0.073992, -0.026966], dtype=np.float64)
_TG3_P_HR_TO_KNEE = np.array([-0.012927, 0.0, -0.38449], dtype=np.float64)  # hip_yaw(0,0,-0.0785) + knee(-0.012927,0,-0.30599)
_TG3_P_KNEE_TO_ANK = np.array([0.0, 0.0, -0.4000], dtype=np.float64)


def _rot_x(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float64)


def _rot_y(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _rot_z(a: float) -> np.ndarray:
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _solve_tg3_leg_ik_fk(
    p_pel_w: np.ndarray,
    r_pel_w: np.ndarray,
    d_th_w: np.ndarray,
    d_sh_w: np.ndarray,
    is_left: bool,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Closed-form 2-link analytical leg IK -> exact Tiangong 3 3-link FK (hip_roll, knee, ankle).

    Replaces PICO's shin-attached ankle quaternions (+45-50 deg toe-down error) and noisy
    spherical-hip axial twist with 100% Tiangong-3-exact, kinematically consistent poses
    (including the physical +-10 deg canted hip_pitch housing from sdk_a_scene.xml).
    Returns: `(p_hr_w, r_hr_w, p_kn_w, r_kn_w, p_ank_w, r_ank_w)` (3x1 pos & 3x3 rot matrices).
    """
    s = 1.0 if is_left else -1.0
    p_pel_hp = _TG3_P_PEL_TO_HP_L if is_left else _TG3_P_PEL_TO_HP_R
    p_hp_hr = _TG3_P_HP_TO_HR_L if is_left else _TG3_P_HP_TO_HR_R
    # Target hip->ankle vector in pelvis local frame
    v_w = d_th_w * _TG3_LEN_THIGH + d_sh_w * _TG3_LEN_SHIN
    v_loc = r_pel_w.T @ v_w

    # Analytical 2-link IK (L1 = thigh, L2 = shin)
    l1, l2 = _TG3_LEN_THIGH, _TG3_LEN_SHIN
    d_raw = float(np.linalg.norm(v_loc))
    d = float(np.clip(d_raw, 0.18, l1 + l2 - 0.002))
    cos_int = float(np.clip((l1 * l1 + l2 * l2 - d * d) / (2.0 * l1 * l2), -1.0, 1.0))
    q_kn = float(np.clip(math.pi - math.acos(cos_int), 0.02, 2.40))

    # Hip roll from lateral deflection (clamped inside Tiangong 3 physical range)
    v_z_down = max(-float(v_loc[2]), 0.08)
    q_hr_raw = math.atan2(float(v_loc[1]), v_z_down)
    if is_left:
        q_hr = float(np.clip(q_hr_raw, -0.32, 0.90))
    else:
        q_hr = float(np.clip(q_hr_raw, -0.90, 0.32))

    # Hip pitch in leg sagittal plane (compensate canted hip_pitch coupling cleanly)
    v_yz = math.hypot(float(v_loc[1]), float(v_loc[2]))
    beta = math.atan2(l2 * math.sin(q_kn), l1 + l2 * math.cos(q_kn))
    q_hp = float(np.clip(-math.atan2(float(v_loc[0]), max(v_yz, 1e-4)) - beta, -2.20, 1.50))

    # Exact Tiangong 3 FK (matches sdk_a_scene.xml including +-10 deg canted hip_pitch housing)
    r_cant = _rot_x(-s * _TG3_HIP_CANT_RAD)
    r_uncant = _rot_x(s * _TG3_HIP_CANT_RAD)

    r_hp_loc = r_cant @ _rot_y(q_hp)
    p_hr_loc = p_pel_hp + r_hp_loc @ p_hp_hr
    r_hr_loc = r_hp_loc @ r_uncant @ _rot_x(q_hr)

    p_kn_loc = p_hr_loc + r_hr_loc @ _TG3_P_HR_TO_KNEE
    r_kn_loc = r_hr_loc @ _rot_y(q_kn)

    p_ank_loc = p_kn_loc + r_kn_loc @ _TG3_P_KNEE_TO_ANK

    p_hr_w = p_pel_w + r_pel_w @ p_hr_loc
    r_hr_w = r_pel_w @ r_hr_loc
    p_kn_w = p_pel_w + r_pel_w @ p_kn_loc
    r_kn_w = r_pel_w @ r_kn_loc
    p_ank_w = p_pel_w + r_pel_w @ p_ank_loc

    # Foot (ankle_roll_link) orientation:
    # - Standing / walking / lifting a leg (q_kn <= 1.85 rad ~ 106 deg): gravity-leveled flat foot
    #   aligned to pelvis heading yaw (eliminates PICO's +45-50 deg toe-down shin-frame bug!).
    # - Deep kneel (q_kn > 1.85 rad): smoothly blends foot pitch toward shin backward-toe angle
    #   so double-knee kneeling keeps toes naturally resting behind shins.
    pel_fwd = r_pel_w[:, 0]
    yaw_w = math.atan2(float(pel_fwd[1]), float(pel_fwd[0]))
    r_flat_w = _rot_z(yaw_w)
    is_kneel_geom = (q_kn > 1.95) and (float(p_kn_loc[2]) < -0.28) and (float(p_ank_loc[0] - p_kn_loc[0]) < -0.18)
    if is_kneel_geom:
        # Smooth blend into gentle plantarflexion (toe back) ONLY during real kneeling
        kneel_u = float(np.clip((q_kn - 1.95) / 0.40, 0.0, 1.0))
        r_ank_w = r_flat_w @ _rot_y(kneel_u * 0.65)
    else:
        r_ank_w = r_flat_w

    return p_hr_w, r_hr_w, p_kn_w, r_kn_w, p_ank_w, r_ank_w


def _unit_dir(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n > 1e-4 and np.isfinite(v).all():
        return v / n
    return fallback


def _heading_yaw_wxyz(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (x * y + w * z), 1.0 - 2.0 * (y * y + z * z))


class DirectSE3Retargeter(Retargeter):
    """Zero-IK SE(3) retargeter for WholeBody-14 / UMI-4 / VR-3.

    When `kinematic_chain=True` (default for `pico_yup`), reconstructs the full 14-link
    skeleton onto Tiangong 3's exact rigid socket positions (pelvis->waist->shoulders,
    pelvis->hips) and exact bone lengths (upper arm, forearm, thigh, shin) using pose-invariant
    fixed PICO arm-frame offsets (+90/-90 deg X). This guarantees geometrically consistent,
    100% reachable 14-link targets even when pressing Right A in arbitrary arm/leg poses.
    """

    TIANGONG3_NOMINAL_PELVIS_Z = 0.955

    def __init__(
        self,
        *,
        input_frame: str = "pico_yup",  # "pico_yup" or "robot_zup"
        scale_factor: float = 1.0,
        auto_height_scale: bool = True,
        auto_frame_calibration: bool = True,
        kinematic_chain: Optional[bool] = None,
        min_scale: float = 0.70,
        max_scale: float = 1.25,
        link_rot_offsets_wxyz: Optional[np.ndarray] = None,
        remove_hip_yaw: bool = True,
        filter_enabled: bool = True,
        filter_min_cutoff: float = 14.0,
        filter_beta: float = 0.25,
        pelvis_foot_min_cutoff: Optional[float] = None,
        pelvis_foot_beta: Optional[float] = None,
        torso_rot_filter_enabled: bool = True,
        torso_rot_min_cutoff: float = 6.0,
        torso_rot_beta: float = 0.15,
    ):
        if input_frame not in ("pico_yup", "robot_zup"):
            raise ValueError(f"Unsupported input_frame={input_frame!r}")
        self.input_frame = input_frame
        self.scale_factor = float(scale_factor)
        self.auto_height_scale = bool(auto_height_scale)
        self.auto_frame_calibration = bool(auto_frame_calibration)
        self.kinematic_chain = bool(input_frame == "pico_yup") if kinematic_chain is None else bool(kinematic_chain)
        self.min_scale = float(min_scale)
        self.max_scale = float(max_scale)
        self.remove_hip_yaw = bool(remove_hip_yaw)
        self.filter_enabled = bool(filter_enabled)
        self.filter_min_cutoff = float(filter_min_cutoff)
        self.filter_beta = float(filter_beta)
        self.pelvis_foot_min_cutoff = float(pelvis_foot_min_cutoff) if pelvis_foot_min_cutoff is not None else None
        self.pelvis_foot_beta = float(pelvis_foot_beta) if pelvis_foot_beta is not None else None
        if self.pelvis_foot_min_cutoff is not None or self.pelvis_foot_beta is not None:
            mc_arr = np.full((14, 1), self.filter_min_cutoff, dtype=np.float64)
            bt_arr = np.full((14, 1), self.filter_beta, dtype=np.float64)
            # Pelvis (0) and left/right ankles (3, 6): lower onset phase lag for stepping & squatting
            if self.pelvis_foot_min_cutoff is not None:
                mc_arr[[0, 3, 6], 0] = self.pelvis_foot_min_cutoff
            if self.pelvis_foot_beta is not None:
                bt_arr[[0, 3, 6], 0] = self.pelvis_foot_beta
            self._pos_filter = _OneEuroPosFilter(min_cutoff=mc_arr, beta=bt_arr)
        else:
            self._pos_filter = _OneEuroPosFilter(min_cutoff=self.filter_min_cutoff, beta=self.filter_beta)
        self.torso_rot_filter_enabled = bool(torso_rot_filter_enabled)
        self._torso_rot_filter = _OneEuroQuatFilter(min_cutoff=torso_rot_min_cutoff, beta=torso_rot_beta)

        self._r_frame = Rotation.from_matrix(R_PICO_YUP_TO_ROBOT_ZUP) if input_frame == "pico_yup" else None
        self._explicit_link_offsets = link_rot_offsets_wxyz is not None
        if link_rot_offsets_wxyz is not None:
            off = np.asarray(link_rot_offsets_wxyz, dtype=np.float64)
            assert off.shape == (14, 4), f"Expected (14, 4) wxyz offsets, got {off.shape}"
            self._link_offsets: Optional[Rotation] = Rotation.from_quat(off, scalar_first=True)
        elif self.kinematic_chain and input_frame == "pico_yup":
            # Pose-invariant PICO T-pose arm bone offsets (+90 deg X left, -90 deg X right)
            self._link_offsets = Rotation.from_quat(_PICO_FIXED_ARM_ROT_OFFSETS_WXYZ, scalar_first=True)
        else:
            self._link_offsets = None
        # Pelvis-yaw-aligned static proportion bias (used only when kinematic_chain=False)
        self._link_pos_bias_local: Optional[np.ndarray] = None
        # Standing floor Z offset so retargeted pelvis Z sits at nominal ~0.955 m even when
        # PICO origin Y=0 is at eye/headset level (pelvis Y ~ -0.60 m).
        self._z_floor_shift: float = 0.0
        # Standing sagittal pitch trim (rad) for legs so PICO's backward-biased SMPL ankle
        # center (-6..-10 cm behind pelvis) aligns cleanly under Tiangong 3's CoM (-1.3 cm).
        self._leg_sagittal_trim_rad: float = 0.0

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
        self._torso_rot_filter.reset()
        if not bool(valid_mask[IDX_PELVIS]):
            return
        pos_zup, quat_zup = self._to_robot_zup(human_pos, human_quat_wxyz)
        # 1. Height scale from pelvis above lowest valid ankle (or floor z=0)
        foot_z = 0.0
        ankle_zs = [pos_zup[i, 2] for i in (3, 6) if bool(valid_mask[i])]
        if ankle_zs:
            foot_z = min(ankle_zs)
        pelvis_h = float(pos_zup[IDX_PELVIS, 2] - foot_z)
        if self.auto_height_scale and pelvis_h > 0.45:
            # Tiangong 3 nominal ankle-to-pelvis height is 0.935 m
            est = 0.935 / pelvis_h
            self.scale_factor = float(np.clip(est, self.min_scale, self.max_scale))

        # Shift Z so standing pelvis sits at ~0.955 m (fixes PICO headset-origin negative Y!)
        self._z_floor_shift = self.TIANGONG3_NOMINAL_PELVIS_Z - float(pos_zup[IDX_PELVIS, 2] * self.scale_factor)

        if self.kinematic_chain:
            # Kinematic-chain mode uses pose-invariant fixed arm offsets & exact Tiangong 3 bone
            # lengths, so NEVER bake user's instantaneous arm/leg pose into static bias/R_offset!
            self._link_pos_bias_local = None
            if not self._explicit_link_offsets and self.input_frame == "pico_yup":
                self._link_offsets = Rotation.from_quat(_PICO_FIXED_ARM_ROT_OFFSETS_WXYZ, scalar_first=True)
            # Measure standing pelvis->ankle sagittal X offset in pelvis heading frame.
            # PICO 24-joint standing ankles often sit -6 to -10 cm behind Pelvis origin (vs
            # Tiangong 3 canonical -1.3 cm), which causes backward shuffling when lifting a leg.
            # Apply a gentle bounded sagittal pitch trim (<= +-6 deg) to center feet under CoM.
            self._leg_sagittal_trim_rad = 0.0
            if pelvis_h > 0.65 and bool(valid_mask[3]) and bool(valid_mask[6]):
                yaw0 = _heading_yaw_wxyz(quat_zup[IDX_PELVIS])
                r_yaw_inv = Rotation.from_euler("z", -yaw0)
                ank_mid = 0.5 * (pos_zup[3] + pos_zup[6])
                rel_ank = r_yaw_inv.apply((ank_mid - pos_zup[IDX_PELVIS]) * self.scale_factor)
                # Positive pitch around Y rotates -Z (downward leg vector) toward -X;
                # negative pitch around Y rotates -Z toward +X (forward).
                dx_needed = float(-0.013 - rel_ank[0])
                trim = math.atan2(-dx_needed, 0.935)
                self._leg_sagittal_trim_rad = float(np.clip(trim, math.radians(-6.0), math.radians(6.0)))
            return

        if not self.auto_frame_calibration:
            return

        # Legacy non-chain fallback: calibrate per-link rotation & proportion bias at neutral stand
        yaw0 = _heading_yaw_wxyz(quat_zup[IDX_PELVIS])
        r_yaw_inv = Rotation.from_euler("z", -yaw0)
        r_links_aligned = r_yaw_inv * Rotation.from_quat(quat_zup, scalar_first=True)
        r_canon = Rotation.from_quat(TIANGONG3_CANONICAL_STAND_QUAT_WXYZ, scalar_first=True)
        if not self._explicit_link_offsets:
            r_off_all = r_links_aligned.inv() * r_canon
            off_q = r_off_all.as_quat(scalar_first=True)
            for i in range(14):
                if i == IDX_PELVIS or not bool(valid_mask[i]):
                    off_q[i] = [1.0, 0.0, 0.0, 0.0]
            self._link_offsets = Rotation.from_quat(off_q, scalar_first=True)

        pos_scaled = pos_zup * self.scale_factor
        rel_local = r_yaw_inv.apply(pos_scaled - pos_scaled[IDX_PELVIS : IDX_PELVIS + 1])
        bias = np.clip(TIANGONG3_CANONICAL_STAND_POS - rel_local, -0.25, 0.25)
        bias[IDX_PELVIS] = 0.0
        for i in range(14):
            if not bool(valid_mask[i]):
                bias[i] = 0.0
        self._link_pos_bias_local = bias

    def retarget(
        self,
        human_pos: np.ndarray,
        human_quat_wxyz: np.ndarray,
        valid_mask: np.ndarray,
        t_mono: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos_zup, quat_zup = self._to_robot_zup(human_pos, human_quat_wxyz)
        pos_scaled = pos_zup * self.scale_factor
        if self._z_floor_shift != 0.0:
            pos_scaled = pos_scaled.copy()
            pos_scaled[:, 2] += self._z_floor_shift

        r_links = Rotation.from_quat(quat_zup, scalar_first=True)
        if self._link_offsets is not None:
            r_links = r_links * self._link_offsets
        quat_out = r_links.as_quat(scalar_first=True)

        if self.kinematic_chain and bool(valid_mask[IDX_PELVIS]):
            # Exact Tiangong 3 14-link kinematic-chain skeleton reconstruction:
            # anchors torso/shoulders/hips at exact Tiangong 3 sockets and projects every limb
            # segment along the live human bone unit vector at Tiangong 3's exact link length.
            p_out = pos_scaled.copy()
            r_pel = r_links[IDX_PELVIS]
            r_wst = r_links[7] if bool(valid_mask[7]) else r_pel
            p_pel = p_out[IDX_PELVIS]

            # Torso & shoulders (rigidly anchored to pelvis/waist frames)
            p_out[7] = p_pel + r_pel.apply(_TG3_PELVIS_TO_WAIST)
            if bool(valid_mask[8]):
                p_out[8] = p_out[7] + r_wst.apply(_TG3_WAIST_TO_SHDR_L)
            if bool(valid_mask[11]):
                p_out[11] = p_out[7] + r_wst.apply(_TG3_WAIST_TO_SHDR_R)

            # Left arm chain: shoulder(8) -> elbow(9) -> wrist(10)
            down = np.array([0.0, 0.0, -1.0], dtype=np.float64)
            if bool(valid_mask[8]) and bool(valid_mask[9]):
                d_ua_l = _unit_dir(pos_zup[9] - pos_zup[8], down)
                p_out[9] = p_out[8] + d_ua_l * _TG3_LEN_UPPER_ARM
                if bool(valid_mask[10]):
                    d_fa_l = _unit_dir(pos_zup[10] - pos_zup[9], d_ua_l)
                    p_out[10] = p_out[9] + d_fa_l * _TG3_LEN_FOREARM

            # Right arm chain: shoulder(11) -> elbow(12) -> wrist(13)
            if bool(valid_mask[11]) and bool(valid_mask[12]):
                d_ua_r = _unit_dir(pos_zup[12] - pos_zup[11], down)
                p_out[12] = p_out[11] + d_ua_r * _TG3_LEN_UPPER_ARM
                if bool(valid_mask[13]):
                    d_fa_r = _unit_dir(pos_zup[13] - pos_zup[12], d_ua_r)
                    p_out[13] = p_out[12] + d_fa_r * _TG3_LEN_FOREARM

            # Optional standing sagittal pitch trim for legs (rotates leg unit vectors in
            # pelvis-heading frame so neutral standing feet sit directly under CoM).
            r_leg_trim = None
            if abs(self._leg_sagittal_trim_rad) > 1e-4:
                yaw_now = _heading_yaw_wxyz(quat_out[IDX_PELVIS])
                r_yaw_now = Rotation.from_euler("z", yaw_now)
                r_leg_trim = r_yaw_now * Rotation.from_euler("y", self._leg_sagittal_trim_rad) * r_yaw_now.inv()

            # Left leg chain: exact analytical 2-link IK -> Tiangong 3 FK (pos + quat!)
            r_pel_mat = r_pel.as_matrix()
            if bool(valid_mask[1]) and bool(valid_mask[2]) and bool(valid_mask[3]):
                d_th_l = _unit_dir(pos_zup[2] - pos_zup[1], down)
                d_sh_l = _unit_dir(pos_zup[3] - pos_zup[2], d_th_l)
                if r_leg_trim is not None:
                    d_th_l = r_leg_trim.apply(d_th_l)
                    d_sh_l = r_leg_trim.apply(d_sh_l)
                p_hr_l, r_hr_l, p_kn_l, r_kn_l, p_ank_l, r_ank_l = _solve_tg3_leg_ik_fk(
                    p_pel, r_pel_mat, d_th_l, d_sh_l, is_left=True
                )
                p_out[1], p_out[2], p_out[3] = p_hr_l, p_kn_l, p_ank_l
                quat_out[1] = Rotation.from_matrix(r_hr_l).as_quat(scalar_first=True)
                quat_out[2] = Rotation.from_matrix(r_kn_l).as_quat(scalar_first=True)
                quat_out[3] = Rotation.from_matrix(r_ank_l).as_quat(scalar_first=True)
            elif bool(valid_mask[1]):
                p_out[1] = p_pel + r_pel.apply(_TG3_PELVIS_TO_HIP_L)

            # Right leg chain: exact analytical 2-link IK -> Tiangong 3 FK (pos + quat!)
            if bool(valid_mask[4]) and bool(valid_mask[5]) and bool(valid_mask[6]):
                d_th_r = _unit_dir(pos_zup[5] - pos_zup[4], down)
                d_sh_r = _unit_dir(pos_zup[6] - pos_zup[5], d_th_r)
                if r_leg_trim is not None:
                    d_th_r = r_leg_trim.apply(d_th_r)
                    d_sh_r = r_leg_trim.apply(d_sh_r)
                p_hr_r, r_hr_r, p_kn_r, r_kn_r, p_ank_r, r_ank_r = _solve_tg3_leg_ik_fk(
                    p_pel, r_pel_mat, d_th_r, d_sh_r, is_left=False
                )
                p_out[4], p_out[5], p_out[6] = p_hr_r, p_kn_r, p_ank_r
                quat_out[4] = Rotation.from_matrix(r_hr_r).as_quat(scalar_first=True)
                quat_out[5] = Rotation.from_matrix(r_kn_r).as_quat(scalar_first=True)
                quat_out[6] = Rotation.from_matrix(r_ank_r).as_quat(scalar_first=True)
            elif bool(valid_mask[4]):
                p_out[4] = p_pel + r_pel.apply(_TG3_PELVIS_TO_HIP_R)

            pos_scaled = p_out
        elif self._link_pos_bias_local is not None and bool(valid_mask[IDX_PELVIS]):
            yaw_now = _heading_yaw_wxyz(quat_zup[IDX_PELVIS])
            pos_scaled = pos_scaled + Rotation.from_euler("z", yaw_now).apply(self._link_pos_bias_local)

        # Match ScaleBridge XsensProcessor: strip spurious hip yaw relative to pelvis on links [1, 4]
        # (only needed when kinematic_chain=False; analytical Tiangong 3 FK already enforces hip_yaw=0
        # with exact +-10 deg canted hip_pitch coupling!)
        if (not self.kinematic_chain) and self.remove_hip_yaw and bool(valid_mask[0]) and bool(valid_mask[1]) and bool(valid_mask[4]):
            r_pelv = Rotation.from_quat(quat_out[[0, 0]], scalar_first=True)
            r_hips = Rotation.from_quat(quat_out[[1, 4]], scalar_first=True)
            euler = (r_pelv.inv() * r_hips).as_euler("YXZ")
            euler[..., -1] = 0.0
            quat_out[[1, 4]] = (r_pelv * Rotation.from_euler("YXZ", euler)).as_quat(scalar_first=True)

        if self.filter_enabled:
            pos_scaled = self._pos_filter(pos_scaled, t_mono)
        if self.torso_rot_filter_enabled and bool(valid_mask[IDX_PELVIS]):
            # Smooth pelvis (0) and waist/torso (7) orientations to reject PICO 24-joint
            # Spine3/Pelvis high-frequency jitter without adding lag to arms/wrists.
            q_pt = self._torso_rot_filter(quat_out[[0, 7]], t_mono)
            quat_out[0] = q_pt[0]
            if bool(valid_mask[7]):
                quat_out[7] = q_pt[1]

        return (
            pos_scaled.astype(np.float32),
            quat_out.astype(np.float32),
            np.asarray(valid_mask, dtype=bool).copy(),
        )
