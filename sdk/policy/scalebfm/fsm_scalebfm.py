"""Parallel ScaleBFM FSM State for Xmimic_sdk3 (Tiangong 3 29-DOF + XRoboToolkit PICO).

Product-grade implementation:
  - Self-contained contract (`sdk/policy/scalebfm/deploy.json`), zero mutation of SDK-A/DEXAMP.
  - Consumes Tiangong 3 pelvis IMU identically to Xmimic_sdk3 (sdk_a_scene.xml imu_waist_link
    is rigidly bolted to pelvis before waist joints).
  - Non-blocking standing calibration (yaw heading + horizontal offset alignment, keeping Z).
  - `reference_forcing = True`: tracks relative future displacement without external Vive on robot.
  - 3-level industrial safety & graceful degradation:
      L1: Ankle tracker loss (>100ms) -> instant 0-delay hot-switch UMI-4/WB-14 -> VR-3
      L2: Full PICO disconnect (>300ms) -> freeze last valid target safely (no zero/NaN shock)
      L3: Disconnect >2.0s / tilt >35 deg / non-finite / PICO E-stop -> fallback to FIX or STOP
  - Reuses Xmimic_sdk3's `TickDecimator`, optional EMA action filter, and `clamp_pd_target_by_torque`
    (preserving raw action history BEFORE filtering/clamping!).
"""

from __future__ import annotations

import json
import math
import os
import time
from pathlib import Path
from typing import Any, Dict, Optional, Sequence, Tuple

import numpy as np
import yaml
from scipy.spatial.transform import Rotation

from common.control_timing import TickDecimator
from common.fsm_transition import (
    JointWarmStartBlender,
    check_scalebfm_host_allowed,
    latch_handoff_state,
)
from common.torque_limiter import clamp_pd_target_by_torque
from FSM.fsm_base import FSMState, FSMStateName
from teleop.file_replay_source import FileReplayTeleopSource
from teleop.pose_ring_buffer import batch_slerp_wxyz
from teleop.protocol import (
    BFM_DISABLED_MODES,
    BFM_MODE_ANKLE_REQUIRED,
    BFM_MODE_NAMES,
    TeleopSource,
)
from teleop.retarget_direct_se3 import DirectSE3Retargeter
from teleop.retarget_mink_ik import MinkIKRetargeter, is_mink_ik_available
from teleop.xrobotoolkit_pico import XRoboToolkitPicoSource

from .backend import ScaleBfmInferenceBackend
from .kinematic_estimator import Tiangong3KinematicPelvisEstimator


def _quat_mul_wxyz(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack(
        (
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ),
        axis=-1,
    )


def _quat_conj_wxyz(q: np.ndarray) -> np.ndarray:
    out = q.copy()
    out[..., 1:4] *= -1.0
    return out


def _quat_apply_wxyz(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    xyz = q[..., 1:4]
    w = q[..., 0:1]
    t = 2.0 * np.cross(xyz, v, axis=-1)
    return v + w * t + np.cross(xyz, t, axis=-1)


def _heading_yaw_from_quat_wxyz(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    rot_x = 1.0 - 2.0 * (y * y + z * z)
    rot_y = 2.0 * (x * y + w * z)
    return math.atan2(rot_y, rot_x)


def _yaw_to_quat_wxyz(yaw: float) -> np.ndarray:
    h = 0.5 * float(yaw)
    return np.array([math.cos(h), 0.0, 0.0, math.sin(h)], dtype=np.float32)


def _tilt_deg_from_quat_wxyz(q: np.ndarray) -> float:
    g_body = _quat_apply_wxyz(_quat_conj_wxyz(q), np.array([0.0, 0.0, -1.0], dtype=np.float32))
    cos_tilt = float(np.clip(-g_body[2], -1.0, 1.0))
    return math.degrees(math.acos(cos_tilt))


def _console_notice(msg: str) -> None:
    """Print to runtime log AND mirror directly to clean operator console (TG_CONSOLE_FD) if present."""
    print(msg, flush=True)
    fd_env = os.environ.get("TG_CONSOLE_FD")
    if fd_env:
        try:
            os.write(int(fd_env), (msg + "\n").encode("utf-8", errors="replace"))
        except OSError:
            pass


# Strictly L/R mirror-symmetric canonical upright standing 14-link pose for Tiangong 3
# at `default_dof_pos` (pelvis-relative world coordinates, facing +X, Z-up; verified via MuJoCo FK).
_CANONICAL_STAND_POS_W = np.array(
    [
        [0.00000, 0.00000, 0.00000],    # 0: pelvis
        [0.00403, 0.14506, -0.15758],   # 1: hip_roll_l_link
        [0.04784, 0.14546, -0.53978],   # 2: knee_pitch_l_link
        [-0.01281, 0.14312, -0.93515],  # 3: ankle_roll_l_link
        [0.00403, -0.14506, -0.15758],  # 4: hip_roll_r_link
        [0.04784, -0.14546, -0.53978],  # 5: knee_pitch_r_link
        [-0.01281, -0.14312, -0.93515], # 6: ankle_roll_r_link
        [0.00000, 0.00000, 0.16222],    # 7: waist_pitch_link
        [0.00000, 0.21306, 0.35477],    # 8: shoulder_roll_l_link
        [0.02000, 0.27418, 0.10205],    # 9: elbow_pitch_l_link
        [0.09050, 0.33328, -0.14237],   # 10: wrist_roll_l_link
        [0.00000, -0.21306, 0.35477],   # 11: shoulder_roll_r_link
        [0.02000, -0.27418, 0.10205],   # 12: elbow_pitch_r_link
        [0.09050, -0.33328, -0.14237],  # 13: wrist_roll_r_link
    ],
    dtype=np.float32,
)
_CANONICAL_STAND_QUAT_WXYZ = np.array(
    [
        [1.00000, 0.00000, 0.00000, 0.00000],
        [0.99719, 0.00000, -0.07379, 0.01301],
        [0.99702, -0.00195, 0.07605, 0.01286],
        [0.99991, -0.00097, 0.00113, 0.01297],
        [0.99719, 0.00000, -0.07379, -0.01301],
        [0.99702, 0.00195, 0.07605, -0.01286],
        [0.99991, 0.00097, 0.00113, -0.01297],
        [1.00000, 0.00000, 0.00000, 0.00000],
        [0.99297, 0.11835, 0.00000, 0.00000],
        [0.97781, 0.11655, -0.17288, -0.02060],
        [0.97781, 0.11655, -0.17288, -0.02060],
        [0.99297, -0.11835, 0.00000, 0.00000],
        [0.97781, -0.11655, -0.17288, 0.02060],
        [0.97781, -0.11655, -0.17288, 0.02060],
    ],
    dtype=np.float32,
)


def _blend_se3_task(
    pos_a: np.ndarray,
    rot_a: np.ndarray,
    pos_b: np.ndarray,
    rot_b: np.ndarray,
    u: float,
) -> Tuple[np.ndarray, np.ndarray]:
    """Smoothly interpolate (1, K, 14, 3)/(4) SE(3) target sequences via linear pos + vectorized SLERP."""
    u_c = float(np.clip(u, 0.0, 1.0))
    pos_out = ((1.0 - u_c) * pos_a + u_c * pos_b).astype(np.float32)
    flat_a = rot_a.reshape(-1, 4)
    flat_b = rot_b.reshape(-1, 4)
    rot_out = batch_slerp_wxyz(flat_a, flat_b, u_c).reshape(rot_a.shape).astype(np.float32)
    return pos_out, rot_out


def _max_se3_delta(
    pos_a: np.ndarray, rot_a: np.ndarray, pos_b: np.ndarray, rot_b: np.ndarray
) -> Tuple[float, float]:
    """Return (max_pos_delta_m, max_rot_delta_deg) across all 14 links at frame 0."""
    p_err = float(np.max(np.linalg.norm(pos_b[0, 0] - pos_a[0, 0], axis=-1)))
    dots = np.clip(np.abs(np.sum(rot_a[0, 0] * rot_b[0, 0], axis=-1)), 0.0, 1.0)
    r_err_deg = float(np.degrees(2.0 * np.arccos(float(np.min(dots)))))
    return p_err, r_err_deg


class FSMStateScaleBFM(FSMState):
    """Parallel ScaleBFM whole-body & sparse-VR control state for Xmimic_sdk3."""

    def __init__(
        self,
        robot_data: Any,
        *,
        teleop_source: Optional[TeleopSource] = None,
        backend: Optional[ScaleBfmInferenceBackend] = None,
        deploy_json_path: Optional[Path | str] = None,
    ):
        super().__init__(robot_data)
        self._root = Path(__file__).resolve().parent
        config_path = getattr(robot_data, "config_file_", "")
        full_cfg = yaml.safe_load(Path(config_path).read_text()) if config_path and Path(config_path).is_file() else {}
        self.hardware = bool(full_cfg.get("scalebfm_hardware", not full_cfg.get("sim", True)))
        self.settings: Dict[str, Any] = dict(full_cfg.get("scalebfm", {}))

        contract_path = Path(deploy_json_path) if deploy_json_path else Path(
            self.settings.get("deploy_json", str(self._root / "deploy.json"))
        )
        if not contract_path.is_absolute():
            contract_path = self._root / contract_path
        self.contract = json.loads(contract_path.read_text())

        self.kp = np.asarray(self.contract["kp"], dtype=np.float64)
        self.kd = np.asarray(self.contract["kd"], dtype=np.float64)
        self.effort = np.asarray(self.contract["effort"], dtype=np.float64)
        self.default_dof_pos = np.asarray(self.contract["default_dof_pos"], dtype=np.float64)
        if any(x.shape != (29,) or not np.isfinite(x).all() for x in (self.kp, self.kd, self.effort, self.default_dof_pos)):
            raise ValueError("Invalid 29-DOF ScaleBFM deploy.json contract vectors")

        self.torque_limit_enabled = bool(self.settings.get("torque_limit_enabled", True))
        self.torque_limit_scale = float(self.settings.get("torque_limit_scale", 1.0))
        _tl_env = os.environ.get("XMIGCS_TORQUE_LIMIT_SCALE")
        if _tl_env is not None and _tl_env.strip() != "":
            self.torque_limit_enabled = True
            self.torque_limit_scale = float(_tl_env.strip())
        if not np.isfinite(self.torque_limit_scale) or self.torque_limit_scale <= 0.0 or (self.hardware and self.torque_limit_scale > 1.0):
            raise ValueError(f"Hardware torque_limit_scale must be finite in (0, 1.0], got {self.torque_limit_scale}")
        self.torque_limits = self.effort * self.torque_limit_scale

        self.action_filter_enabled = bool(self.settings.get("action_filter_enabled", False))
        self.action_filter_alpha = float(self.settings.get("action_filter_alpha", 0.35))

        self.policy_dt = float(self.contract.get("policy_dt", 0.02))
        control_dt = getattr(robot_data, "control_dt_", None)
        control_dt = float(control_dt if control_dt is not None else full_cfg.get("dt", 0.02))
        decimation = max(1, int(round(self.policy_dt / control_dt)))
        if not np.isclose(decimation * control_dt, self.policy_dt, rtol=1e-9, atol=1e-12):
            raise ValueError(f"ScaleBFM requires 50Hz inference: decimation={decimation} * dt={control_dt} != {self.policy_dt}")
        self.control_dt = control_dt
        self.decimation = decimation
        self._inference_clock = TickDecimator(self.decimation, self.control_dt, getattr(robot_data, "control_dt_", None))

        self.history_length = int(self.contract.get("history_length", 3))
        self.future_idx: Tuple[int, ...] = tuple(
            int(x) for x in self.settings.get("future_idx", self.contract.get("default_future_idx", [0, 1, 2, 3, 4, 10]))
        )
        # Zero-artificial-delay predictive lookahead (anchors slot 0 at exact latest_t = 0 ms lag,
        # predicting slots 1..K-1 over future_idx via damped pelvis/limb velocity extrapolation).
        self.zero_lag_prediction = bool(self.settings.get("zero_lag_prediction", False))
        # Optional low-latency velocity horizon extrapolation for slot -1 (causal mode only)
        self.extrapolate_horizon_s = float(self.settings.get("extrapolate_horizon_s", 0.0))
        self.extrapolate_vel_deadzone_mps = float(self.settings.get("extrapolate_vel_deadzone_mps", 0.04))
        self.extrapolate_vel_max_mps = float(self.settings.get("extrapolate_vel_max_mps", 1.20))
        self.reference_forcing = bool(self.settings.get("reference_forcing", True))
        # Fix 1: Drift-free pure-NumPy kinematic robot pelvis Z anchoring (restores true vertical
        # tracking error `ref_z - robot_z` during slow crouching / single- & double-knee kneeling).
        self.kinematic_z_anchoring = bool(self.settings.get("kinematic_z_anchoring", True))
        self.kinematic_z_floor_m = float(self.settings.get("kinematic_z_floor_m", 0.50))
        self.kinematic_z_max_err_m = float(self.settings.get("kinematic_z_max_err_m", 0.30))
        # Fix 2: Bounded leaky stance-foot XY lag feedback (closes the loop on small/slow human
        # steps while decaying cleanly to zero when stationary or tilted during push recovery).
        self.stance_xy_lag_feedback = bool(self.settings.get("stance_xy_lag_feedback", True))
        self.stance_xy_lag_max_m = float(self.settings.get("stance_xy_lag_max_m", 0.18))
        self.stance_xy_lag_leak_s = float(self.settings.get("stance_xy_lag_leak_s", 1.50))
        self.stance_xy_lag_idle_leak_s = float(self.settings.get("stance_xy_lag_idle_leak_s", 0.35))
        self.stance_xy_lag_idle_vel_mps = float(self.settings.get("stance_xy_lag_idle_vel_mps", 0.06))
        self.stance_xy_lag_tilt_freeze_deg = float(self.settings.get("stance_xy_lag_tilt_freeze_deg", 18.0))

        # Control mode & L1/L2/L3 safety parameters
        req_mode = int(self.settings.get("control_mode", 7))  # Default 7 = WholeBody-14 (PICO + 2 ankle trackers full skeleton)
        if not (0 <= req_mode < len(BFM_MODE_NAMES)) or req_mode in BFM_DISABLED_MODES:
            raise ValueError(
                f"Invalid/disabled ScaleBFM control_mode={req_mode} (mode 4 VR-5 is disabled; "
                "use 7=WholeBody-14 or 2=VR-3)"
            )
        self.requested_mode = req_mode
        self.active_mode = self.requested_mode
        sb_mode = self.settings.get("standby_mode", None)
        if sb_mode is not None:
            sb_idx = int(sb_mode)
            if not (0 <= sb_idx < len(BFM_MODE_NAMES)) or sb_idx in BFM_DISABLED_MODES:
                raise ValueError(f"Invalid ScaleBFM standby_mode={sb_idx}")
            self.standby_mode = sb_idx
        else:
            self.standby_mode = self.requested_mode
        self.entry_warm_start_s = max(float(self.settings.get("entry_warm_start_s", 0.0)), 0.0)
        self.heading_slip_bleed_tau_s = float(self.settings.get("heading_slip_bleed_tau_s", 0.0))
        self.heading_max_yaw_err_deg = float(self.settings.get("heading_max_yaw_err_deg", 0.0))
        self.heading_turn_rate_thresh_dps = float(self.settings.get("heading_turn_rate_thresh_dps", 20.0))
        self.l1_fallback_mode = int(self.settings.get("l1_fallback_mode", 2))  # 2 = VR-3
        self.l1_recover_hold_s = float(self.settings.get("l1_recover_hold_s", 0.5))
        self.l2_freeze_timeout_s = float(self.settings.get("l2_freeze_timeout_s", 0.30))
        self.l3_disconnect_timeout_s = float(self.settings.get("l3_disconnect_timeout_s", 2.0))
        self.max_entry_tilt_deg = float(self.settings.get("max_entry_tilt_deg", 15.0))
        self.max_run_tilt_deg = float(self.settings.get("max_run_tilt_deg", 35.0))
        self.tilt_guard_enabled = bool(self.settings.get("tilt_guard_enabled", True))
        self.adaptive_tilt_guard_enabled = bool(self.settings.get("adaptive_tilt_guard_enabled", True))
        self.low_pose_pelvis_z_m = float(self.settings.get("low_pose_pelvis_z_m", 0.65))
        self.low_pose_blend_span_m = max(float(self.settings.get("low_pose_blend_span_m", 0.15)), 1e-3)
        self.max_low_pose_tilt_deg = float(self.settings.get("max_low_pose_tilt_deg", 85.0))
        self.require_fix_entry = bool(self.settings.get("require_fix_entry", self.hardware))
        _teleop_kind = str((self.settings.get("teleop") or {}).get("source", "pico")).lower()
        # Hardware PICO safety default: enter SCALEBFM in upright balanced STANDBY holding
        # canonical standing pose, ignoring human movement until operator presses Right A.
        self.start_paused = bool(self.settings.get("start_paused", self.hardware and _teleop_kind == "pico"))
        # Smooth SE(3) cosine+SLERP transition durations for Right A enter (STANDBY -> LIVE)
        # and Right A exit (LIVE -> STANDBY returning to identical canonical home pose).
        self.teleop_blend_min_s = float(self.settings.get("teleop_blend_min_s", 0.30))
        self.teleop_exit_blend_min_s = float(self.settings.get("teleop_exit_blend_min_s", 0.55))
        self.teleop_blend_max_s = float(self.settings.get("teleop_blend_max_s", 1.40))
        self.teleop_blend_pos_speed_mps = float(self.settings.get("teleop_blend_pos_speed_mps", 0.50))
        self.teleop_blend_rot_speed_dps = float(self.settings.get("teleop_blend_rot_speed_dps", 100.0))
        self.toggle_debounce_s = max(float(self.settings.get("toggle_debounce_s", 0.30)), 0.0)
        self.right_a_max_frame_age_s = max(float(self.settings.get("right_a_max_frame_age_s", 1.50)), self.l2_freeze_timeout_s)
        # Right-A LIVE entry safety gates (prevent blending into frozen/stale or contorted PICO frames)
        self.right_a_max_entry_tilt_deg = float(self.settings.get("right_a_max_entry_tilt_deg", 35.0))
        self.right_a_reject_frozen_skeleton = bool(self.settings.get("right_a_reject_frozen_skeleton", True))
        self.right_a_frozen_window_s = float(self.settings.get("right_a_frozen_window_s", 0.45))
        self.right_a_frozen_min_delta_m = float(self.settings.get("right_a_frozen_min_delta_m", 1e-4))

        # Backend (TensorRT .engine -> ORT TRT/CUDA/CPU)
        self._injected_backend = backend is not None
        if backend is not None:
            self.backend = backend
        else:
            if self.hardware:
                host_ok, host_reason = check_scalebfm_host_allowed(sim=False)
                if not host_ok:
                    raise RuntimeError(f"[HostGuard] {host_reason}")
            onnx_p = Path(self.settings.get("onnx_path", str(self._root / self.contract.get("onnx_file", "policy.onnx"))))
            if not onnx_p.is_absolute():
                onnx_p = self._root / onnx_p
            eng_cfg = self.settings.get("engine_path", "auto")
            eng_p: Optional[Path | str] = None
            if eng_cfg and str(eng_cfg).lower() == "auto":
                eng_p = "auto"
            elif eng_cfg:
                eng_p = Path(eng_cfg)
                if not eng_p.is_absolute():
                    eng_p = self._root / eng_p
            self.backend = ScaleBfmInferenceBackend(
                onnx_path=onnx_p,
                engine_path=eng_p,
                preference=str(self.settings.get("backend", "auto")),
                ort_intra_threads=int(self.settings.get("ort_intra_threads", 0)),
                device_id=int(self.settings.get("device_id", 0)),
                use_cuda_graph=bool(self.settings.get("use_cuda_graph", True)),
                trt_fp16=bool(self.settings.get("trt_fp16", True)),
            )
            self.backend.warmup(self.default_dof_pos)

        # Teleop source (XRoboToolkit PICO + 2 ankles, or offline .npz file replay)
        self.teleop: TeleopSource = teleop_source if teleop_source is not None else self._build_teleop_source()
        self._teleop_started = False

        # Runtime state buffers
        self.root_quat_buf = np.zeros((1, self.history_length, 4), dtype=np.float32)
        self.base_ang_vel_buf = np.zeros((1, self.history_length, 3), dtype=np.float32)
        self.dof_pos_buf = np.zeros((1, self.history_length, 29), dtype=np.float32)
        self.dof_vel_buf = np.zeros((1, self.history_length, 29), dtype=np.float32)
        self.actions_buf = np.zeros((1, self.history_length, 29), dtype=np.float32)

        self._pos_offset = np.zeros(3, dtype=np.float32)
        self._quat_offset = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        self._calibrated = False
        self._prev_human_yaw: Optional[float] = None
        self._prev_state: Optional[FSMStateName] = None
        self._warm_start_q = self.default_dof_pos.copy()
        self._warm_start_elapsed_s: float = 0.0
        self._warm_blender = JointWarmStartBlender(motor_num=29, leg_count=12)
        self._active_kp = self.kp.copy()
        self._active_kd = self.kd.copy()
        self._kin_est = Tiangong3KinematicPelvisEstimator()
        self._last_kin_pelvis_z: float = 0.955
        self._xy_lag_err = np.zeros(2, dtype=np.float64)
        self._prev_ref_xy: Optional[np.ndarray] = None
        self._last_ref_pelvis_z: float = 1.0
        self._last_valid_pos_b: Optional[np.ndarray] = None
        self._last_valid_rot_b: Optional[np.ndarray] = None
        self._last_valid_toff: Optional[np.ndarray] = None

        self._degraded_l1 = False
        self._l1_recover_since: Optional[float] = None
        self._degraded_l2 = False
        self._teleop_paused = False
        self._last_toggle_mono: float = -1e9
        self._standby_yaw_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        # Smooth SE(3) transition state (for Right A enter & Right A exit back to canonical home)
        self._blend_mode: Optional[str] = None  # None | "enter_live" | "exit_standby"
        self._blend_elapsed_s: float = 0.0
        self._blend_duration_s: float = 1.0
        self._blend_duration_locked: bool = False
        self._blend_start_pos_h: Optional[np.ndarray] = None  # (14, 3) gravity-aligned heading frame
        self._blend_start_rot_h: Optional[np.ndarray] = None  # (14, 4) gravity-aligned heading frame
        self._blend_start_pelvis_z: float = 0.955
        self._last_sent_pos_h: np.ndarray = _CANONICAL_STAND_POS_W.copy()
        self._last_sent_rot_h: np.ndarray = _CANONICAL_STAND_QUAT_WXYZ.copy()
        self._force_fallback_state: Optional[FSMStateName] = None
        self.last_block_reason: str = ""

        self.unclamped_target = self.default_dof_pos.copy()
        self._filtered_target = self.default_dof_pos.copy()
        self.output_raw = np.zeros(29, dtype=np.float32)
        self.target = self.default_dof_pos.astype(np.float32)
        self.torque_limit_telemetry: Optional[Dict[str, Any]] = None
        self.last_telemetry: Dict[str, Any] = {}

    def _build_teleop_source(self) -> TeleopSource:
        tcfg = dict(self.settings.get("teleop", {}))
        kind = str(tcfg.get("source", "pico")).lower()
        if kind == "file":
            npz_path = Path(tcfg["motion_npz"])
            if not npz_path.is_absolute():
                npz_path = self._root / npz_path
            return FileReplayTeleopSource(npz_path, loop=bool(tcfg.get("loop", True)))

        # Build CPU Retargeter (Tier A DirectSE3 or Tier B optional MinkIK with graceful fallback)
        rcfg = dict(tcfg.get("retarget", {}))
        direct = DirectSE3Retargeter(
            input_frame=str(rcfg.get("input_frame", "pico_yup")),
            scale_factor=float(rcfg.get("scale_factor", 1.0)),
            auto_height_scale=bool(rcfg.get("auto_height_scale", True)),
            kinematic_chain=rcfg.get("kinematic_chain", None),
            remove_hip_yaw=bool(rcfg.get("remove_hip_yaw", True)),
            filter_enabled=bool(rcfg.get("filter_enabled", True)),
            filter_min_cutoff=float(rcfg.get("filter_min_cutoff", 14.0)),
            filter_beta=float(rcfg.get("filter_beta", 0.25)),
            pelvis_foot_min_cutoff=(
                float(rcfg["pelvis_foot_min_cutoff"]) if rcfg.get("pelvis_foot_min_cutoff") is not None else None
            ),
            pelvis_foot_beta=(
                float(rcfg["pelvis_foot_beta"]) if rcfg.get("pelvis_foot_beta") is not None else None
            ),
            torso_rot_filter_enabled=bool(rcfg.get("torso_rot_filter_enabled", True)),
            torso_rot_min_cutoff=float(rcfg.get("torso_rot_min_cutoff", 6.0)),
            torso_rot_beta=float(rcfg.get("torso_rot_beta", 0.15)),
        )
        retarget_mode = str(rcfg.get("mode", "direct_se3")).lower()
        retargeter: Any = direct
        if retarget_mode == "mink_ik":
            if is_mink_ik_available():
                xml_p = Path(rcfg.get("xml_path", str(self._root.parent / "sdk_a_to" / "scene_unitree_visual.xml")))
                retargeter = MinkIKRetargeter(xml_p, pre_retargeter=direct, max_iter=int(rcfg.get("max_iter", 4)))
            else:
                print("[ScaleBFM] Optional `mink` not installed; falling back to DirectSE3Retargeter.", flush=True)

        return XRoboToolkitPicoSource(
            retargeter=retargeter,
            transport=str(tcfg.get("transport", "udp_json")),
            host=str(tcfg.get("host", "0.0.0.0")),
            port=int(tcfg.get("port", 9765)),
            quat_order=str(tcfg.get("quat_order", "xyzw")),
            ankle_timeout_s=float(tcfg.get("ankle_timeout_s", 0.10)),
            stream_timeout_s=self.l2_freeze_timeout_s,
            retarget_max_hz=(float(tcfg["retarget_max_hz"]) if tcfg.get("retarget_max_hz") is not None else None),
            process_isolated=bool(tcfg.get("process_isolated", False)),
            cpu_affinity=tcfg.get("cpu_affinity"),
        )

    def _read_robot_imu(self) -> Tuple[np.ndarray, np.ndarray]:
        """Read Tiangong 3 pelvis quaternion (wxyz) and body-frame angular velocity (xyz).

        Priority order prevents stale cross-state reads after exiting `SDK_A`:
          1. `sdk_a_pelvis_quat` ONLY when explicitly flagged by an external HIL/sim harness
             (`robot_data_.external_pelvis_imu_override == True`)
          2. `sdk_a_imu_quat` (live unit quaternion refreshed every ROS `/imu/status` tick by
             `RobotInterfaceImpl.get_imu_data()`, immune to gimbal lock and stale state writes)
          3. `sdk_a_pelvis_quat` (offline unit-test / legacy harness fallback when `sdk_a_imu_quat`
             is not populated)
          4. `get_robot_quat()` (Euler fallback when no quaternion field is available)
        """
        d = self.robot_data_
        if bool(getattr(d, "external_pelvis_imu_override", False)) and hasattr(d, "sdk_a_pelvis_quat"):
            q_pel = np.asarray(d.sdk_a_pelvis_quat, dtype=np.float32)
            n_pel = float(np.linalg.norm(q_pel))
            if np.isfinite(q_pel).all() and n_pel > 0.9:
                gyro = np.asarray(getattr(d, "sdk_a_gyro", d.get_angular_velocity()), dtype=np.float32)
                return q_pel / n_pel, gyro
        if hasattr(d, "sdk_a_imu_quat"):
            q_imu = np.asarray(d.sdk_a_imu_quat, dtype=np.float32)
            n_imu = float(np.linalg.norm(q_imu))
            if np.isfinite(q_imu).all() and n_imu > 0.9:
                gyro = np.asarray(d.get_angular_velocity(), dtype=np.float32)
                return q_imu / n_imu, gyro
        if hasattr(d, "sdk_a_pelvis_quat"):
            q_pel = np.asarray(d.sdk_a_pelvis_quat, dtype=np.float32)
            n_pel = float(np.linalg.norm(q_pel))
            if np.isfinite(q_pel).all() and n_pel > 0.9:
                gyro = np.asarray(getattr(d, "sdk_a_gyro", d.get_angular_velocity()), dtype=np.float32)
                return q_pel / n_pel, gyro
        q = np.asarray(d.get_robot_quat(), dtype=np.float32)
        q = q / max(float(np.linalg.norm(q)), 1e-8)
        gyro = np.asarray(d.get_angular_velocity(), dtype=np.float32)
        return q, gyro

    def _calibrate_alignment(self, robot_quat_wxyz: np.ndarray) -> bool:
        latest = self.teleop.latest_frame()
        if latest is None:
            return False
        if isinstance(self.teleop, XRoboToolkitPicoSource):
            self.teleop.calibrate_retargeter_standing()
            latest = self.teleop.latest_frame() or latest

        ref_pelvis_pos = latest.body_pos_w[0].copy()
        ref_pelvis_pos[2] = 0.0  # Keep absolute height Z; only zero horizontal XY!
        ref_pelvis_quat = latest.body_quat_wxyz[0].copy()

        robot_yaw = _heading_yaw_from_quat_wxyz(robot_quat_wxyz)
        human_yaw = _heading_yaw_from_quat_wxyz(ref_pelvis_quat)
        self._pos_offset = ref_pelvis_pos.astype(np.float32)
        self._quat_offset = _yaw_to_quat_wxyz(robot_yaw - human_yaw)
        self._prev_human_yaw = float(human_yaw)
        self._kin_est.reset()
        self._xy_lag_err.fill(0.0)
        self._prev_ref_xy = None
        self._calibrated = True
        return True

    def set_requested_mode(self, mode_idx: int) -> str:
        idx = int(mode_idx)
        if not (0 <= idx < len(BFM_MODE_NAMES)):
            raise ValueError(f"control_mode must be in 0..{len(BFM_MODE_NAMES) - 1}, got {idx}")
        if idx in BFM_DISABLED_MODES:
            raise ValueError(
                f"control_mode {idx} (VR-5) is disabled; use 7 (WholeBody-14) or 2 (VR-3)"
            )
        self.requested_mode = idx
        if not self._degraded_l1:
            self.active_mode = idx
        return f"ScaleBFM mode -> {idx} ({BFM_MODE_NAMES[idx]})"

    def request_recalibrate(self) -> None:
        self._calibrated = False

    def telemetry_snapshot(self, now_mono: Optional[float] = None) -> Dict[str, Any]:
        """O(1) ScaleBFM + PICO state snapshot for the zero-interference telemetry sidecar."""
        snap: Dict[str, Any] = {}
        if hasattr(self.teleop, "telemetry_snapshot"):
            try:
                snap = self.teleop.telemetry_snapshot(now_mono=now_mono)
            except Exception:
                snap = {}
        elif self.teleop is not None:
            latest = self.teleop.latest_frame()
            h = self.teleop.health(now_mono=now_mono)
            snap = {
                "connected": bool(h.connected),
                "pico_t_mono_ns": int(latest.t_mono * 1e9) if latest is not None else 0,
                "pico_t_wall_ns": 0,
                "pico_age_ms": float(h.frame_age_s * 1000.0) if np.isfinite(h.frame_age_s) else float("nan"),
                "retarget_ms": float(h.retarget_ms),
                "right_a_seq": 0,
                "valid_mask": latest.valid_mask if latest is not None else None,
                "ret_pos_w": latest.body_pos_w if latest is not None else None,
                "ret_quat_wxyz": latest.body_quat_wxyz if latest is not None else None,
                "raw_pos": None,
                "raw_quat_wxyz": None,
            }
        snap["teleop_paused"] = bool(self._teleop_paused)
        snap["l1_degraded"] = bool(self._degraded_l1)
        snap["l2_frozen"] = bool(self._degraded_l2)
        snap["blend_mode"] = self._blend_mode or ""
        snap["blend_u"] = float(self.last_telemetry.get("blend_u", 0.0))
        snap["ref_pelvis_z"] = float(self._last_ref_pelvis_z)
        return snap

    def ensure_teleop_started(self) -> None:
        """Start teleop receiver early (e.g. UDP:9765) so ring buffer is warm before entering SCALEBFM."""
        if not self._teleop_started:
            self.teleop.start()
            self._teleop_started = True

    def prepare_transition(self, prev_state: FSMStateName, flag: Any = None) -> None:
        self._prev_state = prev_state

    def can_enter_from(self, current_state: FSMStateName, _flag: Any = None) -> bool:
        if self.hardware and not self._injected_backend:
            host_ok, host_reason = check_scalebfm_host_allowed(sim=False)
            if not host_ok:
                self.last_block_reason = host_reason
                return False
        if self.require_fix_entry and current_state != FSMStateName.FIX:
            self.last_block_reason = f"ScaleBFM requires entering from FIX (standing), not {current_state.name}"
            return False
        if not self._teleop_started:
            self.teleop.start()
            self._teleop_started = True
        if not self.start_paused:
            h = self.teleop.health()
            if not h.connected:
                self.last_block_reason = f"Teleop source {h.source_name!r} not connected (age={h.frame_age_s:.2f}s)"
                return False
        robot_q, _ = self._read_robot_imu()
        tilt = _tilt_deg_from_quat_wxyz(robot_q)
        if tilt > self.max_entry_tilt_deg:
            self.last_block_reason = f"Robot tilt {tilt:.1f} deg exceeds entry limit {self.max_entry_tilt_deg:.1f} deg"
            return False
        self.last_block_reason = ""
        return True

    def on_enter(self) -> None:
        self._inference_clock.reset()
        if not self._teleop_started:
            self.teleop.start()
            self._teleop_started = True

        robot_q, robot_gyro = self._read_robot_imu()
        qa = np.asarray(self.robot_data_.q_a_s_[6:], dtype=np.float32)
        qv = np.asarray(self.robot_data_.q_dot_a_s_[6:], dtype=np.float32)
        init_pose = qa.astype(np.float64) if np.any(qa) else self.default_dof_pos.copy()
        start_q, start_kp, start_kd, from_passive = latch_handoff_state(
            self.robot_data_, self._prev_state, self.kp, self.kd, motor_num=29,
        )
        if not np.any(start_q):
            start_q = init_pose.copy()

        self.root_quat_buf[:] = robot_q[None, None, :]
        self.base_ang_vel_buf[:] = robot_gyro[None, None, :]
        self.dof_pos_buf[:] = init_pose.astype(np.float32)[None, None, :]
        self.dof_vel_buf[:] = qv[None, None, :]
        self.actions_buf.fill(0.0)

        self.unclamped_target = init_pose.copy()
        self._filtered_target = init_pose.copy()
        self._warm_start_q = start_q.copy()
        self._warm_start_elapsed_s = 0.0
        if self.entry_warm_start_s > 0.0 or from_passive:
            upper_ws_cfg = self.settings.get("entry_upper_warm_start_s", None)
            upper_ws = max(self.entry_warm_start_s, float(upper_ws_cfg)) if upper_ws_cfg is not None else self.entry_warm_start_s
            self._warm_blender.reset(
                start_q, start_kp, start_kd,
                leg_duration_s=self.entry_warm_start_s,
                upper_duration_s=upper_ws,
                gain_duration_s=(0.35 if from_passive else None),
                upper_max_vel_rad_s=(1.0 if upper_ws_cfg is not None else None),
                upper_max_duration_s=1.6,
            )
            self._active_kp = start_kp.copy()
            self._active_kd = start_kd.copy()
        else:
            self._warm_blender.active = False
            self._active_kp = self.kp.copy()
            self._active_kd = self.kd.copy()
        self._kin_est.reset()
        self._last_kin_pelvis_z = 0.955
        self._xy_lag_err.fill(0.0)
        self._prev_ref_xy = None
        self.output_raw.fill(0.0)
        self.target = start_q.astype(np.float32)
        self.robot_data_.joint_kp_s_[:] = self._active_kp
        self.robot_data_.joint_kd_s_[:] = self._active_kd

        self._degraded_l1 = False
        self._l1_recover_since = None
        self._degraded_l2 = False
        self._teleop_paused = self.start_paused
        self._last_toggle_mono = -1e9
        self._prev_human_yaw = None
        self._standby_yaw_quat = _yaw_to_quat_wxyz(_heading_yaw_from_quat_wxyz(robot_q))
        self._blend_mode = None
        self._blend_elapsed_s = 0.0
        self._blend_duration_s = self.teleop_blend_min_s
        self._blend_duration_locked = False
        self._blend_start_pos_h = None
        self._blend_start_rot_h = None
        self._blend_start_pelvis_z = 0.955
        self._last_sent_pos_h = _CANONICAL_STAND_POS_W.copy()
        self._last_sent_rot_h = _CANONICAL_STAND_QUAT_WXYZ.copy()
        self.active_mode = self.standby_mode if self._teleop_paused else self.requested_mode
        self._force_fallback_state = None
        self._last_ref_pelvis_z = 0.955
        self._last_valid_pos_b = None
        self._last_valid_rot_b = None
        self._last_valid_toff = None
        # Clear any stale button press recorded before entering SCALEBFM
        self.teleop.consume_button_events()
        if self._teleop_paused:
            _console_notice(
                "[ScaleBFM] STANDBY (teleop paused): holding upright balanced stand. "
                "Stand upright with PICO and press Right A to start live teleop!"
            )
        else:
            self._calibrate_alignment(robot_q)

    def effective_run_tilt_limit_deg(self, ref_pelvis_z: Optional[float] = None) -> Optional[float]:
        """Return effective runtime tilt limit (deg), or None if tilt guard is disabled.

        During intentional low poses (crouch / double-knee kneel where teleop reference pelvis Z
        falls below ``low_pose_pelvis_z_m``), smoothly relaxes the tilt threshold up to
        ``max_low_pose_tilt_deg`` so heavy-box kneel-pickup does not false-trigger E-stop, while
        preserving strict ``max_run_tilt_deg`` during upright standing and walking.
        """
        if not self.tilt_guard_enabled:
            return None
        if not self.adaptive_tilt_guard_enabled:
            return float(self.max_run_tilt_deg)
        z = self._last_ref_pelvis_z if ref_pelvis_z is None else float(ref_pelvis_z)
        low_limit = max(float(self.max_run_tilt_deg), float(self.max_low_pose_tilt_deg))
        alpha = float(np.clip((z - self.low_pose_pelvis_z_m) / self.low_pose_blend_span_m, 0.0, 1.0))
        return low_limit + alpha * (float(self.max_run_tilt_deg) - low_limit)

    def _heading_pose_to_robot_base(
        self, pos_h: np.ndarray, rot_h: np.ndarray, robot_q: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Express a gravity-aligned, robot-heading-frame 14-link pose in the live robot base frame.

        Uses LIVE heading yaw (`_yaw_to_quat_wxyz(_heading_yaw_from_quat_wxyz(robot_q))`) so
        `q_rel = conj(robot_q) * live_yaw_q` applies pure gravity leveling (roll + pitch) with
        exact 0.0 deg yaw twist — eliminating sideways waist lean from floor/gantry yaw drift!
        """
        k_len = len(self.future_idx)
        live_yaw_q = _yaw_to_quat_wxyz(_heading_yaw_from_quat_wxyz(robot_q))
        q_rel = _quat_mul_wxyz(_quat_conj_wxyz(robot_q), live_yaw_q)[None, :]  # (1, 4)
        pos_b_1 = _quat_apply_wxyz(q_rel, pos_h)  # (14, 3)
        rot_b_1 = _quat_mul_wxyz(q_rel, rot_h)    # (14, 4)
        t_pos_b = np.repeat(pos_b_1[None, None, :, :], k_len, axis=1).astype(np.float32)
        t_rot_b = np.repeat(rot_b_1[None, None, :, :], k_len, axis=1).astype(np.float32)
        toff_b = (np.asarray(self.future_idx, dtype=np.float32) * float(self.policy_dt))[None, :, None]
        return t_pos_b, t_rot_b, toff_b

    def _robot_base_to_heading_pose(
        self, pos_b_14: np.ndarray, rot_b_14: np.ndarray, robot_q: np.ndarray
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Convert a single robot-base-frame 14-link pose into gravity-aligned live-heading frame."""
        live_yaw_q = _yaw_to_quat_wxyz(_heading_yaw_from_quat_wxyz(robot_q))
        q_inv_rel = _quat_mul_wxyz(_quat_conj_wxyz(live_yaw_q), robot_q)[None, :]  # (1, 4)
        pos_h = _quat_apply_wxyz(q_inv_rel, pos_b_14).astype(np.float32)
        rot_h = _quat_mul_wxyz(q_inv_rel, rot_b_14).astype(np.float32)
        return pos_h, rot_h

    def _compute_adaptive_blend_duration(
        self,
        pos_a: np.ndarray,
        rot_a: np.ndarray,
        pos_b: np.ndarray,
        rot_b: np.ndarray,
        *,
        min_s: Optional[float] = None,
    ) -> Tuple[float, float, float]:
        """Compute raised-cosine blend duration scaled by max SE(3) pose delta."""
        lo = self.teleop_blend_min_s if min_s is None else float(min_s)
        p_err, r_err_deg = _max_se3_delta(pos_a, rot_a, pos_b, rot_b)
        dur = max(
            lo,
            p_err / max(self.teleop_blend_pos_speed_mps, 0.05),
            r_err_deg / max(self.teleop_blend_rot_speed_dps, 5.0),
        )
        return float(np.clip(dur, lo, self.teleop_blend_max_s)), p_err, r_err_deg

    def _begin_exit_to_standby(self, robot_q: np.ndarray, reason: str) -> None:
        """Start smooth SE(3) cosine+SLERP return to the canonical upright STANDBY pose."""
        self._teleop_paused = True
        self._degraded_l2 = False
        self._kin_est.reset()
        self._xy_lag_err.fill(0.0)
        self._prev_ref_xy = None
        self._blend_mode = "exit_standby"
        self._blend_elapsed_s = 0.0
        self._blend_start_pos_h = self._last_sent_pos_h.copy()
        self._blend_start_rot_h = self._last_sent_rot_h.copy()
        self._blend_start_pelvis_z = float(self._last_ref_pelvis_z)
        start_pos_b, start_rot_b, _ = self._heading_pose_to_robot_base(
            self._blend_start_pos_h, self._blend_start_rot_h, robot_q
        )
        home_pos_b, home_rot_b, _ = self._build_canonical_stand_task(robot_q)
        dur, p_err, r_err = self._compute_adaptive_blend_duration(
            start_pos_b, start_rot_b, home_pos_b, home_rot_b, min_s=self.teleop_exit_blend_min_s
        )
        self._blend_duration_s = dur
        self._blend_duration_locked = True
        _console_notice(
            f"[ScaleBFM] {reason}: smoothly returning to canonical upright STANDBY "
            f"over {dur:.2f}s (pos_delta={p_err*100:.1f}cm, rot_delta={r_err:.1f}deg)"
        )

    def _build_canonical_stand_task(self, robot_q: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return canonical upright standing 14-link target in the live robot base frame."""
        return self._heading_pose_to_robot_base(_CANONICAL_STAND_POS_W, _CANONICAL_STAND_QUAT_WXYZ, robot_q)

    def _update_mode_and_safety(
        self, now_mono: float, robot_q: np.ndarray
    ) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, Any]]:
        """Evaluate L1/L2/L3 safety state and return (pos_b, rot_b, toff) for GPU inference."""
        # Edge-triggered PICO controller button:
        #   ONLY Right A (`toggle_teleop`) is bound: toggles teleop pause/resume with smooth
        #   SE(3) cosine+SLERP interpolation into live PICO (enter) and back to the exact same
        #   canonical upright standby home pose (exit). ScaleBFM stays active at 50 Hz throughout.
        btns = self.teleop.consume_button_events()
        if btns.get("pico_switch_a_conflict"):
            _console_notice(
                "[ScaleBFM] WARNING: PICO stream froze while Right A=True! "
                "Please UNCHECK 'Switch w/ A Button' in the PICO XRoboToolkit App and keep 'Send' ON!"
            )
        if btns.get("toggle_teleop") and (now_mono - self._last_toggle_mono) >= self.toggle_debounce_s:
            if self._teleop_paused:
                h_check = self.teleop.health(now_mono=now_mono)
                latest_f = self.teleop.latest_frame()
                has_usable_frame = (
                    latest_f is not None
                    and h_check.frame_age_s <= self.right_a_max_frame_age_s
                )
                entry_reject_reason: Optional[str] = None
                if not has_usable_frame:
                    entry_reject_reason = (
                        f"no fresh PICO stream (age={h_check.frame_age_s:.2f}s > "
                        f"{self.right_a_max_frame_age_s:.1f}s). Ensure PICO App 'Send' is ON and "
                        "'Switch w/ A Button' is UNCHECKED"
                    )
                else:
                    assert latest_f is not None
                    # Gate 1: Reject severely tilted / bent-over / inverted PICO poses before LIVE entry
                    pel_tilt = _tilt_deg_from_quat_wxyz(latest_f.body_quat_wxyz[0])
                    tor_tilt = _tilt_deg_from_quat_wxyz(latest_f.body_quat_wxyz[7])
                    tor_dz = float(latest_f.body_pos_w[7, 2] - latest_f.body_pos_w[0, 2])
                    if pel_tilt > self.right_a_max_entry_tilt_deg or tor_tilt > (self.right_a_max_entry_tilt_deg + 10.0):
                        entry_reject_reason = (
                            f"operator PICO pose NOT upright (pelvis_tilt={pel_tilt:.1f}deg, "
                            f"torso_tilt={tor_tilt:.1f}deg > limit {self.right_a_max_entry_tilt_deg:.0f}deg). "
                            "Stand upright and verify PICO Body Tracking is active"
                        )
                    elif bool(latest_f.valid_mask[7]) and tor_dz < 0.05:
                        entry_reject_reason = (
                            f"abnormal PICO torso height (torso_z - pelvis_z = {tor_dz*100:.1f}cm < 5cm). "
                            "Restart PICO Body Tracking / ~/start_pico.sh"
                        )
                    # Gate 2: Reject frozen cached PICO skeleton (e.g. RoboticsServiceProcess repeating old frame)
                    elif (
                        self.right_a_reject_frozen_skeleton
                        and latest_f.source_name == "xrobotoolkit_pico"
                        and bool(latest_f.valid_mask[3] and latest_f.valid_mask[6])
                        and hasattr(self.teleop, "buffer")
                        and hasattr(self.teleop.buffer, "recent_motion_span_m")
                    ):
                        span_m = self.teleop.buffer.recent_motion_span_m(self.right_a_frozen_window_s)
                        if span_m is not None and span_m < self.right_a_frozen_min_delta_m:
                            entry_reject_reason = (
                                f"PICO 24-joint body skeleton is FROZEN (max_delta={span_m*1000:.3f}mm over "
                                f"{self.right_a_frozen_window_s:.2f}s). Check PICO App Body Tracking 'Send' "
                                "or restart ~/start_pico.sh on node1"
                            )

                if entry_reject_reason is not None:
                    _console_notice(
                        f"[ScaleBFM] Right A BLOCKED ({entry_reject_reason}); staying safely in upright STANDBY."
                    )
                else:
                    self._last_toggle_mono = now_mono
                    self._teleop_paused = False
                    self._calibrate_alignment(robot_q)
                    self._blend_mode = "enter_live"
                    self._blend_elapsed_s = 0.0
                    self._blend_duration_s = self.teleop_blend_min_s
                    self._blend_duration_locked = False
                    self._blend_start_pos_h = self._last_sent_pos_h.copy()
                    self._blend_start_rot_h = self._last_sent_rot_h.copy()
                    self._blend_start_pelvis_z = float(self._last_ref_pelvis_z)
                    _console_notice(
                        "[ScaleBFM] Right A -> Teleop LIVE (smooth SE(3) cosine+SLERP entry into live PICO)"
                    )
            else:
                self._last_toggle_mono = now_mono
                self._begin_exit_to_standby(robot_q, "Right A -> Teleop PAUSED")

        if not self._teleop_paused:
            latest_for_tilt = self.teleop.latest_frame()
            if latest_for_tilt is not None and np.isfinite(latest_for_tilt.body_pos_w[0, 2]):
                self._last_ref_pelvis_z = float(latest_for_tilt.body_pos_w[0, 2])
        elif self._blend_mode == "exit_standby":
            u_z = 0.5 * (1.0 - math.cos(math.pi * min(self._blend_elapsed_s / max(self._blend_duration_s, 1e-3), 1.0)))
            self._last_ref_pelvis_z = (1.0 - u_z) * self._blend_start_pelvis_z + u_z * 0.955
        else:
            self._last_ref_pelvis_z = 0.955

        tilt_deg = _tilt_deg_from_quat_wxyz(robot_q)
        eff_tilt_limit = self.effective_run_tilt_limit_deg(self._last_ref_pelvis_z)
        if eff_tilt_limit is not None and tilt_deg > eff_tilt_limit:
            self._force_fallback_state = FSMStateName.STOP
            return None, {
                "event": f"tilt_exceeded:{tilt_deg:.1f}deg>{eff_tilt_limit:.1f}deg",
                "tilt_deg": tilt_deg,
                "effective_tilt_limit_deg": eff_tilt_limit,
                "ref_pelvis_z": self._last_ref_pelvis_z,
            }

        # Standby / intentional Right-A teleop pause: smoothly return to (and then hold) the
        # EXACT SAME canonical upright standing pose used before entering teleop!
        # Uses `standby_mode` (e.g. VR-3 = 2 on hardware) so legs are free to step if pushed.
        if self._teleop_paused:
            self.active_mode = self.standby_mode
            home_pos_b, home_rot_b, home_toff = self._build_canonical_stand_task(robot_q)
            if self._blend_mode == "exit_standby" and self._blend_start_pos_h is not None and self._blend_start_rot_h is not None:
                frac = min(max(self._blend_elapsed_s / max(self._blend_duration_s, 1e-3), 0.0), 1.0)
                u = 0.5 * (1.0 - math.cos(math.pi * frac))
                start_pos_b, start_rot_b, _ = self._heading_pose_to_robot_base(
                    self._blend_start_pos_h, self._blend_start_rot_h, robot_q
                )
                out_pos_b, out_rot_b = _blend_se3_task(start_pos_b, start_rot_b, home_pos_b, home_rot_b, u)
                self._blend_elapsed_s += float(self.policy_dt)
                if frac >= 1.0:
                    self._blend_mode = None
                    self._blend_start_pos_h = None
                    self._blend_start_rot_h = None
                    _console_notice("[ScaleBFM] Returned to canonical upright STANDBY pose.")
                self._last_sent_pos_h, self._last_sent_rot_h = self._robot_base_to_heading_pose(
                    out_pos_b[0, 0], out_rot_b[0, 0], robot_q
                )
                return (out_pos_b, out_rot_b, home_toff), {
                    "teleop_paused": True,
                    "standby_canonical": False,
                    "blend_mode": "exit_standby",
                    "blend_u": u,
                    "tilt_deg": tilt_deg,
                    "effective_tilt_limit_deg": eff_tilt_limit,
                    "ref_pelvis_z": self._last_ref_pelvis_z,
                }

            self._last_sent_pos_h = _CANONICAL_STAND_POS_W.copy()
            self._last_sent_rot_h = _CANONICAL_STAND_QUAT_WXYZ.copy()
            return (home_pos_b, home_rot_b, home_toff), {
                "teleop_paused": True,
                "standby_canonical": True,
                "tilt_deg": tilt_deg,
                "effective_tilt_limit_deg": eff_tilt_limit,
                "ref_pelvis_z": self._last_ref_pelvis_z,
            }

        h = self.teleop.health(now_mono=now_mono)

        # L3: Prolonged disconnect:
        #   - In hardware standby-capable mode (`start_paused=True`), NEVER bounce through FIX
        #     (FIX immediately re-enters SCALEBFM when flag.fsm_state_command stays gotoSCALEBFM!);
        #     instead smoothly cosine+SLERP back to canonical upright STANDBY while staying active.
        #   - Otherwise (non-standby / offline replay), fall back to FIX as before.
        if h.frame_age_s > self.l3_disconnect_timeout_s:
            if self.start_paused:
                self._begin_exit_to_standby(
                    robot_q,
                    f"PICO stream lost ({h.frame_age_s:.1f}s > {self.l3_disconnect_timeout_s:.1f}s)",
                )
                start_pos_b, start_rot_b, start_toff = self._heading_pose_to_robot_base(
                    self._blend_start_pos_h, self._blend_start_rot_h, robot_q
                )
                return (start_pos_b, start_rot_b, start_toff), {
                    "teleop_paused": True,
                    "blend_mode": "exit_standby",
                    "blend_u": 0.0,
                    "event": f"l3_standby:{h.frame_age_s:.2f}s",
                    "tilt_deg": tilt_deg,
                }
            self._force_fallback_state = FSMStateName.FIX
            return None, {"event": f"l3_disconnect:{h.frame_age_s:.2f}s"}

        # L2: Short stream drop (>300ms) -> freeze last valid target safely
        if not h.connected or h.frame_age_s > self.l2_freeze_timeout_s:
            self._degraded_l2 = True
            self._kin_est.reset()
            self._xy_lag_err.fill(0.0)
            self._prev_ref_xy = None
            if self._last_valid_pos_b is not None and self._last_valid_rot_b is not None and self._last_valid_toff is not None:
                # Hold stationary pose (repeat frame 0 across all 6 future slots so velocity target -> 0)
                frozen_pos = np.repeat(self._last_valid_pos_b[:, 0:1, :, :], len(self.future_idx), axis=1)
                frozen_rot = np.repeat(self._last_valid_rot_b[:, 0:1, :, :], len(self.future_idx), axis=1)
                return (frozen_pos, frozen_rot, self._last_valid_toff), {"l2_frozen": True, "age_s": h.frame_age_s}
            return None, {"l2_waiting": True, "age_s": h.frame_age_s}

        was_l2 = self._degraded_l2
        self._degraded_l2 = False
        if was_l2 and self._last_valid_pos_b is not None:
            # Smoothly SE(3) cosine+SLERP blend back into live PICO after a Wi-Fi freeze
            # instead of jumping instantaneously (critical with kinematic_z_anchoring).
            self._blend_mode = "enter_live"
            self._blend_elapsed_s = 0.0
            self._blend_duration_s = self.teleop_blend_min_s
            self._blend_duration_locked = False
            self._blend_start_pos_h = self._last_sent_pos_h.copy()
            self._blend_start_rot_h = self._last_sent_rot_h.copy()
            self._blend_start_pelvis_z = float(self._last_ref_pelvis_z)

        if not self._calibrated:
            self._calibrate_alignment(robot_q)

        # L1: Ankle tracker loss -> 0-delay hot-switch to VR-3 (Mode 2)
        if self.requested_mode in BFM_MODE_ANKLE_REQUIRED:
            if not h.ankles_valid:
                if not self._degraded_l1:
                    self._degraded_l1 = True
                    self.active_mode = self.l1_fallback_mode if h.pelvis_valid else 1
                self._l1_recover_since = None
            elif self._degraded_l1:
                if self._l1_recover_since is None:
                    self._l1_recover_since = now_mono
                elif (now_mono - self._l1_recover_since) >= self.l1_recover_hold_s:
                    self._degraded_l1 = False
                    self.active_mode = self.requested_mode
                    self._l1_recover_since = None
            else:
                self.active_mode = self.requested_mode
        else:
            self._degraded_l1 = False
            self.active_mode = self.requested_mode

        if self.zero_lag_prediction and hasattr(self.teleop, "query_zero_lag_future"):
            q_res = self.teleop.query_zero_lag_future(self.future_idx, self.policy_dt, now_mono=now_mono)
        else:
            q_res = self.teleop.query_causal_future(self.future_idx, self.policy_dt, now_mono=now_mono)
        if q_res is None:
            return None, {"event": "empty_buffer"}

        pos_w_k, quat_w_k, toff_k, _valid_mask, age_s = q_res

        # Heading-slip bleed + soft yaw error clamp:
        #   - When operator is NOT intentionally spinning (`|d_human_yaw/dt| < thresh`), gently
        #     bleed `_quat_offset` toward live `robot_yaw - human_yaw` so foot yaw slippage on the
        #     floor never locks in a permanent sideways compass fight.
        #   - Clamp effective yaw residual to +-`heading_max_yaw_err_deg` so sudden foot slip
        #     cannot rotate all 14 target bodies sideways while stepping.
        human_yaw_now = _heading_yaw_from_quat_wxyz(quat_w_k[0, 0])
        robot_yaw_now = _heading_yaw_from_quat_wxyz(robot_q)
        if self._prev_human_yaw is None:
            human_yaw_rate_dps = 0.0
        else:
            d_hy = ((human_yaw_now - self._prev_human_yaw + math.pi) % (2.0 * math.pi)) - math.pi
            human_yaw_rate_dps = abs(math.degrees(d_hy)) / max(float(self.policy_dt), 1e-3)
        self._prev_human_yaw = float(human_yaw_now)

        if self.heading_slip_bleed_tau_s > 0.0 and human_yaw_rate_dps < self.heading_turn_rate_thresh_dps:
            cur_off_yaw = _heading_yaw_from_quat_wxyz(self._quat_offset)
            desired_off_yaw = robot_yaw_now - human_yaw_now
            err_off = ((desired_off_yaw - cur_off_yaw + math.pi) % (2.0 * math.pi)) - math.pi
            bleed_alpha = min(1.0, float(self.policy_dt) / max(self.heading_slip_bleed_tau_s, 0.05))
            self._quat_offset = _yaw_to_quat_wxyz(cur_off_yaw + bleed_alpha * err_off)

        # Align human world trajectory to robot calibrated heading + XY zero
        q_off = self._quat_offset[None, None, :]  # (1, 1, 4)
        pos_aligned = _quat_apply_wxyz(q_off, pos_w_k - self._pos_offset[None, None, :])
        quat_aligned = _quat_mul_wxyz(q_off, quat_w_k)

        q_align_eff = self._quat_offset
        if self.heading_max_yaw_err_deg > 0.0:
            aligned_yaw = _heading_yaw_from_quat_wxyz(quat_aligned[0, 0])
            yaw_err = ((aligned_yaw - robot_yaw_now + math.pi) % (2.0 * math.pi)) - math.pi
            max_err = math.radians(self.heading_max_yaw_err_deg)
            if abs(yaw_err) > max_err:
                trim_yaw = math.copysign(max_err, yaw_err) - yaw_err
                q_trim_1 = _yaw_to_quat_wxyz(trim_yaw)
                q_trim = q_trim_1[None, None, :]
                pel0 = pos_aligned[0:1, 0:1, :]
                pos_aligned = pel0 + _quat_apply_wxyz(q_trim, pos_aligned - pel0)
                quat_aligned = _quat_mul_wxyz(q_trim, quat_aligned)
                q_align_eff = _quat_mul_wxyz(q_trim_1, self._quat_offset)

        # Causal-mode optional slot -1 extrapolation (zero_lag_prediction already covers full future_idx)
        eff_toff_k = toff_k.copy()
        if (not self.zero_lag_prediction) and self.extrapolate_horizon_s > 0.0 and len(eff_toff_k) >= 2:
            cur_h = float(eff_toff_k[-1, 0])
            dt_ext = self.extrapolate_horizon_s - cur_h
            if dt_ext > 1e-3 and cur_h >= 0.04:
                v_xy = (pos_aligned[-1, 0, :2] - pos_aligned[0, 0, :2]) / cur_h
                speed = float(np.linalg.norm(v_xy))
                if speed < self.extrapolate_vel_deadzone_mps:
                    v_xy = np.zeros(2, dtype=np.float32)
                elif speed > self.extrapolate_vel_max_mps:
                    v_xy = v_xy * (self.extrapolate_vel_max_mps / speed)
                pos_aligned = pos_aligned.copy()
                pos_aligned[-1, :, :2] += v_xy[None, :] * float(dt_ext)
                eff_toff_k[-1, 0] = float(self.extrapolate_horizon_s)

        # Estimate live drift-free robot pelvis height Z & stance-foot horizontal velocity
        qa_now = np.asarray(self.robot_data_.q_a_s_[6:], dtype=np.float64)
        if qa_now.size >= 12:
            pel_z_est, v_rob_xy = self._kin_est.estimate(robot_q, qa_now, dt=float(self.policy_dt))
        else:
            self._kin_est.reset()
            pel_z_est, v_rob_xy = 0.955, np.zeros(2, dtype=np.float64)
        self._last_kin_pelvis_z = float(pel_z_est)

        # Anchor root_pos_ref:
        #   - XY: reference_forcing + optional bounded leaky stance-foot lag feedback `e_xy`
        #         (closes the loop on small/slow human steps without unbounded drift)
        #   - Z:  drift-free kinematic robot pelvis height `pel_z_est` (restores true vertical
        #         tracking error `ref_z - robot_z` so slow squats/kneels respond immediately!)
        root_pos_ref = pos_aligned[0, 0].copy() if self.reference_forcing else np.zeros(3, dtype=np.float32)
        if self.reference_forcing and self.kinematic_z_anchoring and self._calibrated:
            raw_ref_z = float(pos_aligned[0, 0, 2])
            if raw_ref_z < self.kinematic_z_floor_m:
                pos_aligned = pos_aligned.copy()
                pos_aligned[:, :, 2] += float(self.kinematic_z_floor_m - raw_ref_z)
            ref_z_eff = max(raw_ref_z, self.kinematic_z_floor_m)
            if 0.30 <= pel_z_est <= 1.15:
                root_pos_ref[2] = float(
                    np.clip(
                        pel_z_est,
                        ref_z_eff - self.kinematic_z_max_err_m,
                        ref_z_eff + self.kinematic_z_max_err_m,
                    )
                )
            else:
                root_pos_ref[2] = float(ref_z_eff)

        if self.reference_forcing and self.stance_xy_lag_feedback and self._calibrated:
            # Differentiate in raw PICO world XY and rotate by effective heading alignment
            # so slow heading-slip bleed never creates a fake lever-arm velocity far from origin!
            cur_ref_w_xy = pos_w_k[0, 0, :2].astype(np.float64)
            if self._blend_mode is not None:
                self._xy_lag_err.fill(0.0)
            elif self._prev_ref_xy is not None:
                dt_p = max(float(self.policy_dt), 1e-3)
                d_w = np.array(
                    [cur_ref_w_xy[0] - self._prev_ref_xy[0], cur_ref_w_xy[1] - self._prev_ref_xy[1], 0.0],
                    dtype=np.float32,
                )
                v_hum_xy = _quat_apply_wxyz(q_align_eff, d_w)[:2].astype(np.float64) / dt_p
                hum_spd = float(np.linalg.norm(v_hum_xy))
                if tilt_deg > self.stance_xy_lag_tilt_freeze_deg:
                    # Freeze & rapidly bleed lag during external shoves so it never fights push recovery
                    self._xy_lag_err *= math.exp(-dt_p / 0.15)
                else:
                    tau_eff = (
                        self.stance_xy_lag_leak_s
                        if hum_spd > self.stance_xy_lag_idle_vel_mps
                        else self.stance_xy_lag_idle_leak_s
                    )
                    self._xy_lag_err = (
                        self._xy_lag_err * math.exp(-dt_p / max(tau_eff, 0.05))
                        + (v_hum_xy - v_rob_xy) * dt_p
                    )
                    en = float(np.linalg.norm(self._xy_lag_err))
                    if en > self.stance_xy_lag_max_m and en > 1e-8:
                        self._xy_lag_err *= self.stance_xy_lag_max_m / en
            self._prev_ref_xy = cur_ref_w_xy
            root_pos_ref[0] -= float(self._xy_lag_err[0])
            root_pos_ref[1] -= float(self._xy_lag_err[1])

        q_robot_inv = _quat_conj_wxyz(robot_q)[None, None, :]
        t_pos_b = _quat_apply_wxyz(q_robot_inv, pos_aligned - root_pos_ref[None, None, :])[None].astype(np.float32)
        t_rot_b = _quat_mul_wxyz(q_robot_inv, quat_aligned)[None].astype(np.float32)
        toff_b = eff_toff_k[None].astype(np.float32)

        blend_u = 1.0
        blend_tag: Optional[str] = None
        if self._blend_mode == "enter_live" and self._blend_start_pos_h is not None and self._blend_start_rot_h is not None:
            start_pos_b, start_rot_b, _ = self._heading_pose_to_robot_base(
                self._blend_start_pos_h, self._blend_start_rot_h, robot_q
            )
            if not self._blend_duration_locked:
                dur, p_err, r_err = self._compute_adaptive_blend_duration(
                    start_pos_b, start_rot_b, t_pos_b, t_rot_b
                )
                self._blend_duration_s = dur
                self._blend_duration_locked = True
                _console_notice(
                    f"[ScaleBFM] Smooth STANDBY -> LIVE blend over {dur:.2f}s "
                    f"(initial pos_delta={p_err*100:.1f}cm, rot_delta={r_err:.1f}deg)"
                )
            frac = min(max(self._blend_elapsed_s / max(self._blend_duration_s, 1e-3), 0.0), 1.0)
            blend_u = 0.5 * (1.0 - math.cos(math.pi * frac))
            t_pos_b, t_rot_b = _blend_se3_task(start_pos_b, start_rot_b, t_pos_b, t_rot_b, blend_u)
            blend_tag = "enter_live"
            self._blend_elapsed_s += float(self.policy_dt)
            if frac >= 1.0:
                self._blend_mode = None
                self._blend_start_pos_h = None
                self._blend_start_rot_h = None

        self._last_valid_pos_b = t_pos_b
        self._last_valid_rot_b = t_rot_b
        self._last_valid_toff = toff_b
        self._last_sent_pos_h, self._last_sent_rot_h = self._robot_base_to_heading_pose(
            t_pos_b[0, 0], t_rot_b[0, 0], robot_q
        )
        return (t_pos_b, t_rot_b, toff_b), {
            "age_s": age_s,
            "tilt_deg": tilt_deg,
            "effective_tilt_limit_deg": eff_tilt_limit,
            "ref_pelvis_z": self._last_ref_pelvis_z,
            "kin_pelvis_z": self._last_kin_pelvis_z,
            "xy_lag_m": float(np.linalg.norm(self._xy_lag_err)),
            "retarget_ms": h.retarget_ms,
            "blend_mode": blend_tag,
            "blend_u": blend_u,
        }

    def run(self, flag: Any) -> None:
        d = self.robot_data_
        now_mono = time.monotonic()

        if self._inference_clock.step():
            robot_q, robot_gyro = self._read_robot_imu()
            qa = np.asarray(d.q_a_s_[6:], dtype=np.float32)
            qv = np.asarray(d.q_dot_a_s_[6:], dtype=np.float32)

            # Shift history buffers & insert latest state + previous RAW action
            self.root_quat_buf = np.roll(self.root_quat_buf, -1, axis=1)
            self.base_ang_vel_buf = np.roll(self.base_ang_vel_buf, -1, axis=1)
            self.dof_pos_buf = np.roll(self.dof_pos_buf, -1, axis=1)
            self.dof_vel_buf = np.roll(self.dof_vel_buf, -1, axis=1)
            self.actions_buf = np.roll(self.actions_buf, -1, axis=1)

            self.root_quat_buf[0, -1] = robot_q
            self.base_ang_vel_buf[0, -1] = robot_gyro
            self.dof_pos_buf[0, -1] = qa
            self.dof_vel_buf[0, -1] = qv
            self.actions_buf[0, -1] = self.output_raw

            task_tuple, safety_info = self._update_mode_and_safety(now_mono, robot_q)
            if task_tuple is not None:
                t_pos_b, t_rot_b, toff_b = task_tuple
                feed = {
                    "root_quat_buffer": self.root_quat_buf,
                    "base_ang_vel_buffer": self.base_ang_vel_buf,
                    "dof_pos_buffer": self.dof_pos_buf,
                    "dof_vel_buffer": self.dof_vel_buf,
                    "actions_buffer": self.actions_buf,
                    "target_body_pos_future_to_robot_base": t_pos_b,
                    "target_body_rot_future_to_robot_base": t_rot_b,
                    "control_mode": np.array([self.active_mode], dtype=np.int64),
                    "future_time_offsets": toff_b,
                }
                tgt, raw = self.backend.run(feed)
                if not (np.isfinite(tgt).all() and np.isfinite(raw).all()):
                    self._force_fallback_state = FSMStateName.STOP
                    safety_info["event"] = "nonfinite_policy_output"
                else:
                    self.unclamped_target = tgt[0].astype(np.float64)
                    self.output_raw = raw[0].astype(np.float32)

            self.last_telemetry = {
                "backend": self.backend.active_backend,
                "infer_ms": self.backend.last_infer_ms,
                "requested_mode": BFM_MODE_NAMES[self.requested_mode],
                "active_mode": BFM_MODE_NAMES[self.active_mode],
                "degraded_l1": self._degraded_l1,
                "degraded_l2": self._degraded_l2,
                "teleop_paused": self._teleop_paused,
                "calibrated": self._calibrated,
                **safety_info,
            }

        # Optional EMA filter (strictly AFTER raw action history update!)
        if self.action_filter_enabled and self.action_filter_alpha < 1.0:
            self._filtered_target += self.action_filter_alpha * (self.unclamped_target - self._filtered_target)
            desired_target = self._filtered_target.copy()
        else:
            self._filtered_target[:] = self.unclamped_target
            desired_target = self.unclamped_target

        # Smooth torque-continuous raised-cosine entry warm-start (pose + PD gains together,
        # exact u=0 on tick 0) so first-tick hip/knee/ankle/waist handoff never slams motors!
        if self._warm_blender.active:
            desired_target, cmd_kp, cmd_kd = self._warm_blender.step(
                desired_target, self.kp, self.kd, float(self.control_dt),
            )
            self._warm_start_elapsed_s = self._warm_blender.elapsed_s
            self._active_kp = cmd_kp
            self._active_kd = cmd_kd
        else:
            cmd_kp = self.kp
            cmd_kd = self.kd
            self._active_kp = self.kp
            self._active_kd = self.kd

        # Hardware-safe torque clamping (enforces 91 Nm waist / 55 Nm ankle limits!)
        if self.torque_limit_enabled:
            exec_q_d, _, tau_raw, tau_clip, clipped_mask = clamp_pd_target_by_torque(
                q_d=desired_target,
                q_a=d.q_a_s_[6:],
                q_dot_a=d.q_dot_a_s_[6:],
                kp=cmd_kp,
                kd=cmd_kd,
                effort_limit=self.torque_limits,
            )
            self.torque_limit_telemetry = {
                "enabled": True,
                "scale": self.torque_limit_scale,
                "clipped_joints": int(clipped_mask.sum()),
                "max_raw_effort_ratio": float(np.max(np.abs(tau_raw) / self.torque_limits)),
                "max_cmd_effort_ratio": float(np.max(np.abs(tau_clip) / self.torque_limits)),
            }
        else:
            exec_q_d = desired_target
            self.torque_limit_telemetry = {"enabled": False, "clipped_joints": 0}

        d.q_d_s_[6:] = exec_q_d
        d.q_dot_d_s_.fill(0.0)
        d.tau_d_s_.fill(0.0)
        d.joint_kp_s_[:] = cmd_kp
        d.joint_kd_s_[:] = cmd_kd
        self.target = np.asarray(exec_q_d, dtype=np.float32)

    def on_exit(self) -> None:
        self._prev_state = None

    def shutdown(self) -> None:
        if self._teleop_started:
            self.teleop.stop()
            self._teleop_started = False

    def check_transition(self, flag: Any) -> FSMStateName:
        if self._force_fallback_state is not None:
            return self._force_fallback_state
        return {
            "gotoSTOP": FSMStateName.STOP,
            "gotoZERO": FSMStateName.ZERO,
            "gotoFIX": FSMStateName.FIX,
            "gotoPASSIVE": FSMStateName.PASSIVE,
            "gotoSDK_A": FSMStateName.SDK_A,
            "gotoMULTIAMP": FSMStateName.MULTIAMP,
            "gotoDEXAMP": FSMStateName.DEXAMP,
            "gotoDEXDELTA": FSMStateName.DEXDELTA,
        }.get(getattr(flag, "fsm_state_command", ""), FSMStateName.SCALEBFM)
