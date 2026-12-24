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
from common.torque_limiter import clamp_pd_target_by_torque
from FSM.fsm_base import FSMState, FSMStateName
from teleop.file_replay_source import FileReplayTeleopSource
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
        self.reference_forcing = bool(self.settings.get("reference_forcing", True))

        # Control mode & L1/L2/L3 safety parameters
        req_mode = int(self.settings.get("control_mode", 7))  # Default 7 = WholeBody-14 (PICO + 2 ankle trackers full skeleton)
        if not (0 <= req_mode < len(BFM_MODE_NAMES)) or req_mode in BFM_DISABLED_MODES:
            raise ValueError(
                f"Invalid/disabled ScaleBFM control_mode={req_mode} (mode 4 VR-5 is disabled; "
                "use 7=WholeBody-14 or 2=VR-3)"
            )
        self.requested_mode = req_mode
        self.active_mode = self.requested_mode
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

        # Backend (TensorRT .engine -> ORT TRT/CUDA/CPU)
        if backend is not None:
            self.backend = backend
        else:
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
        self._last_ref_pelvis_z: float = 1.0
        self._last_valid_pos_b: Optional[np.ndarray] = None
        self._last_valid_rot_b: Optional[np.ndarray] = None
        self._last_valid_toff: Optional[np.ndarray] = None

        self._degraded_l1 = False
        self._l1_recover_since: Optional[float] = None
        self._degraded_l2 = False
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
            remove_hip_yaw=bool(rcfg.get("remove_hip_yaw", True)),
            filter_enabled=bool(rcfg.get("filter_enabled", True)),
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
            cpu_affinity=tcfg.get("cpu_affinity"),
        )

    def _read_robot_imu(self) -> Tuple[np.ndarray, np.ndarray]:
        """Read Tiangong 3 pelvis quaternion (wxyz) and body-frame angular velocity (xyz).

        Preference order matches SDK-A hardware contract (`prefer_imu_quat: true`):
          1. `sdk_a_pelvis_quat` (explicitly mounted pelvis quat when provided by harness)
          2. `sdk_a_imu_quat` (direct unit quaternion from `/imu/status` `msg.orientation`,
             immune to Euler gimbal lock during deep crouch / kneel)
          3. `get_robot_quat()` (Euler fallback when quaternion field is absent)
        """
        d = self.robot_data_
        if hasattr(d, "sdk_a_pelvis_quat"):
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

    def can_enter_from(self, current_state: FSMStateName, _flag: Any = None) -> bool:
        if self.require_fix_entry and current_state != FSMStateName.FIX:
            self.last_block_reason = f"ScaleBFM requires entering from FIX (standing), not {current_state.name}"
            return False
        if not self._teleop_started:
            self.teleop.start()
            self._teleop_started = True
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

        self.root_quat_buf[:] = robot_q[None, None, :]
        self.base_ang_vel_buf[:] = robot_gyro[None, None, :]
        self.dof_pos_buf[:] = init_pose.astype(np.float32)[None, None, :]
        self.dof_vel_buf[:] = qv[None, None, :]
        self.actions_buf.fill(0.0)

        self.unclamped_target = init_pose.copy()
        self._filtered_target = init_pose.copy()
        self.output_raw.fill(0.0)
        self.target = init_pose.astype(np.float32)
        self.robot_data_.joint_kp_s_[:] = self.kp
        self.robot_data_.joint_kd_s_[:] = self.kd

        self._degraded_l1 = False
        self._l1_recover_since = None
        self._degraded_l2 = False
        self.active_mode = self.requested_mode
        self._force_fallback_state = None
        self._last_ref_pelvis_z = 1.0
        self._last_valid_pos_b = None
        self._last_valid_rot_b = None
        self._last_valid_toff = None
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

    def _update_mode_and_safety(
        self, now_mono: float, robot_q: np.ndarray
    ) -> Tuple[Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]], Dict[str, Any]]:
        """Evaluate L1/L2/L3 safety state and return (pos_b, rot_b, toff) for GPU inference."""
        # Edge-triggered PICO controller buttons
        btns = self.teleop.consume_button_events()
        if btns.get("estop"):
            self._force_fallback_state = FSMStateName.STOP
            return None, {"event": "pico_estop"}
        if btns.get("calibrate"):
            self._calibrate_alignment(robot_q)

        latest_for_tilt = self.teleop.latest_frame()
        if latest_for_tilt is not None and np.isfinite(latest_for_tilt.body_pos_w[0, 2]):
            self._last_ref_pelvis_z = float(latest_for_tilt.body_pos_w[0, 2])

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

        h = self.teleop.health(now_mono=now_mono)

        # L3: Prolonged disconnect -> safe fallback to FIX
        if h.frame_age_s > self.l3_disconnect_timeout_s:
            self._force_fallback_state = FSMStateName.FIX
            return None, {"event": f"l3_disconnect:{h.frame_age_s:.2f}s"}

        # L2: Short stream drop (>300ms) -> freeze last valid target safely
        if not h.connected or h.frame_age_s > self.l2_freeze_timeout_s:
            self._degraded_l2 = True
            if self._last_valid_pos_b is not None and self._last_valid_rot_b is not None and self._last_valid_toff is not None:
                # Hold stationary pose (repeat frame 0 across all 6 future slots so velocity target -> 0)
                frozen_pos = np.repeat(self._last_valid_pos_b[:, 0:1, :, :], len(self.future_idx), axis=1)
                frozen_rot = np.repeat(self._last_valid_rot_b[:, 0:1, :, :], len(self.future_idx), axis=1)
                return (frozen_pos, frozen_rot, self._last_valid_toff), {"l2_frozen": True, "age_s": h.frame_age_s}
            return None, {"l2_waiting": True, "age_s": h.frame_age_s}

        self._degraded_l2 = False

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
            self._degraded_l1 = False
            self.active_mode = self.requested_mode

        q_res = self.teleop.query_causal_future(self.future_idx, self.policy_dt, now_mono=now_mono)
        if q_res is None:
            return None, {"event": "empty_buffer"}

        pos_w_k, quat_w_k, toff_k, _valid_mask, age_s = q_res
        # Align human world trajectory to robot calibrated heading + XY zero
        q_off = self._quat_offset[None, None, :]  # (1, 1, 4)
        pos_aligned = _quat_apply_wxyz(q_off, pos_w_k - self._pos_offset[None, None, :])
        quat_aligned = _quat_mul_wxyz(q_off, quat_w_k)

        # reference_forcing=True: anchor robot root_pos to current reference pelvis pos_aligned[0, 0]
        root_pos_ref = pos_aligned[0, 0] if self.reference_forcing else np.zeros(3, dtype=np.float32)
        q_robot_inv = _quat_conj_wxyz(robot_q)[None, None, :]
        t_pos_b = _quat_apply_wxyz(q_robot_inv, pos_aligned - root_pos_ref[None, None, :])[None].astype(np.float32)
        t_rot_b = _quat_mul_wxyz(q_robot_inv, quat_aligned)[None].astype(np.float32)
        toff_b = toff_k[None].astype(np.float32)

        self._last_valid_pos_b = t_pos_b
        self._last_valid_rot_b = t_rot_b
        self._last_valid_toff = toff_b
        return (t_pos_b, t_rot_b, toff_b), {
            "age_s": age_s,
            "tilt_deg": tilt_deg,
            "effective_tilt_limit_deg": eff_tilt_limit,
            "ref_pelvis_z": self._last_ref_pelvis_z,
            "retarget_ms": h.retarget_ms,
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

        # Hardware-safe torque clamping (enforces 91 Nm waist / 55 Nm ankle limits!)
        if self.torque_limit_enabled:
            exec_q_d, _, tau_raw, tau_clip, clipped_mask = clamp_pd_target_by_torque(
                q_d=desired_target,
                q_a=d.q_a_s_[6:],
                q_dot_a=d.q_dot_a_s_[6:],
                kp=self.kp,
                kd=self.kd,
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
        d.joint_kp_s_[:] = self.kp
        d.joint_kd_s_[:] = self.kd
        self.target = np.asarray(exec_q_d, dtype=np.float32)

    def on_exit(self) -> None:
        pass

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
        }.get(getattr(flag, "fsm_state_command", ""), FSMStateName.SCALEBFM)
