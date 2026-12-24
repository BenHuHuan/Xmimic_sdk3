"""Smooth stow-then-passive FSM state for hardware-safe arm release.

Stage 1 (STOW): raised-cosine position interpolation from latched q_a to the
neutral rest pose (default: deploy.json['offset']) while holding active PD gains
and torque limits, preventing raised arms (e.g. SDK-A T-pose) from slamming
into the legs.

Stage 2 (FADE): raised-cosine gain ramp from active kp/kd to kp=0 and
kd=kd_end_scale*kd (or kd=0 on graceful process shutdown).

Stage 3 (PASSIVE): hold passive damping until another FSM transition is ordered.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import yaml

from FSM.fsm_base import FSMState, FSMStateName
from common.joystick import ControlFlag
from common.robot_data import RobotData


def _cosine_ease(u: float) -> float:
    u_clamped = 0.0 if u <= 0.0 else (1.0 if u >= 1.0 else u)
    return 0.5 * (1.0 - math.cos(math.pi * u_clamped))


class FSMStatePassive(FSMState):
    """Two-stage raised-cosine stow -> gain-fade passive state."""

    _BFM_MAX_JOINT_VEL_RAD_S = 0.60
    _BFM_MAX_STOW_DURATION_S = 5.0
    _BFM_QD_CLAMP_RAD = 0.60
    _MAX_HANDOFF_KP = 500.0
    _MAX_HANDOFF_KD = 50.0

    def __init__(self, robot_data: RobotData):
        super().__init__(robot_data)
        self.current_state_name = FSMStateName.PASSIVE
        self.motor_num_ = 29

        deploy_path = Path(__file__).resolve().parents[1] / "sdk_a_to" / "deploy.json"
        contract = json.loads(deploy_path.read_text())
        self.default_target_ = np.asarray(contract["offset"], dtype=np.float64)
        self.default_kp_ = np.asarray(contract["kp"], dtype=np.float64)
        self.default_kd_ = np.asarray(contract["kd"], dtype=np.float64)

        cfg_path = getattr(robot_data, "config_file_", "") or ""
        cfg = yaml.safe_load(Path(cfg_path).read_text()) if (cfg_path and Path(cfg_path).is_file()) else {}
        pcfg = dict(cfg.get("passive") or {})

        self.stow_duration_s = float(pcfg.get("stow_duration_s", 2.5))
        self.fade_duration_s = float(pcfg.get("fade_duration_s", 1.2))
        self.kd_end_scale = float(pcfg.get("kd_end_scale", 0.35))
        self.target_ = np.asarray(pcfg.get("stow_target", self.default_target_), dtype=np.float64).copy()

        if (
            not math.isfinite(self.stow_duration_s)
            or self.stow_duration_s < 0.0
            or not math.isfinite(self.fade_duration_s)
            or self.fade_duration_s < 0.0
            or not math.isfinite(self.kd_end_scale)
            or not (0.0 <= self.kd_end_scale <= 1.0)
            or self.target_.shape != (self.motor_num_,)
            or not np.isfinite(self.target_).all()
        ):
            raise ValueError("Invalid passive state configuration")

        self.start_q_ = self.target_.copy()
        self.start_kp_ = self.default_kp_.copy()
        self.start_kd_ = self.default_kd_.copy()
        self.fade_start_kp_ = self.default_kp_.copy()
        self.fade_start_kd_ = self.default_kd_.copy()
        self._effective_stow_duration_s = self.stow_duration_s
        self._prev_state = None
        self.elapsed_s_ = 0.0
        self.stage = "PASSIVE"
        self.is_complete = False
        self.zero_damping_active = False
        self._zero_damping_override = False
        self._last_printed_stage = None

    def prepare_transition(self, prev_state: FSMStateName, flag: ControlFlag | None = None):
        self._prev_state = prev_state

    def request_zero_damping_exit(self):
        """Force Stage 2/3 to fade kd all the way to zero for clean process exit."""
        self._zero_damping_override = True
        if self.stage == "PASSIVE" and not self.zero_damping_active:
            # Re-enter a quick gain fade from current passive kd down to zero.
            self.fade_start_kp_ = np.zeros(self.motor_num_, dtype=np.float64)
            self.fade_start_kd_ = self.robot_data_.joint_kd_s_[: self.motor_num_].copy()
            self.elapsed_s_ = self._effective_stow_duration_s
            self.stage = "FADE"
            self.is_complete = False
            self._last_printed_stage = None

    @property
    def _effective_kd_end_scale(self) -> float:
        return 0.0 if self._zero_damping_override else self.kd_end_scale

    @property
    def total_duration_s(self) -> float:
        return self._effective_stow_duration_s + self.fade_duration_s

    def on_enter(self):
        qa = np.asarray(self.robot_data_.q_a_s_[-self.motor_num_ :], dtype=np.float64)
        qd = np.asarray(self.robot_data_.q_d_s_[-self.motor_num_ :], dtype=np.float64)
        has_qa = bool(np.isfinite(qa).all() and np.any(qa))
        has_qd = bool(np.isfinite(qd).all() and np.any(qd))

        from_active_policy = self._prev_state in (FSMStateName.SCALEBFM, FSMStateName.SDK_A)
        if from_active_policy and has_qd:
            # Torque-continuous handoff from active policy (SCALEBFM or SDK-A): start stow from
            # last commanded q_d (safety-clamped near measured q_a) so legs/arms do not buckle on tick 0.
            if has_qa:
                self.start_q_ = np.clip(qd, qa - self._BFM_QD_CLAMP_RAD, qa + self._BFM_QD_CLAMP_RAD).copy()
            else:
                self.start_q_ = qd.copy()
        else:
            self.start_q_ = (qa if has_qa else qd).copy()

        # Preserve actual previous state's positive gains (including SCALEBFM ankle kp=55/38
        # and waist kd=12/14) without abruptly clipping them down on tick 0; Stage 1 smoothly
        # interpolates gains from start_kp_/kd_ -> default_kp_/kd_ alongside posture stow.
        prev_kp = np.asarray(self.robot_data_.joint_kp_s_[: self.motor_num_], dtype=np.float64)
        prev_kd = np.asarray(self.robot_data_.joint_kd_s_[: self.motor_num_], dtype=np.float64)
        kp_hi = np.maximum(self.default_kp_, self._MAX_HANDOFF_KP)
        kd_hi = np.maximum(self.default_kd_, self._MAX_HANDOFF_KD)
        self.start_kp_ = np.where(
            np.isfinite(prev_kp) & (prev_kp > 0.0),
            np.clip(prev_kp, 0.0, kp_hi),
            self.default_kp_,
        ).copy()
        self.start_kd_ = np.where(
            np.isfinite(prev_kd) & (prev_kd > 0.0),
            np.clip(prev_kd, 0.0, kd_hi),
            self.default_kd_,
        ).copy()

        max_err_rad = float(np.max(np.abs(self.target_ - self.start_q_)))
        if from_active_policy and self.stow_duration_s > 0.0:
            self._effective_stow_duration_s = min(
                self._BFM_MAX_STOW_DURATION_S,
                max(self.stow_duration_s, (0.5 * math.pi * max_err_rad) / self._BFM_MAX_JOINT_VEL_RAD_S),
            )
        else:
            self._effective_stow_duration_s = self.stow_duration_s

        # Stage 2 (FADE) starts from the exact gains present at the end of Stage 1 (STOW).
        self.fade_start_kp_ = (
            self.default_kp_.copy() if self._effective_stow_duration_s > 0.0 else self.start_kp_.copy()
        )
        self.fade_start_kd_ = (
            self.default_kd_.copy() if self._effective_stow_duration_s > 0.0 else self.start_kd_.copy()
        )

        self.elapsed_s_ = 0.0
        self.stage = (
            "STOW"
            if self._effective_stow_duration_s > 0.0
            else ("FADE" if self.fade_duration_s > 0.0 else "PASSIVE")
        )
        self.is_complete = self.stage == "PASSIVE"
        self.zero_damping_active = self.is_complete and (self._effective_kd_end_scale == 0.0)
        self._last_printed_stage = None
        max_err_deg = float(np.rad2deg(max_err_rad))
        if self._prev_state == FSMStateName.SCALEBFM:
            src_tag = "SCALEBFM -> PASSIVE (torque-continuous)"
        elif self._prev_state == FSMStateName.SDK_A:
            src_tag = "SDK-A -> PASSIVE (torque-continuous)"
        else:
            src_tag = "soft-release"
        print(
            f"[PASSIVE] Enter {src_tag}: stow={self._effective_stow_duration_s:.2f}s "
            f"(max delta={max_err_deg:.1f} deg) -> fade={self.fade_duration_s:.2f}s "
            f"(kd_end_scale={self._effective_kd_end_scale:.2f})",
            flush=True,
        )

    def run(self, flag: ControlFlag):
        if self.robot_data_ is None:
            return
        dt = float(self.robot_data_.control_dt_ or 0.02)
        kd_scale_end = self._effective_kd_end_scale
        kd_end = self.default_kd_ * kd_scale_end

        if self.elapsed_s_ < self._effective_stow_duration_s:
            self.stage = "STOW"
            u = _cosine_ease(self.elapsed_s_ / max(self._effective_stow_duration_s, 1e-9))
            q_cmd = (1.0 - u) * self.start_q_ + u * self.target_
            kp_cmd = (1.0 - u) * self.start_kp_ + u * self.default_kp_
            kd_cmd = (1.0 - u) * self.start_kd_ + u * self.default_kd_
            self.is_complete = False
            self.zero_damping_active = False
        elif self.elapsed_s_ < self.total_duration_s:
            self.stage = "FADE"
            u = _cosine_ease((self.elapsed_s_ - self._effective_stow_duration_s) / max(self.fade_duration_s, 1e-9))
            q_cmd = self.target_
            kp_cmd = (1.0 - u) * self.fade_start_kp_
            kd_cmd = (1.0 - u) * self.fade_start_kd_ + u * kd_end
            self.is_complete = False
            self.zero_damping_active = False
        else:
            self.stage = "PASSIVE"
            q_cmd = self.target_
            kp_cmd = np.zeros(self.motor_num_, dtype=np.float64)
            kd_cmd = kd_end
            self.is_complete = True
            self.zero_damping_active = kd_scale_end == 0.0

        if self.stage != self._last_printed_stage:
            if self.stage == "FADE":
                print("[PASSIVE] Stage 2/2: fading gains to passive...", flush=True)
            elif self.stage == "PASSIVE":
                mode_desc = "zero damping (kp=0, kd=0)" if self.zero_damping_active else f"soft damping (kp=0, kd*{kd_scale_end:.2f})"
                print(f"[PASSIVE] Passive active: {mode_desc}", flush=True)
            self._last_printed_stage = self.stage

        self.robot_data_.q_d_s_[-self.motor_num_ :] = q_cmd
        self.robot_data_.q_dot_d_s_[-self.motor_num_ :] = 0.0
        self.robot_data_.tau_d_s_[-self.motor_num_ :] = 0.0
        self.robot_data_.joint_kp_s_[: self.motor_num_] = kp_cmd
        self.robot_data_.joint_kd_s_[: self.motor_num_] = kd_cmd
        self.elapsed_s_ += dt

    def on_exit(self):
        self._prev_state = None
        self._zero_damping_override = False
        self.is_complete = False
        self.zero_damping_active = False
        print("[PASSIVE] Exit passive state", flush=True)

    def check_transition(self, flag: ControlFlag) -> FSMStateName:
        return {
            "gotoSTOP": FSMStateName.STOP,
            "gotoZERO": FSMStateName.ZERO,
            "gotoFIX": FSMStateName.FIX,
            "gotoSDK_A": FSMStateName.SDK_A,
            "gotoMULTIAMP": FSMStateName.MULTIAMP,
            "gotoDEXAMP": FSMStateName.DEXAMP,
            "gotoSCALEBFM": FSMStateName.SCALEBFM,
            "gotoPASSIVE": FSMStateName.PASSIVE,
        }.get(flag.fsm_state_command)
