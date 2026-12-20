"""Unit tests for FSMStateScaleBFM low-pose adaptive tilt guard and manual tilt_guard_enabled toggle."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path
from typing import Optional, Sequence, Tuple

import numpy as np

SDK_ROOT = Path(__file__).resolve().parents[1]
if str(SDK_ROOT) not in sys.path:
    sys.path.insert(0, str(SDK_ROOT))

from common.robot_data import RobotData
from FSM.fsm_base import FSMStateName
from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM
from teleop.protocol import ReferencePoseFrame, TeleopHealth, TeleopSource


class _DummyBackend:
    active_backend = "dummy"
    last_infer_ms = 0.1

    def __init__(self, default_dof_pos: np.ndarray):
        self._default = default_dof_pos.astype(np.float32)

    def run(self, _feed):
        return self._default[None, :].copy(), np.zeros((1, 29), dtype=np.float32)


class _DummyTeleop(TeleopSource):
    def __init__(self, pelvis_z: float = 0.98):
        self.pelvis_z = pelvis_z

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass

    def latest_frame(self) -> Optional[ReferencePoseFrame]:
        pos = np.zeros((14, 3), dtype=np.float32)
        pos[:, 2] = self.pelvis_z
        quat = np.zeros((14, 4), dtype=np.float32)
        quat[:, 0] = 1.0
        return ReferencePoseFrame(
            t_mono=time.monotonic(),
            body_pos_w=pos,
            body_quat_wxyz=quat,
            valid_mask=np.ones(14, dtype=bool),
            source_name="dummy",
        )

    def query_causal_future(
        self,
        future_idx: Sequence[int],
        policy_dt: float,
        now_mono: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        k = len(future_idx)
        pos = np.zeros((k, 14, 3), dtype=np.float32)
        pos[:, :, 2] = self.pelvis_z
        quat = np.zeros((k, 14, 4), dtype=np.float32)
        quat[:, :, 0] = 1.0
        toff = np.array([[i * policy_dt] for i in future_idx], dtype=np.float32)
        return pos, quat, toff, np.ones(14, dtype=bool), 0.005

    def health(self, now_mono: Optional[float] = None) -> TeleopHealth:
        return TeleopHealth(
            connected=True,
            frame_age_s=0.005,
            buffer_span_s=0.25,
            pelvis_valid=True,
            hands_valid=True,
            ankles_valid=True,
            total_frames=50,
            source_name="dummy",
        )


def _pitch_quat_wxyz(deg: float) -> np.ndarray:
    h = 0.5 * math.radians(deg)
    return np.array([math.cos(h), 0.0, math.sin(h), 0.0], dtype=np.float32)


def _make_fsm(pelvis_z: float = 0.98) -> Tuple[FSMStateScaleBFM, _DummyTeleop, RobotData]:
    rd = RobotData()
    rd.control_dt_ = 0.02
    rd.config_file_ = str(SDK_ROOT / "config" / "scalebfm_sim.yaml")
    teleop = _DummyTeleop(pelvis_z=pelvis_z)
    deploy_json = SDK_ROOT / "policy" / "scalebfm" / "deploy.json"
    backend = _DummyBackend(np.zeros(29, dtype=np.float32))
    fsm = FSMStateScaleBFM(rd, teleop_source=teleop, backend=backend, deploy_json_path=deploy_json)
    fsm.on_enter()
    return fsm, teleop, rd


def test_adaptive_tilt_limit_curve() -> None:
    fsm, _, _ = _make_fsm()
    fsm.max_run_tilt_deg = 35.0
    fsm.max_low_pose_tilt_deg = 85.0
    fsm.low_pose_pelvis_z_m = 0.65
    fsm.low_pose_blend_span_m = 0.15

    assert math.isclose(fsm.effective_run_tilt_limit_deg(0.98), 35.0, abs_tol=1e-6)
    assert math.isclose(fsm.effective_run_tilt_limit_deg(0.80), 35.0, abs_tol=1e-6)
    assert math.isclose(fsm.effective_run_tilt_limit_deg(0.725), 60.0, abs_tol=1e-6)
    assert math.isclose(fsm.effective_run_tilt_limit_deg(0.65), 85.0, abs_tol=1e-6)
    assert math.isclose(fsm.effective_run_tilt_limit_deg(0.45), 85.0, abs_tol=1e-6)


def test_upright_tilt_triggers_stop_while_kneel_allows_70deg() -> None:
    fsm, teleop, rd = _make_fsm(pelvis_z=0.98)
    fsm.max_run_tilt_deg = 45.0
    fsm.max_low_pose_tilt_deg = 85.0

    # Standing (z=0.98m) + 55 deg pitch -> MUST trigger STOP
    rd.sdk_a_pelvis_quat = _pitch_quat_wxyz(55.0)
    fsm.run(rd.control_flag)
    assert fsm._force_fallback_state == FSMStateName.STOP
    assert "tilt_exceeded" in str(fsm.last_telemetry.get("event", ""))

    # Re-enter and command double-knee kneel (z=0.48m) + 70.1 deg pitch -> MUST stay active!
    teleop.pelvis_z = 0.48
    rd.sdk_a_pelvis_quat = _pitch_quat_wxyz(0.0)
    fsm.on_enter()
    rd.sdk_a_pelvis_quat = _pitch_quat_wxyz(70.1)
    fsm.run(rd.control_flag)
    assert fsm._force_fallback_state is None
    assert math.isclose(fsm.last_telemetry["effective_tilt_limit_deg"], 85.0, abs_tol=1e-5)

    # Even in kneel, extreme >85 deg rollover still triggers STOP
    rd.sdk_a_pelvis_quat = _pitch_quat_wxyz(87.0)
    fsm.run(rd.control_flag)
    assert fsm._force_fallback_state == FSMStateName.STOP


def test_tilt_guard_can_be_disabled_explicitly() -> None:
    fsm, _, rd = _make_fsm(pelvis_z=0.98)
    fsm.tilt_guard_enabled = False
    rd.sdk_a_pelvis_quat = _pitch_quat_wxyz(78.0)
    fsm.run(rd.control_flag)
    assert fsm._force_fallback_state is None
    assert fsm.last_telemetry["effective_tilt_limit_deg"] is None


if __name__ == "__main__":
    test_adaptive_tilt_limit_curve()
    test_upright_tilt_triggers_stop_while_kneel_allows_70deg()
    test_tilt_guard_can_be_disabled_explicitly()
    print("ALL 3 ADAPTIVE TILT GUARD TESTS PASSED!")
