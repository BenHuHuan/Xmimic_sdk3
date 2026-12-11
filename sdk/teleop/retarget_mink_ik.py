"""Tier-B Optional Kinematic IK Retargeter (Mink + MuJoCo FK) for WholeBody-14.

Strictly decoupled: if `mink` or `mujoco` is not installed, `is_available()` returns False
and callers gracefully fall back to `DirectSE3Retargeter` (Tier A, <0.15 ms) with zero
import errors.

When enabled in an asynchronous CPU worker thread (e.g. Thor CPU core 3 @ 50-72 Hz),
solves warm-started QP IK (`max_iter=4`) against the Tiangong 3 MJCF and runs
`mujoco.mj_kinematics` to output kinematically consistent 14-link robot poses.
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np

from .protocol import TIANGONG3_14_BODY_NAMES, Retargeter
from .retarget_direct_se3 import DirectSE3Retargeter

try:
    import mink  # type: ignore[import-not-found]
    import mujoco  # type: ignore[import-not-found]
    _MINK_AVAILABLE = True
except Exception:
    mink = None  # type: ignore[assignment]
    mujoco = None  # type: ignore[assignment]
    _MINK_AVAILABLE = False


def is_mink_ik_available() -> bool:
    return bool(_MINK_AVAILABLE)


class MinkIKRetargeter(Retargeter):
    """Warm-started Mink QP IK + MuJoCo FK retargeter -> exact Tiangong 3 14-link poses."""

    # Higher weights on pelvis + end-effectors (wrists, ankles); moderate on intermediate links
    DEFAULT_WEIGHTS: Dict[str, Tuple[float, float]] = {
        "pelvis": (10.0, 5.0),
        "hip_roll_l_link": (1.0, 0.5),
        "knee_pitch_l_link": (2.0, 0.5),
        "ankle_roll_l_link": (12.0, 4.0),
        "hip_roll_r_link": (1.0, 0.5),
        "knee_pitch_r_link": (2.0, 0.5),
        "ankle_roll_r_link": (12.0, 4.0),
        "waist_pitch_link": (4.0, 3.0),
        "shoulder_roll_l_link": (2.0, 1.0),
        "elbow_pitch_l_link": (3.0, 1.0),
        "wrist_roll_l_link": (10.0, 4.0),
        "shoulder_roll_r_link": (2.0, 1.0),
        "elbow_pitch_r_link": (3.0, 1.0),
        "wrist_roll_r_link": (10.0, 4.0),
    }

    def __init__(
        self,
        xml_path: Path | str,
        *,
        pre_retargeter: Optional[DirectSE3Retargeter] = None,
        max_iter: int = 4,
        dt: float = 0.02,
        damping: float = 0.5,
        solver: str = "daqp",
    ):
        if not _MINK_AVAILABLE:
            raise RuntimeError(
                "MinkIKRetargeter requires optional packages `mink` and `mujoco`. "
                "Use `DirectSE3Retargeter` (retarget_mode='direct_se3') instead."
            )
        self.xml_path = Path(xml_path)
        self.pre = pre_retargeter or DirectSE3Retargeter()
        self.max_iter = int(max_iter)
        self.dt = float(dt)
        self.damping = float(damping)
        self.solver = str(solver)

        self.model = mujoco.MjModel.from_xml_path(str(self.xml_path))
        self.configuration = mink.Configuration(self.model)
        self.limits = [mink.ConfigurationLimit(self.model)]
        self._body_ids = [
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, name)
            for name in TIANGONG3_14_BODY_NAMES
        ]
        self._tasks = []
        for bname in TIANGONG3_14_BODY_NAMES:
            pw, rw = self.DEFAULT_WEIGHTS[bname]
            self._tasks.append(
                mink.FrameTask(
                    frame_name=bname,
                    frame_type="body",
                    position_cost=pw,
                    orientation_cost=rw,
                    lm_damping=1.0,
                )
            )
        self._base_costs = [self.DEFAULT_WEIGHTS[n] for n in TIANGONG3_14_BODY_NAMES]

    def calibrate_standing(
        self,
        human_pos: np.ndarray,
        human_quat_wxyz: np.ndarray,
        valid_mask: np.ndarray,
    ) -> None:
        self.pre.calibrate_standing(human_pos, human_quat_wxyz, valid_mask)
        self.configuration.update_from_keyframe("stand") if self.model.nkey > 0 else self.configuration.update()

    def retarget(
        self,
        human_pos: np.ndarray,
        human_quat_wxyz: np.ndarray,
        valid_mask: np.ndarray,
        t_mono: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        pos_scaled, quat_scaled, valid = self.pre.retarget(
            human_pos, human_quat_wxyz, valid_mask, t_mono
        )
        for i, task in enumerate(self._tasks):
            pw, rw = self._base_costs[i]
            if bool(valid[i]):
                task.set_position_cost(pw)
                task.set_orientation_cost(rw)
                se3 = mink.SE3.from_rotation_and_translation(
                    mink.SO3(wxyz=quat_scaled[i].astype(np.float64)),
                    pos_scaled[i].astype(np.float64),
                )
                task.set_target(se3)
            else:
                task.set_position_cost(0.0)
                task.set_orientation_cost(0.0)

        for _ in range(self.max_iter):
            vel = mink.solve_ik(
                self.configuration,
                self._tasks,
                self.dt,
                self.solver,
                damping=self.damping,
                limits=self.limits,
            )
            self.configuration.integrate_inplace(vel, self.dt)

        data = self.configuration.data
        mujoco.mj_kinematics(self.model, data)
        out_pos = np.stack([data.xpos[bid] for bid in self._body_ids], axis=0).astype(np.float32)
        out_quat = np.stack([data.xquat[bid] for bid in self._body_ids], axis=0).astype(np.float32)
        return out_pos, out_quat, valid
