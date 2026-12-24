"""Canonical teleoperation data contracts for ScaleBFM on Tiangong 3 (29-DOF)."""

from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, Sequence, Tuple

import numpy as np

# Exact 14-body tracking order matching MLAB4_Fast ScaleBFM and Xmimic_sdk3 deploy.json.
TIANGONG3_14_BODY_NAMES: Tuple[str, ...] = (
    "pelvis",
    "hip_roll_l_link",
    "knee_pitch_l_link",
    "ankle_roll_l_link",
    "hip_roll_r_link",
    "knee_pitch_r_link",
    "ankle_roll_r_link",
    "waist_pitch_link",
    "shoulder_roll_l_link",
    "elbow_pitch_l_link",
    "wrist_roll_l_link",
    "shoulder_roll_r_link",
    "elbow_pitch_r_link",
    "wrist_roll_r_link",
)

IDX_PELVIS = 0
IDX_ANKLE_L = 3
IDX_ANKLE_R = 6
IDX_WAIST = 7
IDX_WRIST_L = 10
IDX_WRIST_R = 13

# ScaleBFM control modes (index = ONNX control_mode tensor value).
# Note: Slot 4 ("VR-5") is intentionally disabled in runtime & future training;
# slot 4 is kept in this table strictly to preserve ONNX index alignment for modes 5..7.
BFM_MODE_NAMES: Tuple[str, ...] = (
    "Pelvis-1",
    "UMI-2",
    "VR-3",
    "UMI-4",
    "VR-5 (disabled)",
    "UpperBody-6",
    "UpperBody-Mobile-7",
    "WholeBody-14",
)

BFM_DISABLED_MODES = frozenset({4})
BFM_ENABLED_MODES: Tuple[int, ...] = tuple(
    i for i in range(len(BFM_MODE_NAMES)) if i not in BFM_DISABLED_MODES
)

BFM_MODE_LINKS: Tuple[Tuple[int, ...], ...] = (
    (0,),                                           # 0: Pelvis-1
    (10, 13),                                       # 1: UMI-2 (2 wrists)
    (0, 10, 13),                                    # 2: VR-3 (pelvis + 2 wrists)
    (3, 6, 10, 13),                                 # 3: UMI-4 (2 wrists + 2 ankles)
    (0, 3, 6, 10, 13),                              # 4: VR-5 (disabled; reserved slot)
    (8, 9, 10, 11, 12, 13),                         # 5: UpperBody-6
    (0, 8, 9, 10, 11, 12, 13),                      # 6: UpperBody-Mobile-7
    tuple(range(14)),                               # 7: WholeBody-14
)

# Modes that depend on PICO ankle Motion Trackers (eligible for L1 fallback -> VR-3).
BFM_MODE_ANKLE_REQUIRED = frozenset({3, 7})


@dataclass(frozen=True)
class ReferencePoseFrame:
    """Single timestamped 14-link robot-frame reference pose in world Z-up coordinates."""

    t_mono: float
    body_pos_w: np.ndarray        # (14, 3) float32 meters
    body_quat_wxyz: np.ndarray    # (14, 4) float32 unit quaternions (w, x, y, z)
    valid_mask: np.ndarray        # (14,) bool per-link validity
    source_name: str = "unknown"
    buttons: dict = field(default_factory=dict)


@dataclass(frozen=True)
class TeleopHealth:
    """Runtime liveness and per-tracker quality snapshot for FSM safety guards."""

    connected: bool
    frame_age_s: float
    buffer_span_s: float
    pelvis_valid: bool
    hands_valid: bool
    ankles_valid: bool
    total_frames: int
    dropped_frames: int = 0
    retarget_ms: float = 0.0
    source_name: str = "unknown"


class Retargeter(ABC):
    """Pluggable CPU retargeting stage mapping raw human poses to Tiangong 3 14-link poses."""

    @abstractmethod
    def calibrate_standing(
        self,
        human_pos: np.ndarray,
        human_quat_wxyz: np.ndarray,
        valid_mask: np.ndarray,
    ) -> None:
        """Optional standing-pose calibration (e.g., auto height scale / link offsets)."""

    @abstractmethod
    def retarget(
        self,
        human_pos: np.ndarray,
        human_quat_wxyz: np.ndarray,
        valid_mask: np.ndarray,
        t_mono: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return (body_pos_w_14x3, body_quat_wxyz_14x4, valid_mask_14)."""


class TeleopSource(ABC):
    """Abstract asynchronous teleop stream feeding a causal PoseRingBuffer."""

    @abstractmethod
    def start(self) -> None:
        """Start background receiver / retarget worker threads."""

    @abstractmethod
    def stop(self) -> None:
        """Cleanly stop worker threads and release sockets / SDK handles."""

    @abstractmethod
    def latest_frame(self) -> Optional[ReferencePoseFrame]:
        """Return most recent ReferencePoseFrame or None if not yet streaming."""

    @abstractmethod
    def query_causal_future(
        self,
        future_idx: Sequence[int],
        policy_dt: float,
        now_mono: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        """Query K causal lookahead frames from the ring buffer.

        Returns:
            (pos_K_14_3, quat_wxyz_K_14_4, time_offsets_K_1_sec, valid_mask_14, frame_age_s)
            or None if buffer is empty.
        """

    @abstractmethod
    def health(self, now_mono: Optional[float] = None) -> TeleopHealth:
        """Return current connection, age, and per-tracker validity snapshot."""

    def consume_button_events(self) -> dict:
        """Optional edge-triggered PICO controller button events (e.g. calibrate, estop)."""
        return {}
