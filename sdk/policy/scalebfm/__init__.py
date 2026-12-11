"""Parallel ScaleBFM policy subsystem for Xmimic_sdk3 (Tiangong 3 29-DOF)."""

from __future__ import annotations

from typing import Any

from .backend import (
    PLATFORM_PROFILES,
    ComputePlatformProfile,
    ScaleBfmInferenceBackend,
    build_thor_trtexec_command,
    build_trt_engine_python,
    build_trtexec_command,
    detect_compute_platform,
)


def __getattr__(name: str) -> Any:
    """Lazy-load FSMStateScaleBFM so standalone engine build/benchmark tools need zero ROS 2."""
    if name == "FSMStateScaleBFM":
        from .fsm_scalebfm import FSMStateScaleBFM

        return FSMStateScaleBFM
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [
    "ComputePlatformProfile",
    "FSMStateScaleBFM",
    "PLATFORM_PROFILES",
    "ScaleBfmInferenceBackend",
    "build_thor_trtexec_command",
    "build_trt_engine_python",
    "build_trtexec_command",
    "detect_compute_platform",
]
