#!/usr/bin/env python3
"""Unit tests for dynamic SDK-A ONNX reference length detection and Standard T-pose FIX config."""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

import numpy as np
import onnx
import yaml
from onnx import TensorProto, helper

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk"))

from common.state_terminal import parse_terminal_command
from policy.sdk_a_to.fsm_sdk_a import FSMStateSDKA, detect_onnx_num_ref_frames


class _DummySDKA(FSMStateSDKA):
    def __init__(self, num_ref_frames: int, meta: dict | None = None) -> None:
        self.num_ref_frames = num_ref_frames
        self.meta = meta or {}
        self.settings = {"ref_start": 184, "ref_end": 184}
        self._default_ref_stand = min(184, num_ref_frames - 1)
        self.ref_name = "STAND"
        self.counter = 0


def main() -> None:
    # 1. Detect reference length on bundled ONNX (matches manifest num_ref_frames)
    onnx_path = ROOT / "sdk/policy/sdk_a_to/policy.onnx"
    meta = json.loads((ROOT / "sdk/policy/sdk_a_to/manifest.json").read_text())
    expected_frames = int(meta.get("num_ref_frames", 6574))
    assert detect_onnx_num_ref_frames(onnx_path, meta) == expected_frames

    # 2. Detect reference length on a 7074-frame stand_prefix ONNX
    with tempfile.TemporaryDirectory() as td:
        p7074 = Path(td) / "policy_7074.onnx"
        init = helper.make_tensor("reference_q", TensorProto.FLOAT, [7074, 29], [0.0] * (7074 * 29))
        onnx.save(helper.make_model(helper.make_graph([], "g", [], [], initializer=[init])), str(p7074))
        assert detect_onnx_num_ref_frames(p7074, {}) == 7074
        assert detect_onnx_num_ref_frames(Path(td) / "missing.onnx", {"reference_prefix": {"total_frames": 7074}}) == 7074

    # 3. Dynamic presets and range checks (6574 vs 7074)
    d6574 = _DummySDKA(6574)
    assert d6574.ref_presets() == {"STAND": (184, 184, "STAND"), "DANCE": (250, 430, "DANCE"), "FULL": (0, 6573, "FULL")}
    d6574.set_reference_preset("FULL")
    assert (d6574.settings["ref_start"], d6574.settings["ref_end"]) == (0, 6573)
    try:
        d6574.set_reference_window(0, 6574)
        raise AssertionError("Expected ValueError for frame 6574 on 6574-frame ONNX")
    except ValueError:
        pass

    d7074 = _DummySDKA(7074)
    assert d7074.ref_presets() == {"STAND": (184, 184, "STAND"), "DANCE": (750, 930, "DANCE"), "FULL": (0, 7073, "FULL")}
    d7074.set_reference_preset("FULL")
    assert (d7074.settings["ref_start"], d7074.settings["ref_end"]) == (0, 7073)
    d7074.set_reference_window(6574, 7073, "TAIL")
    assert (d7074.settings["ref_start"], d7074.settings["ref_end"]) == (6574, 7073)
    try:
        d7074.set_reference_window(0, 7074)
        raise AssertionError("Expected ValueError for frame 7074 on 7074-frame ONNX")
    except ValueError:
        pass

    assert parse_terminal_command("REF 6574 7073") == ("terminal_ref", (6574, 7073, "6574..7073"))

    # 4. FIX Standard T-pose symmetry & hardware joint-limit margin check
    fix_cfg = json.loads((ROOT / "sdk/policy/fix/config.json").read_text())
    q = np.asarray(fix_cfg["target"], dtype=np.float64)
    assert q.shape == (29,) and np.isfinite(q).all()
    assert float(fix_cfg["duration_s"]) >= 2.0
    # Left/right symmetry checks
    assert np.isclose(q[0], q[6]) and np.isclose(q[3], q[9]) and np.isclose(q[4], q[10])
    assert np.isclose(q[1], -q[7]) and np.isclose(q[2], -q[8]) and np.isclose(q[5], -q[11])
    assert np.isclose(q[15], q[22]) and np.isclose(q[16], -q[23]) and np.isclose(q[17], -q[24]) and np.isclose(q[18], q[25])
    # Natural arms-down standing pose (aligned with deploy.json offset / PASSIVE stow)
    assert np.isclose(abs(q[16]), 0.3, atol=1e-4) and np.isclose(q[18], -0.3, atol=1e-4)

    hw_cfg = yaml.safe_load((ROOT / "sdk/config/sdk_a_hardware.yaml").read_text())
    limits = hw_cfg["robot_interface"]["joint_limits"]
    assert len(limits) == 29
    for idx, (jname, lim) in enumerate(limits.items()):
        margin = min(q[idx] - float(lim["min"]), float(lim["max"]) - q[idx])
        assert margin > 0.25, f"Joint {idx} ({jname}) too close to hardware limit: {q[idx]} vs {lim}"

    print("PASS: dynamic ONNX reference length (6574/7074) and Standard T-pose FIX checks.")


if __name__ == "__main__":
    main()
