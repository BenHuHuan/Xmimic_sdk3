#!/usr/bin/env python3
"""Regression tests for confirmed hardware-safety, telemetry, TUI, HTTP, and diagnose bugs.

Covers:
  1. Native C++ `sptlib_python` NaN/Inf input rejection & finite-output guard (`parallel_ankle.py`)
  2. Strict RFC-8259 finite JSON metrics & NaN-safe TUI replay on sparse/all-NaN logs (`telemetry_dataset.py`)
  3. Zero horizontal/vertical overflow on standard 80x24 SSH/tmux terminals (`telemetry_tui.py`)
  4. URL-encoded `/api/runs/<name>` download + path-traversal blocking + finite `?hz=` (`telemetry_dashboard.py`)
  5. Consistent `.venv-mj4` discovery in `diagnose.py` matching `cli.py`
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
import warnings
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))


def test_parallel_ankle_native_nan_inf_guard() -> None:
    from common.parallel_ankle import create_parallel_ankle_solver

    for backend in ("auto", "python"):
        solver = create_parallel_ankle_solver(backend)
        # Valid pose must succeed cleanly
        q_ok = np.array([0.05, -0.05, 0.05, -0.05], dtype=np.float64)
        z = np.zeros(4, dtype=np.float64)
        assert solver.set_p_est(q_ok, z, z) is True
        assert solver.calcFK() is True
        ok, qs, qds, taus = solver.get_s_state()
        assert ok is True and np.isfinite(qs).all() and np.isfinite(qds).all() and np.isfinite(taus).all()

        # NaN and Inf inputs MUST be rejected on both FK and IK paths
        for bad_val in (np.nan, np.inf, -np.inf):
            bad = np.array([bad_val, 0.0, 0.0, 0.0], dtype=np.float64)
            assert solver.set_p_est(bad, z, z) is False, f"{backend}: set_p_est accepted {bad_val}"
            assert solver.calcFK() is False, f"{backend}: calcFK ran after invalid set_p_est"
            ok_s, _, _, _ = solver.get_s_state()
            assert ok_s is False, f"{backend}: get_s_state returned ok=True after invalid set_p_est"

            assert solver.set_s_des(bad, z, z) is False, f"{backend}: set_s_des accepted {bad_val}"
            assert solver.calc_joint_pos_ref() is False, f"{backend}: calc_joint_pos_ref ran after invalid set_s_des"
            assert solver.calc_joint_tor_des() is False, f"{backend}: calc_joint_tor_des ran after invalid set_s_des"
            ok_p, _, _, _ = solver.get_p_des()
            assert ok_p is False, f"{backend}: get_p_des returned ok=True after invalid set_s_des"

        # Recovery back to valid pose must succeed
        assert solver.set_p_est(q_ok, z, z) is True and solver.calcFK() is True
        assert solver.set_s_des(np.array([0.02, 0.0, 0.02, 0.0]), z, z) is True
        assert solver.calc_joint_pos_ref() is True and solver.calc_joint_tor_des() is True
        ok_p, qp, _, _ = solver.get_p_des()
        assert ok_p is True and np.isfinite(qp).all()

    # Quick latency check on guarded native backend
    s_auto = create_parallel_ankle_solver("auto")
    q_ok = np.array([0.05, -0.05, 0.05, -0.05], dtype=np.float64)
    z = np.zeros(4, dtype=np.float64)
    t0 = time.perf_counter()
    for _ in range(500):
        s_auto.set_p_est(q_ok, z, z)
        s_auto.calcFK()
        s_auto.get_s_state()
    avg_us = (time.perf_counter() - t0) * 1e6 / 500.0
    print(f"[PASS] test_parallel_ankle_native_nan_inf_guard (auto={getattr(s_auto, 'backend_name', 'unknown')}, avg={avg_us:.1f}us)")


def test_telemetry_dataset_strict_finite_json_and_nan_replay() -> None:
    from common.telemetry_dataset import load_telemetry_run
    from common.telemetry_tui import TelemetryTUIRenderer, vis_len

    with tempfile.TemporaryDirectory() as td:
        d_hil = Path(td) / "hil_nan"
        d_hil.mkdir()
        np.savez_compressed(
            d_hil / "hil_telemetry.npz",
            t_s=np.array([0.0]),
            q_obs_29=np.full((1, 29), np.nan, dtype=np.float32),
            q_des_29=np.full((1, 29), np.nan, dtype=np.float32),
            tau_cmd_29=np.full((1, 29), np.nan, dtype=np.float32),
            tilt_deg=np.array([np.nan], dtype=np.float32),
            policy_step_ms=np.array([np.nan], dtype=np.float32),
            ankle_us=np.array([np.nan], dtype=np.float32),
        )
        with warnings.catch_warnings(record=True) as wrec:
            warnings.simplefilter("always")
            m = load_telemetry_run(d_hil).research_metrics()
        assert len(wrec) == 0, f"Unexpected warnings on all-NaN HIL metrics: {[str(w.message) for w in wrec]}"
        # Strict RFC-8259 JSON forbids NaN/Infinity tokens
        json.dumps(m, allow_nan=False)

        d_sync = Path(td) / "synced_nan"
        d_sync.mkdir()
        np.savez_compressed(
            d_sync / "synced_telemetry.npz",
            t_rel_s=np.array([0.0, 0.02, 0.04]),
            motor_pos_rad=np.full((3, 31), np.nan, dtype=np.float32),
            motor_rpm=np.full((3, 31), np.nan, dtype=np.float32),
            motor_current_a=np.full((3, 31), np.nan, dtype=np.float32),
            motor_temp_c=np.full((3, 31), np.nan, dtype=np.float32),
            motor_mos_temp_c=np.full((3, 31), np.nan, dtype=np.float32),
            motor_error=np.zeros((3, 31), dtype=np.int32),
            imu_quat_wxyz=np.full((3, 4), np.nan, dtype=np.float32),
            imu_euler_rad=np.full((3, 3), np.nan, dtype=np.float32),
            imu_ang_vel_rad_s=np.full((3, 3), np.nan, dtype=np.float32),
            parallel_ankle_serial_rad=np.full((3, 4), np.nan, dtype=np.float32),
            odom_pos_xyz=np.full((3, 3), np.nan, dtype=np.float32),
        )
        ds = load_telemetry_run(d_sync)
        json.dumps(ds.research_metrics(), allow_nan=False)
        snap, hist, meta = ds.to_tui_state()
        json.dumps(hist, allow_nan=False)
        frame = TelemetryTUIRenderer().render(snap, hist, meta, width=80, height=24)
        assert len(frame.split("\n")) == 24
        assert max(vis_len(line) for line in frame.split("\n")) <= 80
    print("[PASS] test_telemetry_dataset_strict_finite_json_and_nan_replay")


def test_tui_standard_80x24_zero_overflow() -> None:
    from common.telemetry_tui import TelemetryTUIRenderer, vis_len

    tui = TelemetryTUIRenderer()
    snap = {
        "mode": "readonly",
        "elapsed_s": 12.4,
        "recorded_ticks": 620,
        "motor_count": 31,
        "motors": [
            {"id": i + 1, "name": f"joint_{i}", "group": "leg_l", "pos_rad": 0.1, "pos_deg": 5.7, "vel_rad_s": 0.2, "rpm": 1.9, "current_a": 1.1, "temp_c": 34.0, "mos_temp_c": 37.0, "error": 0}
            for i in range(31)
        ],
        "imu_status": {"euler_deg": [1.0, 2.0, -30.0], "tilt_deg": 2.2},
        "battery": {"master_power_pct": 70.0, "master_voltage_v": 48.0, "little_power_pct": 85.0},
        "power_keys": {"is_power_on": True, "is_estop": False, "is_remote_estop": False},
        "active_topics": {"/imu/status": {"hz": 500.0, "period_ms": 2.0, "age_ms": 1.1, "health": "ok", "count": 5000}},
    }
    hist = [{"t": i * 0.04, "tilt": 2.0, "roll": 1.0, "pitch": 1.7, "pos": [0.1] * 31, "rpm": [1.5] * 31, "curr": [1.0] * 31} for i in range(40)]
    meta = {"connected": True, "source": "http://192.168.41.1:8766", "hz": 5.0, "kbps": 3.2, "err": ""}

    for cols, rows in [(80, 24), (100, 32), (132, 38)]:
        for tab in (1, 2, 3, 4):
            tui.tab = tab
            for preset in range(4):
                tui.chart_idx = preset
                frame = tui.render(snap, hist, meta, width=cols, height=rows)
                lines = frame.split("\n")
                assert len(lines) == rows, f"row count mismatch at {cols}x{rows} tab={tab}"
                mw = max(vis_len(l) for l in lines)
                assert mw <= cols, f"horizontal overflow at {cols}x{rows} tab={tab} preset={preset}: {mw} > {cols}"
    print("[PASS] test_tui_standard_80x24_zero_overflow (48 renders across 80x24, 100x32, 132x38)")


def test_dashboard_url_unquote_and_sse_finite_hz() -> None:
    from common.telemetry_dashboard import TelemetryDashboardServer

    with tempfile.TemporaryDirectory() as td:
        base = Path(td)
        run_d = base / "run 2026 test"
        run_d.mkdir()
        (run_d / "meta.json").write_text('{"verified": true}', encoding="utf-8")

        class _Rec:
            out_dir = run_d
            _recorded_ticks = 5

            def snapshot_summary(self):
                return {"mode": "test", "motors": []}

            def get_recent_history(self, limit=250, since_seq=0):
                return [{"seq": 1, "t": 0.0}]

        srv = TelemetryDashboardServer(_Rec(), host="127.0.0.1", port=0)
        url = srv.start()
        opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        try:
            # 1. URL-encoded valid run name succeeds
            body = opener.open(f"{url}/api/runs/run%202026%20test/meta", timeout=3).read().decode("utf-8")
            assert json.loads(body)["verified"] is True

            # 2. Encoded path traversal attempts are strictly blocked (404)
            for bad in ("/api/runs/..%2fetc/meta", "/api/runs/%2e%2e/meta", "/api/runs/..%5cetc/meta"):
                try:
                    opener.open(url + bad, timeout=3)
                    raise AssertionError(f"Path traversal was not blocked: {bad}")
                except urllib.error.HTTPError as exc:
                    assert exc.code == 404

            # 3. Non-finite ?hz= values safely fallback instead of crashing SSE loop
            for bad_hz in ("nan", "inf", "-inf", "abc"):
                with opener.open(f"{url}/api/stream?hz={bad_hz}", timeout=3) as resp:
                    l1 = resp.readline().decode("utf-8")
                    assert l1.startswith("data: ")
        finally:
            srv.stop()
    print("[PASS] test_dashboard_url_unquote_and_sse_finite_hz")


def test_diagnose_mujoco4_worktree_parity() -> None:
    from local_setup.diagnose import run_diagnostics

    rep = run_diagnostics(ROOT)
    # In this environment ~/Xrobot3/.venv-mj4 exists; diagnose.py must match cli.py and find MuJoCo 4.0
    if (Path.home() / "Xrobot3" / ".venv-mj4" / "bin" / "python").is_file():
        assert rep["mujoco"]["v4_0"]["ok"] is True, f"diagnose missed MuJoCo 4.0: {rep['mujoco']}"
        assert rep["mujoco"]["default_version"] == "4.0"
    print(f"[PASS] test_diagnose_mujoco4_worktree_parity (default_version={rep['mujoco']['default_version']})")


if __name__ == "__main__":
    test_parallel_ankle_native_nan_inf_guard()
    test_telemetry_dataset_strict_finite_json_and_nan_replay()
    test_tui_standard_80x24_zero_overflow()
    test_dashboard_url_unquote_and_sse_finite_hz()
    test_diagnose_mujoco4_worktree_parity()
    print("\nALL_BUGFIX_REGRESSION_TESTS_PASSED")
