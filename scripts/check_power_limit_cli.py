#!/usr/bin/env python3
"""Offline regression suite for --power-limit CLI, power_ct_scale calibration, and 58-col CSV blackbox."""
from __future__ import annotations

import csv
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk"))


def check_yaml_defaults() -> None:
    sdk_a_cfgs = ("sdk/config/sdk_a_hardware.yaml", "sdk/config/sdk_a_sim.yaml")
    scalebfm_cfgs = (
        "sdk/config/scalebfm_thor_onboard.yaml",
        "sdk/config/scalebfm_thor_companion.yaml",
        "sdk/config/scalebfm_orin.yaml",
        "sdk/config/scalebfm_sim.yaml",
    )
    ref_pct = None
    for rel in (*sdk_a_cfgs, *scalebfm_cfgs):
        cfg = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
        ri = cfg["robot_interface"]
        assert 0.0 < float(ri["torque_limit_scale"]) <= 1.0, (
            f"{rel}: torque_limit_scale must be in (0, 1.0], got {ri['torque_limit_scale']!r}"
        )
        pl = ri["power_limit"]
        assert pl["enabled"] is False, f"{rel}: power_limit.enabled must remain False by default"
        assert float(pl["peak_power_w"]) == 3000.0, f"{rel}: expected calibrated preset 3000.0 W"
        assert float(pl["idle_power_w"]) == 168.0
        assert float(pl["efficiency"]) == 0.85
        assert float(pl["winding_resistance_ohm"]) == 0.12
        pct = np.asarray(pl["power_ct_scale"], dtype=np.float64)
        assert pct.shape == (29,) and np.isfinite(pct).all() and np.all(pct > 0.0), f"{rel}: invalid power_ct_scale"
        if ref_pct is None:
            ref_pct = pct
        else:
            assert np.allclose(pct, ref_pct), f"{rel}: power_ct_scale must stay consistent with sdk_a_hardware.yaml"
        if rel in sdk_a_cfgs:
            obs_ct = np.asarray(ri["ct_scale"], dtype=np.float64)
            assert obs_ct.shape == (29,)
            assert not np.allclose(obs_ct, pct), f"{rel}: power_ct_scale should remain distinct from observation ct_scale"
        if rel in scalebfm_cfgs:
            assert "SCALEBFM" in pl.get("states", []), f"{rel}: SCALEBFM must be included in power_limit.states"
    print("PASS: YAML opt-in defaults and 29-DoF power_ct_scale calibration intact across sdk_a and all 4 scalebfm configs")


def check_cli_power_limit() -> None:
    # 1) Remote SSH forwarding on `run --host`
    res = subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), "run", "--host", "ubuntu@192.168.41.1", "--power-limit", "3000", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--power-limit 3000" in res.stdout, res.stdout

    # 2) Remote SSH forwarding on `remote --host` with `off`
    res = subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), "remote", "--host", "ubuntu@192.168.41.1", "--power-limit", "off", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--power-limit off" in res.stdout, res.stdout

    # 3) Local dry-run banner reflects ON / OFF / YAML
    for extra, expect in (
        (["--power-limit", "2700"], "power_limit: ON 2700 W (cli)"),
        (["--power-limit", "off"], "power_limit: OFF (cli)"),
        ([], "power_limit: YAML"),
    ):
        res = subprocess.run(
            [sys.executable, str(ROOT / "cli.py"), "run", "--interface", "lo", "--hil", "off", "--mujoco-version", "3.3.7", "--headless", "--dry-run", *extra],
            capture_output=True,
            text=True,
            check=True,
        )
        assert expect in res.stdout, f"Expected {expect!r} in:\n{res.stdout}"

    # 4) Invalid values rejected
    for bad in ("-100", "abc", "nan", "inf"):
        res = subprocess.run(
            [sys.executable, str(ROOT / "cli.py"), "remote", "--host", "ubuntu@192.168.41.1", "--power-limit", bad, "--dry-run"],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"Expected rejection for --power-limit {bad!r}"
    print("PASS: cli.py --power-limit parsing, banner & SSH forwarding verified")


def check_power_math_with_calibrated_ct() -> None:
    from common.torque_limiter import clamp_pd_target_by_total_power

    cfg = yaml.safe_load((ROOT / "sdk/config/sdk_a_hardware.yaml").read_text(encoding="utf-8"))
    pl = cfg["robot_interface"]["power_limit"]
    pct = np.asarray(pl["power_ct_scale"], dtype=np.float64)
    r_arr = np.full(29, float(pl["winding_resistance_ohm"]), dtype=np.float64)
    q_a = np.zeros(29)
    q_d = np.full(29, 0.45)
    dq_a = np.full(29, 2.0)
    kp = np.full(29, 220.0)
    kd = np.full(29, 6.0)
    q_new, tau_new, alpha, p_before, p_after, clipped = clamp_pd_target_by_total_power(
        q_d=q_d,
        q_a=q_a,
        q_dot_a=dq_a,
        kp=kp,
        kd=kd,
        peak_power_w=3000.0,
        idle_power_w=168.0,
        efficiency=0.85,
        ct_scale=pct,
        winding_resistance_ohm=r_arr,
    )
    assert clipped and 0.0 < alpha < 1.0
    assert p_before > 3000.0 and p_after <= 3000.0 + 1e-3
    assert np.isfinite(q_new).all() and np.isfinite(tau_new).all()

    # Verify per-branch-first isolation: arm spike > 20 A clamps ONLY arm, NEVER cuts leg support!
    q_a_br = np.zeros(29)
    dq_br = np.zeros(29)
    q_d_br = np.zeros(29)
    kp_br = np.full(29, 300.0)
    kd_br = np.full(29, 15.0)
    q_d_br[3] = 0.30   # left knee 90 Nm steady support
    q_d_br[18] = 0.70  # left elbow 120 Nm @ 6 rad/s (~24 A > 20 A LA cap, < 3000 W total)
    dq_br[18] = 6.0
    br_limits = {"left_leg": 40.0, "right_leg": 40.0, "waist": 24.0, "left_arm": 20.0, "right_arm": 20.0}
    q_br_safe, _, alpha_br, p_br_bef, p_br_aft, cl_br = clamp_pd_target_by_total_power(
        q_d=q_d_br, q_a=q_a_br, q_dot_a=dq_br, kp=kp_br, kd=kd_br,
        peak_power_w=3000.0, idle_power_w=168.0, efficiency=0.85,
        ct_scale=pct, winding_resistance_ohm=r_arr,
        branch_current_limits_a=br_limits, bus_voltage_v=48.0,
    )
    assert cl_br and 0.0 < alpha_br < 0.95 and p_br_bef < 3000.0 and p_br_aft < p_br_bef
    assert np.isclose(q_br_safe[3], q_d_br[3], atol=1e-9), "Arm branch spike must NOT cut leg support torque!"
    print(f"PASS: calibrated power & per-branch cap verified (p_before={p_before:.1f}W -> p_after={p_after:.1f}W, alpha={alpha:.4f}, br_alpha={alpha_br:.4f})")


def check_robot_interface_env_and_validation() -> None:
    try:
        from common.robot_interface import RobotInterfaceImpl
        from common.robot_data import RobotData
    except ImportError as exc:
        print(f"SKIP: RobotInterfaceImpl check skipped (ROS 2 env not sourced: {exc})")
        return

    class _DummyLogger:
        def debug(self, *_a, **_k): pass
        def info(self, *_a, **_k): pass
        def warn(self, *_a, **_k): pass
        def warning(self, *_a, **_k): pass
        def error(self, *_a, **_k): pass

    class _DummyNode:
        def get_logger(self): return _DummyLogger()

    cfg_path = str(ROOT / "sdk/config/sdk_a_hardware.yaml")
    orig_env = os.environ.get("XMIGCS_POWER_LIMIT")
    try:
        os.environ.pop("XMIGCS_POWER_LIMIT", None)
        ri_yaml = RobotInterfaceImpl(RobotData(29, 35), cfg_path)
        ri_yaml.node = _DummyNode()
        ri_yaml.load_config()
        assert ri_yaml.power_limit_enabled is False
        assert ri_yaml.power_limit_ct_scale is not None and ri_yaml.power_limit_ct_scale.shape == (29,)
        assert not np.allclose(ri_yaml.ct_scale, ri_yaml.power_limit_ct_scale)

        os.environ["XMIGCS_POWER_LIMIT"] = "3000"
        ri_on = RobotInterfaceImpl(RobotData(29, 35), cfg_path)
        ri_on.node = _DummyNode()
        ri_on.load_config()
        assert ri_on.power_limit_enabled is True and ri_on.power_limit_peak_w == 3000.0
        # Exercise send_motor_commands with BOTH torque_limit and power_limit active
        from FSM.fsm_base import FSMStateName as _FSN
        for _test_cfg, _test_st in (
            (cfg_path, _FSN.FIX),
            (str(ROOT / "sdk/config/scalebfm_sim.yaml"), _FSN.SCALEBFM),
        ):
            _ri = RobotInterfaceImpl(RobotData(29, 35), _test_cfg)
            _ri.node = _DummyNode()
            _ri.load_config()
            _ri.sim = True
            _ri.initialized = True
            _ri.current_state = _test_st
            _ri.robot_data_.joint_kp_s_[:] = 200.0
            _ri.robot_data_.joint_kd_s_[:] = 10.0
            _ri.robot_data_.q_d_s_[6:] = 0.5
            _ri.publish_motor_commands = lambda _flag: None
            _ri.send_motor_commands(None)
            assert _ri.last_torque_limit_stats.get("active") is True, f"torque_limit inactive in {_test_st.name}"
            assert _ri.last_power_limit_stats.get("active") is True, f"power_limit inactive in {_test_st.name}"

        # Verify default power_limit.states includes SCALEBFM when omitted from YAML
        from FSM.fsm_base import FSMStateName
        no_states_cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
        no_states_cfg["robot_interface"]["power_limit"].pop("states", None)
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf_ns:
            yaml.safe_dump(no_states_cfg, tf_ns)
            ns_path = tf_ns.name
        try:
            ri_ns = RobotInterfaceImpl(RobotData(29, 35), ns_path)
            ri_ns.node = _DummyNode()
            ri_ns.load_config()
            assert FSMStateName.SCALEBFM in ri_ns.power_limit_states, "Default power_limit_states must include SCALEBFM"
        finally:
            os.unlink(ns_path)

        os.environ["XMIGCS_POWER_LIMIT"] = "off"
        ri_off = RobotInterfaceImpl(RobotData(29, 35), cfg_path)
        ri_off.node = _DummyNode()
        ri_off.load_config()
        assert ri_off.power_limit_enabled is False

        # Validate rejection of bad power_ct_scale
        bad_cfg = yaml.safe_load(Path(cfg_path).read_text(encoding="utf-8"))
        bad_cfg["robot_interface"]["power_limit"]["power_ct_scale"] = [1.0] * 10
        with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
            yaml.safe_dump(bad_cfg, tf)
            bad_path = tf.name
        try:
            os.environ.pop("XMIGCS_POWER_LIMIT", None)
            ri_bad = RobotInterfaceImpl(RobotData(29, 35), bad_path)
            ri_bad.node = _DummyNode()
            try:
                ri_bad.load_config()
                raise AssertionError("Expected ValueError for wrong-length power_ct_scale")
            except ValueError:
                pass
        finally:
            os.unlink(bad_path)
    finally:
        if orig_env is None:
            os.environ.pop("XMIGCS_POWER_LIMIT", None)
        else:
            os.environ["XMIGCS_POWER_LIMIT"] = orig_env
    print("PASS: RobotInterfaceImpl XMIGCS_POWER_LIMIT override & power_ct_scale validation verified")


def check_telemetry_58col_csv() -> None:
    from common.telemetry_recorder import RobotTelemetryRecorder

    class _DummyLogger:
        def debug(self, *_a, **_k): pass
        def info(self, *_a, **_k): pass
        def warn(self, *_a, **_k): pass
        def warning(self, *_a, **_k): pass
        def error(self, *_a, **_k): pass

    class _DummyRosNode:
        def get_logger(self): return _DummyLogger()
        def get_publishers_info_by_topic(self, _topic): return []
        def get_topic_names_and_types(self): return []
        def create_subscription(self, *_a, **_k): return None

    with tempfile.TemporaryDirectory() as tmpdir:
        out_dir = Path(tmpdir) / "run_test"
        rec = RobotTelemetryRecorder(node=_DummyRosNode(), out_dir=out_dir, enable_recording=True, mode="test")
        # Populate synthetic sensor state under lock without touching ROS
        with rec._lock:
            rec._motor_seen[:] = True
            rec._motor_curr[:] = 0.5
            rec._motor_vel[:] = 1.0
            rec._motor_curr[0] = -42.50   # CAN ID 51 (l_hip_pitch)
            rec._motor_vel[0] = 5.0
            rec._motor_curr[3] = 31.25    # CAN ID 54 (l_knee)
            rec._motor_vel[3] = -3.0
            rec._battery_vec[:] = [48.88, -52.86, 72.0, 35.0, 50.1, 75.0]
            rec._power_board_vec[:] = [48.88, 49.0, 49.0, 49.0, 49.0, 49.0, -41.40, -4.15, -6.29, -0.34, -0.68, -0.10]

        rec.record_sync_tick(
            robot_data=None,
            fsm_state_name="SDK_A",
            fsm_state_id=5,
            fsm_ms=1.2,
            policy_infer_ms=0.8,
            control_mode=1,
            power_limit_stats={
                "active": True,
                "clipped": True,
                "alpha": 0.5699,
                "p_before_w": 6962.3,
                "p_after_w": 3000.0,
                "peak_power_w": 3000.0,
            },
        )
        # Also verify None-safe handling when inactive
        rec.record_sync_tick(
            robot_data=None,
            fsm_state_name="STOP",
            fsm_state_id=0,
            power_limit_stats={"active": False, "alpha": None},
        )
        # Verify 0.2 s flush lands rows before stop()
        time.sleep(0.35)
        csv_path = out_dir / "synced_summary.csv"
        with csv_path.open("r", encoding="utf-8") as fh:
            rows_before_stop = list(csv.DictReader(fh))
        assert len(rows_before_stop) >= 1, "Expected 0.2s flush to write rows before stop()"
        rec.stop()

        with csv_path.open("r", encoding="utf-8") as fh:
            reader = csv.DictReader(fh)
            cols = reader.fieldnames or []
            rows = list(reader)

        assert len(cols) == 58, f"Expected 58 CSV columns, got {len(cols)}"
        assert len(rows) == 2
        r0, r1 = rows[0], rows[1]
        assert r0["battery_a"] == "-52.86"
        assert r0["branch_leg_a_a"] == "-41.40" and r0["branch_leg_b_a"] == "-4.15"
        assert r0["branch_arm_a_a"] == "-6.29" and r0["branch_head_a"] == "-0.10"
        assert r0["top1_curr_id"] == "51" and r0["top1_curr_a"] == "-42.50"
        assert r0["top2_curr_id"] == "54" and r0["top2_curr_a"] == "31.25"
        assert r0["pl_active"] == "1" and r0["pl_clipped"] == "1"
        assert r0["pl_alpha"] == "0.5699" and r0["pl_p_before_w"] == "6962.3" and r0["pl_p_after_w"] == "3000.0" and r0["pl_peak_w"] == "3000.0"
        assert r1["pl_active"] == "0" and r1["pl_clipped"] == "0" and r1["pl_alpha"] == ""
    print("PASS: 58-column blackbox synced_summary.csv & 0.2s flush verified")


if __name__ == "__main__":
    check_yaml_defaults()
    check_cli_power_limit()
    check_power_math_with_calibrated_ct()
    check_robot_interface_env_and_validation()
    check_telemetry_58col_csv()
    print("ALL POWER-LIMIT & BLACKBOX TELEMETRY CHECKS PASSED")
