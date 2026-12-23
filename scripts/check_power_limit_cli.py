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
    expected_scales = {
        "sdk/config/sdk_a_hardware.yaml": 0.95,
        "sdk/config/sdk_a_sim.yaml": 1.0,
    }
    for rel, exp_scale in expected_scales.items():
        cfg = yaml.safe_load((ROOT / rel).read_text(encoding="utf-8"))
        ri = cfg["robot_interface"]
        assert float(ri["torque_limit_scale"]) == exp_scale, f"{rel}: expected robot_interface.torque_limit_scale == {exp_scale}"
        assert float(cfg["sdk_a"]["torque_limit_scale"]) == exp_scale, f"{rel}: expected sdk_a.torque_limit_scale == {exp_scale}"
        pl = ri["power_limit"]
        assert pl["enabled"] is False, f"{rel}: power_limit.enabled must remain False by default"
        assert float(pl["peak_power_w"]) == 3000.0, f"{rel}: expected calibrated preset 3000.0 W"
        assert float(pl["idle_power_w"]) == 168.0
        assert float(pl["efficiency"]) == 0.85
        assert float(pl["winding_resistance_ohm"]) == 0.12
        pct = np.asarray(pl["power_ct_scale"], dtype=np.float64)
        assert pct.shape == (29,) and np.isfinite(pct).all() and np.all(pct > 0.0), f"{rel}: invalid power_ct_scale"
        obs_ct = np.asarray(ri["ct_scale"], dtype=np.float64)
        assert obs_ct.shape == (29,)
        assert not np.allclose(obs_ct, pct), f"{rel}: power_ct_scale should remain distinct from observation ct_scale"
    print("PASS: YAML opt-in defaults (hw torque_limit_scale=0.95, sim=1.0) and 29-DoF power_ct_scale calibration intact")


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
            [sys.executable, str(ROOT / "cli.py"), "run", "--interface", "lo", "--mujoco-version", "3.3.7", "--headless", "--dry-run", *extra],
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

    # 5) --torque-limit-scale / --torque-scale SSH forwarding, banner & rejection
    res = subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), "run", "--host", "ubuntu@192.168.41.1", "--power-limit", "3000", "--torque-limit-scale", "0.95", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--torque-limit-scale 0.95" in res.stdout and "--power-limit 3000" in res.stdout, res.stdout

    res = subprocess.run(
        [sys.executable, str(ROOT / "cli.py"), "remote", "--host", "ubuntu@192.168.41.1", "--torque-scale", "0.90", "--dry-run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--torque-limit-scale 0.9" in res.stdout, res.stdout

    for extra, expect in (
        (["--torque-limit-scale", "0.95"], "torque_scale: 0.95x (cli)"),
        (["--torque-scale", "0.90"], "torque_scale: 0.9x (cli)"),
        ([], "torque_scale: YAML"),
    ):
        res = subprocess.run(
            [sys.executable, str(ROOT / "cli.py"), "run", "--interface", "lo", "--mujoco-version", "3.3.7", "--headless", "--dry-run", *extra],
            capture_output=True,
            text=True,
            check=True,
        )
        assert expect in res.stdout, f"Expected {expect!r} in:\n{res.stdout}"

    for bad in ("0", "-0.5", "1.05", "95", "nan", "inf", "abc"):
        res = subprocess.run(
            [sys.executable, str(ROOT / "cli.py"), "remote", "--host", "ubuntu@192.168.41.1", "--torque-limit-scale", bad, "--dry-run"],
            capture_output=True,
            text=True,
        )
        assert res.returncode != 0, f"Expected rejection for --torque-limit-scale {bad!r}"
    print("PASS: cli.py --power-limit & --torque-limit-scale parsing, banner & SSH forwarding verified")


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
    print(f"PASS: calibrated power cap verified (p_before={p_before:.1f}W -> p_after={p_after:.1f}W, alpha={alpha:.4f})")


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
    orig_tl_env = os.environ.get("XMIGCS_TORQUE_LIMIT_SCALE")
    try:
        os.environ.pop("XMIGCS_POWER_LIMIT", None)
        os.environ.pop("XMIGCS_TORQUE_LIMIT_SCALE", None)
        ri_yaml = RobotInterfaceImpl(RobotData(29, 35), cfg_path)
        ri_yaml.node = _DummyNode()
        ri_yaml.load_config()
        assert ri_yaml.power_limit_enabled is False
        assert ri_yaml.torque_limit_enabled is True and abs(ri_yaml.torque_limit_scale - 0.95) < 1e-12
        assert ri_yaml.power_limit_ct_scale is not None and ri_yaml.power_limit_ct_scale.shape == (29,)
        assert not np.allclose(ri_yaml.ct_scale, ri_yaml.power_limit_ct_scale)

        os.environ["XMIGCS_POWER_LIMIT"] = "3000"
        os.environ["XMIGCS_TORQUE_LIMIT_SCALE"] = "0.90"
        ri_on = RobotInterfaceImpl(RobotData(29, 35), cfg_path)
        ri_on.node = _DummyNode()
        ri_on.load_config()
        assert ri_on.power_limit_enabled is True and ri_on.power_limit_peak_w == 3000.0
        assert ri_on.torque_limit_enabled is True and abs(ri_on.torque_limit_scale - 0.90) < 1e-12

        os.environ["XMIGCS_TORQUE_LIMIT_SCALE"] = "1.05"
        ri_bad_tl = RobotInterfaceImpl(RobotData(29, 35), cfg_path)
        ri_bad_tl.node = _DummyNode()
        try:
            ri_bad_tl.load_config()
            raise AssertionError("Expected ValueError for XMIGCS_TORQUE_LIMIT_SCALE=1.05 on hardware")
        except ValueError:
            pass
        os.environ.pop("XMIGCS_TORQUE_LIMIT_SCALE", None)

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
        if orig_tl_env is None:
            os.environ.pop("XMIGCS_TORQUE_LIMIT_SCALE", None)
        else:
            os.environ["XMIGCS_TORQUE_LIMIT_SCALE"] = orig_tl_env
    print("PASS: RobotInterfaceImpl XMIGCS_POWER_LIMIT & XMIGCS_TORQUE_LIMIT_SCALE overrides verified")


def check_fsm_sdk_a_torque_scale_override() -> None:
    try:
        sys.path.insert(0, str(ROOT / "sdk/policy/sdk_a_to"))
        from fsm_sdk_a import FSMStateSDKA
    except ImportError as exc:
        print(f"SKIP: FSMStateSDKA torque scale override check skipped ({exc})")
        return

    class _DummyRobotData:
        def __init__(self) -> None:
            self.config_file_ = str(ROOT / "sdk/config/sdk_a_hardware.yaml")
            self.control_dt_ = 0.01
            self.q_a_s_ = np.zeros(35, dtype=np.float64)
            self.q_dot_a_s_ = np.zeros(35, dtype=np.float64)
            self.q_d_s_ = np.zeros(35, dtype=np.float64)
            self.q_dot_d_s_ = np.zeros(35, dtype=np.float64)
            self.tau_d_s_ = np.zeros(35, dtype=np.float64)
            self.joint_kp_s_ = np.zeros(29, dtype=np.float64)
            self.joint_kd_s_ = np.zeros(29, dtype=np.float64)

    orig_tl_env = os.environ.get("XMIGCS_TORQUE_LIMIT_SCALE")
    try:
        os.environ.pop("XMIGCS_TORQUE_LIMIT_SCALE", None)
        fsm_def = FSMStateSDKA(_DummyRobotData())
        assert abs(fsm_def.torque_limit_scale - 0.95) < 1e-12
        assert np.allclose(fsm_def.torque_limits, fsm_def.effort * 0.95)

        os.environ["XMIGCS_TORQUE_LIMIT_SCALE"] = "0.90"
        fsm_90 = FSMStateSDKA(_DummyRobotData())
        assert abs(fsm_90.torque_limit_scale - 0.90) < 1e-12
        assert np.allclose(fsm_90.torque_limits, fsm_90.effort * 0.90)

        os.environ["XMIGCS_TORQUE_LIMIT_SCALE"] = "1.05"
        try:
            FSMStateSDKA(_DummyRobotData())
            raise AssertionError("Expected ValueError for XMIGCS_TORQUE_LIMIT_SCALE=1.05 on hardware")
        except ValueError:
            pass
    finally:
        if orig_tl_env is None:
            os.environ.pop("XMIGCS_TORQUE_LIMIT_SCALE", None)
        else:
            os.environ["XMIGCS_TORQUE_LIMIT_SCALE"] = orig_tl_env
    print("PASS: FSMStateSDKA YAML default (0.95) & XMIGCS_TORQUE_LIMIT_SCALE override verified")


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
    check_fsm_sdk_a_torque_scale_override()
    check_telemetry_58col_csv()
    print("ALL POWER-LIMIT & BLACKBOX TELEMETRY CHECKS PASSED")
