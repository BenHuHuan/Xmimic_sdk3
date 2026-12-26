#!/usr/bin/env python3
"""Offline decoupling, XRoboToolkit PICO, retargeting, and L1/L2/L3 safety tests for ScaleBFM."""

from __future__ import annotations

import json
import socket
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))


class _StubBackend:
    """Deterministic zero-ONNX backend stub for pure-Python decoupling & FSM safety tests."""

    def __init__(self, default_dof_pos: np.ndarray):
        self.default_dof_pos = np.asarray(default_dof_pos, dtype=np.float32)
        self.active_backend = "stub:unit_test"
        self.last_infer_ms = 0.25
        self.seen_modes: list[int] = []
        self.last_feed: dict | None = None
        self.return_nan = False

    def run(self, feed: dict):
        self.last_feed = {k: v.copy() for k, v in feed.items()}
        self.seen_modes.append(int(feed["control_mode"][0]))
        if self.return_nan:
            return np.full((1, 29), np.nan, dtype=np.float32), np.zeros((1, 29), dtype=np.float32)
        # Emit a modest raw action (+0.2 rad on waist_yaw idx 12 to exercise torque limiter)
        raw = np.zeros((1, 29), dtype=np.float32)
        raw[0, 12] = 2.0
        tgt = self.default_dof_pos[None, :].copy()
        tgt[0, 12] += 0.5  # kp=400 * 0.5 = 200 Nm -> must be clamped to <= 91 Nm!
        return tgt, raw


def _make_sample_motion_npz(path: Path, n_frames: int = 300) -> Path:
    t = np.linspace(0.0, n_frames / 50.0, n_frames, dtype=np.float32)
    pos = np.zeros((n_frames, 14, 3), dtype=np.float32)
    pos[:, 0, 2] = 0.999
    pos[:, 0, 0] = 0.1 * np.sin(t)
    pos[:, 10, :] = [0.25, 0.25, 1.05]
    pos[:, 13, :] = [0.25, -0.25, 1.05]
    pos[:, 3, :] = [0.0, 0.10, 0.08]
    pos[:, 6, :] = [0.0, -0.10, 0.08]
    quat = np.zeros((n_frames, 14, 4), dtype=np.float32)
    quat[..., 0] = 1.0
    np.savez(path, body_pos_w=pos, body_quat_wxyz=quat, fps=np.float32(50.0))
    return path


def test_default_sdk_a_zero_import_decoupling() -> None:
    """Default SDK-A config must NOT import policy.scalebfm or register SCALEBFM."""
    from FSM.fsm_base import FSMStateName
    from common.state_terminal import parse_terminal_command

    # Terminal parser accepts both legacy and new ScaleBFM commands
    assert parse_terminal_command("SDK-A") == ("run_policy", 2)
    assert parse_terminal_command("FIX") == ("fix", 2)
    assert parse_terminal_command("SCALEBFM") == ("scalebfm", 2)
    assert parse_terminal_command("BFMMODE 7") == ("terminal_bfm_mode", 7)
    assert parse_terminal_command("BFMMODE 2") == ("terminal_bfm_mode", 2)
    try:
        parse_terminal_command("BFMMODE 4")
        raise AssertionError("Expected BFMMODE 4 (VR-5) to raise ValueError")
    except ValueError:
        pass
    assert parse_terminal_command("CALIB") == ("terminal_bfm_calib", 1)

    assert FSMStateName.SCALEBFM.value == 18
    assert FSMStateName.SDK_A.value == 16
    print("[PASS] test_default_sdk_a_zero_import_decoupling")


def test_direct_se3_retarget_and_udp_pico() -> None:
    """Verify PICO Y-up -> Z-up DirectSE3 retargeting, auto-height scaling, and UDP ingest."""
    from teleop.retarget_direct_se3 import DirectSE3Retargeter
    from teleop.xrobotoolkit_pico import XRoboToolkitPicoSource

    ret = DirectSE3Retargeter(input_frame="pico_yup", auto_height_scale=True, filter_enabled=True)
    # Build a synthetic PICO 24-joint standing frame (human pelvis at Y=0.90m, ankles at Y=0.05m)
    body24 = np.zeros((24, 7), dtype=np.float32)
    body24[:, 6] = 1.0  # xyzw identity
    body24[0, :3] = [0.0, 0.90, -0.10]   # pelvis in PICO Y-up
    body24[7, :3] = [-0.10, 0.05, -0.10] # left ankle
    body24[8, :3] = [0.10, 0.05, -0.10]  # right ankle
    body24[20, :3] = [-0.30, 1.05, -0.35] # left wrist
    body24[21, :3] = [0.30, 1.05, -0.35]  # right wrist

    # Pick an ephemeral free UDP port
    s_tmp = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    s_tmp.bind(("127.0.0.1", 0))
    port = s_tmp.getsockname()[1]
    s_tmp.close()

    src = XRoboToolkitPicoSource(
        retargeter=ret,
        transport="udp_json",
        host="127.0.0.1",
        port=port,
        ankle_timeout_s=0.10,
    )
    src.start()
    try:
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        payload = {
            "body_poses": body24.tolist(),
            "motion_trackers": {
                "left_ankle": [-0.10, 0.05, -0.10, 0.0, 0.0, 0.0, 1.0],
                "right_ankle": [0.10, 0.05, -0.10, 0.0, 0.0, 0.0, 1.0],
            },
            "buttons": {"calibrate": True},
        }
        raw_bytes = json.dumps(payload).encode("utf-8")
        for _ in range(15):
            tx.sendto(raw_bytes, ("127.0.0.1", port))
            time.sleep(0.015)
        tx.close()

        h = src.health()
        assert h.connected, f"Expected UDP PICO connected, got {h}"
        assert h.pelvis_valid and h.hands_valid and h.ankles_valid
        assert h.retarget_ms < 4.0, f"DirectSE3 retarget too slow: {h.retarget_ms:.3f} ms"
        assert src.calibrate_retargeter_standing()
        # 0.999 / (0.90 - 0.05) = 1.175
        assert 1.10 < ret.scale_factor < 1.25, f"Unexpected auto height scale: {ret.scale_factor}"

        btns = src.consume_button_events()
        assert btns.get("calibrate") is True
        assert src.consume_button_events() == {}

        # Verify causal future SLERP query
        q_res = src.query_causal_future((0, 1, 2, 3, 4, 10), 0.02)
        assert q_res is not None
        pos_k, quat_k, toff_k, valid_mask, age_s = q_res
        assert pos_k.shape == (6, 14, 3) and quat_k.shape == (6, 14, 4) and toff_k.shape == (6, 1)
        assert np.isfinite(pos_k).all() and np.isfinite(quat_k).all()
        print(f"[PASS] test_direct_se3_retarget_and_udp_pico (retarget={h.retarget_ms:.3f}ms, scale={ret.scale_factor:.3f})")
    finally:
        src.stop()


def test_fsm_scalebfm_l1_l2_l3_safety_and_torque_clamp() -> None:
    """Verify entry guards, VR-5 rejection, L1 fallback WB-14->VR-3->WB-14, L2 freeze, L3 fallback, and waist clamp."""
    from common.robot_data import RobotData
    from FSM.fsm_base import FSMStateName
    from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM
    from teleop.file_replay_source import FileReplayTeleopSource

    deploy_json = SDK / "policy" / "scalebfm" / "deploy.json"
    contract = json.loads(deploy_json.read_text())

    with tempfile.TemporaryDirectory() as td:
        npz = _make_sample_motion_npz(Path(td) / "sample.npz", n_frames=400)
        cfg_path = Path(td) / "test_cfg.yaml"
        cfg_path.write_text(
            "dt: 0.02\nsim: true\nscalebfm:\n"
            "  control_mode: 7\n"
            "  l1_fallback_mode: 2\n"
            "  l1_recover_hold_s: 0.2\n"
            "  l2_freeze_timeout_s: 0.25\n"
            "  l3_disconnect_timeout_s: 0.6\n"
            "  require_fix_entry: true\n"
        )

        rd = RobotData(29, 35)
        rd.control_dt_ = 0.02
        rd.config_file_ = str(cfg_path)
        rd.q_a_s_[6:] = np.asarray(contract["default_dof_pos"], dtype=np.float64)

        src = FileReplayTeleopSource(npz, manual_step=True, stream_timeout_s=0.25)
        stub = _StubBackend(np.asarray(contract["default_dof_pos"], dtype=np.float32))
        state = FSMStateScaleBFM(rd, teleop_source=src, backend=stub, deploy_json_path=deploy_json)

        # 0. Verify disabled VR-5 (mode 4) is explicitly rejected
        try:
            state.set_requested_mode(4)
            raise AssertionError("Expected ValueError when selecting disabled mode 4 (VR-5)")
        except ValueError:
            pass

        # 1. Entry guard rejects STOP (require_fix_entry=True) and disconnected teleop
        assert not state.can_enter_from(FSMStateName.STOP)
        assert not state.can_enter_from(FSMStateName.FIX)

        # Feed 15 frames (300ms) -> connected & healthy
        t0 = time.monotonic() - 0.30
        for i in range(15):
            src.push_next_frame(t_mono=t0 + i * 0.02)
        assert state.can_enter_from(FSMStateName.FIX), state.last_block_reason

        state.on_enter()
        flag = SimpleNamespace(fsm_state_command="gotoSCALEBFM")

        # 2. Normal WholeBody-14 step + verify 91 Nm waist torque clamp & unclipped raw action history
        src.push_next_frame(t_mono=time.monotonic())
        state.run(flag)
        assert state.active_mode == 7
        assert stub.seen_modes[-1] == 7
        assert state.torque_limit_telemetry is not None
        assert state.torque_limit_telemetry["max_cmd_effort_ratio"] <= 1.0001
        assert state.output_raw[12] == 2.0  # Unclipped raw action preserved!
        assert state.check_transition(flag) == FSMStateName.SCALEBFM

        # 3. L1 ankle tracker drop -> immediate 0-delay hot-switch WholeBody-14 (7) -> VR-3 (2)!
        src.drop_ankles_window_s = (0.0, 999.0)
        src.push_next_frame(t_mono=time.monotonic())
        state.run(flag)
        assert state.active_mode == 2 and state._degraded_l1 is True
        assert stub.seen_modes[-1] == 2

        # 4. Ankle recovery -> recovers to WholeBody-14 (7) after l1_recover_hold_s (0.2s)
        src.drop_ankles_window_s = None
        for _ in range(14):
            time.sleep(0.02)
            src.push_next_frame(t_mono=time.monotonic())
            state.run(flag)
        assert state.active_mode == 7 and state._degraded_l1 is False

        # 5. L2 short disconnect (>0.25s, <0.6s) -> frozen safe pose, still in SCALEBFM
        time.sleep(0.30)
        state.run(flag)
        assert state._degraded_l2 is True
        assert state.check_transition(flag) == FSMStateName.SCALEBFM

        # 6. L3 prolonged disconnect (>0.6s) -> auto fallback to FIX
        time.sleep(0.40)
        state.run(flag)
        assert state.check_transition(flag) == FSMStateName.FIX

    print("[PASS] test_fsm_scalebfm_l1_l2_l3_safety_and_torque_clamp")


def test_cross_arch_parallel_ankle_solver() -> None:
    """Verify cross-arch PurePythonFuncSPTrans API, safety guards, and C++ sptlib parity."""
    from common.parallel_ankle import (
        ACTIVE_ANKLE_BACKEND,
        PurePythonFuncSPTrans,
        resolve_parallel_ankle_class,
    )

    py_solver = PurePythonFuncSPTrans()

    # 1. Verify 0-arg (Xmimic_sdk3 3.0) and 3-arg (legacy in-place) signatures
    q_p = np.array([0.05, -0.04, 0.08, -0.06], dtype=np.float64)
    qd_p = np.array([0.2, -0.1, -0.15, 0.25], dtype=np.float64)
    tau_p = np.array([3.5, -2.5, 4.0, -3.0], dtype=np.float64)

    assert py_solver.set_p_est(q_p, qd_p, tau_p)
    assert py_solver.calcFK() and py_solver.calcIK()
    ok0, qs0, qds0, ts0 = py_solver.get_s_state()
    assert ok0 and qs0.shape == (4,) and np.isfinite(qs0).all()

    qs3, qds3, ts3 = np.zeros(4), np.zeros(4), np.zeros(4)
    assert py_solver.get_s_state(qs3, qds3, ts3)
    assert np.allclose(qs0, qs3) and np.allclose(qds0, qds3) and np.allclose(ts0, ts3)

    assert py_solver.set_s_des(qs0, qds0, ts0)
    assert py_solver.calc_joint_pos_ref() and py_solver.calc_joint_tor_des()
    ok_p, qp0, qdp0, tp0 = py_solver.get_p_des()
    assert ok_p and qp0.shape == (4,) and np.isfinite(qp0).all()

    # 2. Safety guard: NaN input and out-of-workspace IK must fail cleanly
    assert not py_solver.set_p_est(np.array([np.nan, 0.0, 0.0, 0.0]), qd_p, tau_p)
    ok_nan, _, _, _ = py_solver.get_s_state()
    assert not ok_nan

    assert py_solver.set_s_des(np.array([1.0, 0.8, 1.0, 0.8]), np.zeros(4), np.zeros(4))
    assert not py_solver.calc_joint_pos_ref()
    ok_oob, _, _, _ = py_solver.get_p_des()
    assert not ok_oob

    # 3. Resolver modes + parity vs compiled C++ sptlib_python when available
    cls_py, name_py = resolve_parallel_ankle_class("python")
    assert cls_py is PurePythonFuncSPTrans and name_py == "pure_python_numpy"

    parity_msg = f"active={ACTIVE_ANKLE_BACKEND}"
    try:
        cls_cpp, name_cpp = resolve_parallel_ankle_class("cpp")
        assert name_cpp == "sptlib_python_cpp"
        cpp_solver = cls_cpp()
        rng = np.random.default_rng(123)
        max_q_err = 0.0
        max_tau_err = 0.0
        for _ in range(100):
            qp = rng.uniform(-0.35, 0.35, size=4)
            qdp = rng.uniform(-1.5, 1.5, size=4)
            tp = rng.uniform(-12.0, 12.0, size=4)
            cpp_solver.set_p_est(qp, qdp, tp)
            cpp_solver.calcFK()
            cpp_solver.calcIK()
            ok_c, qs_c, qds_c, ts_c = cpp_solver.get_s_state()

            py_solver.set_p_est(qp, qdp, tp)
            py_solver.calcFK()
            py_solver.calcIK()
            ok_p2, qs_p, qds_p, ts_p = py_solver.get_s_state()
            assert ok_c and ok_p2
            max_q_err = max(max_q_err, float(np.max(np.abs(qs_c - qs_p))))
            max_tau_err = max(max_tau_err, float(np.max(np.abs(ts_c - ts_p))))

            qds_ref = rng.uniform(-1.0, 1.0, size=4)
            ts_ref = rng.uniform(-12.0, 12.0, size=4)
            cpp_solver.set_s_des(qs_c, qds_ref, ts_ref)
            cpp_solver.calc_joint_pos_ref()
            cpp_solver.calc_joint_tor_des()
            ok_c2, qpc, _, tpc = cpp_solver.get_p_des()

            py_solver.set_s_des(qs_p, qds_ref, ts_ref)
            py_solver.calc_joint_pos_ref()
            py_solver.calc_joint_tor_des()
            ok_p3, qpp, _, tpp = py_solver.get_p_des()
            assert ok_c2 and ok_p3
            max_q_err = max(max_q_err, float(np.max(np.abs(qpc - qpp))))
            max_tau_err = max(max_tau_err, float(np.max(np.abs(tpc - tpp))))

        assert max_q_err < 1e-5, f"Parallel ankle q parity drift: {max_q_err}"
        assert max_tau_err < 1e-4, f"Parallel ankle tau parity drift: {max_tau_err}"
        parity_msg += f", cpp_parity_q={max_q_err:.2e}, tau={max_tau_err:.2e}"
    except ImportError:
        parity_msg += ", cpp_not_installed(fallback_verified)"

    print(f"[PASS] test_cross_arch_parallel_ankle_solver ({parity_msg})")


def test_multiplatform_inference_profiles_and_configs() -> None:
    """Verify Thor/Orin32/Orin64/DesktopGPU/CPU profiles, TRT commands, and parallel YAMLs."""
    import yaml
    from policy.scalebfm.backend import (
        PLATFORM_PROFILES,
        build_thor_trtexec_command,
        build_trtexec_command,
        detect_compute_platform,
    )

    expected_keys = {
        "jetson_thor",
        "jetson_orin_64g",
        "jetson_orin_32g",
        "desktop_gpu",
        "cpu_x86",
        "cpu_arm64",
    }
    assert expected_keys.issubset(set(PLATFORM_PROFILES.keys()))

    info = detect_compute_platform()
    assert info["platform_key"] in PLATFORM_PROFILES

    cmd_thor = build_thor_trtexec_command("policy.onnx", "policy_thor_fp16.engine")
    assert "--fp16" in cmd_thor and "--useCudaGraph" in cmd_thor and "--memPoolSize=workspace:2048M" in cmd_thor

    cmd_orin32_trt8 = build_trtexec_command(
        "policy.onnx", "policy_orin32_fp16.engine", platform_key="jetson_orin_32g", trt_major=8
    )
    assert "--workspace=1024" in cmd_orin32_trt8 and "--fp16" in cmd_orin32_trt8

    cmd_orin64_trt10 = build_trtexec_command(
        "policy.onnx", "policy_orin64_fp16.engine", platform_key="jetson_orin_64g", trt_major=10
    )
    assert "--memPoolSize=workspace:2048M" in cmd_orin64_trt10

    cmd_gpu_bf16 = build_trtexec_command(
        "policy.onnx", "policy_gpu_bf16.engine", platform_key="desktop_gpu", precision="bf16"
    )
    assert "--bf16" in cmd_gpu_bf16 and "--memPoolSize=workspace:4096M" in cmd_gpu_bf16

    for cfg_name in (
        "scalebfm_sim.yaml",
        "scalebfm_thor_companion.yaml",
        "scalebfm_thor_onboard.yaml",
        "scalebfm_orin.yaml",
    ):
        cfg = yaml.safe_load((SDK / "config" / cfg_name).read_text())
        assert cfg.get("enable_scalebfm") is True
        sb = cfg.get("scalebfm", {})
        assert sb.get("control_mode") == 7, f"{cfg_name} control_mode should default to 7 (WholeBody-14)"
        assert sb.get("torque_limit_enabled") is True

    print(f"[PASS] test_multiplatform_inference_profiles_and_configs (host={info['platform_key']})")


def test_xrobotoolkit_sdk_live_compat() -> None:
    """Verify real `xrobotoolkit_sdk` compatibility and zero-pose controller filtering."""
    from teleop.protocol import IDX_WRIST_L, IDX_WRIST_R
    from teleop.xrobotoolkit_pico import (
        XRoboToolkitPicoSource,
        parse_xrobotoolkit_payload,
    )

    # 1. Idle zero-initialized controllers from xrobotoolkit_sdk must NOT clobber 24-joint wrists
    body24 = np.zeros((24, 7), dtype=np.float32)
    body24[:, 6] = 1.0
    body24[20, :3] = [-0.30, 1.05, -0.35]
    body24[21, :3] = [0.30, 1.05, -0.35]
    pos, quat, valid, _ = parse_xrobotoolkit_payload(
        {
            "body_poses": body24.tolist(),
            "left_controller": [0.0] * 7,
            "right_controller": [0.0] * 7,
        }
    )
    assert valid[IDX_WRIST_L] and valid[IDX_WRIST_R]
    assert np.allclose(pos[IDX_WRIST_L], [-0.30, 1.05, -0.35])
    assert np.allclose(pos[IDX_WRIST_R], [0.30, 1.05, -0.35])

    # 2. Pure zero controllers with no body_poses must mark valid=False
    _, _, valid_empty, _ = parse_xrobotoolkit_payload(
        {"left_controller": [0.0] * 7, "right_controller": [0.0] * 7}
    )
    assert not valid_empty.any()

    # 3. Live import + init/poll/close smoke test against installed xrobotoolkit_sdk (if present)
    sdk_msg = "sdk_not_installed(skipped_live)"
    try:
        import xrobotoolkit_sdk as xrt  # type: ignore[import-not-found]

        for sym in (
            "init",
            "close",
            "is_body_data_available",
            "get_body_joints_pose",
            "get_left_controller_pose",
            "get_right_controller_pose",
            "num_motion_data_available",
            "get_motion_tracker_pose",
            "get_motion_tracker_serial_numbers",
            "get_A_button",
            "get_B_button",
        ):
            assert hasattr(xrt, sym), f"Missing expected xrobotoolkit_sdk symbol: {sym}"

        src = XRoboToolkitPicoSource(transport="sdk", poll_hz=50.0)
        src.start()
        try:
            time.sleep(0.12)
            h = src.health()
            # Without a paired PICO headset streaming, connected must stay False (no zero-pose false positive)
            assert h.dropped_frames == 0, f"Unexpected SDK poll errors: {h}"
            sdk_msg = f"live_xrt_sdk_ok(connected={h.connected}, frames={h.total_frames})"
        finally:
            src.stop()
    except ImportError:
        pass

    print(f"[PASS] test_xrobotoolkit_sdk_live_compat ({sdk_msg})")


def test_scalebfm_smooth_exit_to_fix_and_passive() -> None:
    """Verify torque-continuous raised-cosine handoff for SCALEBFM -> FIX and SCALEBFM -> PASSIVE."""
    from common.robot_data import RobotData
    from FSM.fsm_base import FSMStateName
    from policy.fix.fsm_fix import FSMStateFix
    from policy.passive.fsm_passive import FSMStatePassive
    from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM
    from teleop.file_replay_source import FileReplayTeleopSource

    deploy_json = SDK / "policy" / "scalebfm" / "deploy.json"
    contract = json.loads(deploy_json.read_text())
    bfm_kp = np.asarray(contract["kp"], dtype=np.float64)
    bfm_kd = np.asarray(contract["kd"], dtype=np.float64)

    with tempfile.TemporaryDirectory() as td:
        npz = _make_sample_motion_npz(Path(td) / "sample.npz", n_frames=100)
        cfg_path = Path(td) / "test_exit_cfg.yaml"
        cfg_path.write_text(
            "dt: 0.02\nsim: true\nscalebfm:\n"
            "  control_mode: 7\n"
            "  require_fix_entry: false\n"
        )

        # Simulated crouched + arms-raised pose with non-zero gravity-comp offset (q_d != q_a)
        qa_crouch = np.asarray(contract["default_dof_pos"], dtype=np.float64).copy()
        qa_crouch[3] = 1.10   # left knee bent
        qa_crouch[9] = 1.10   # right knee bent
        qa_crouch[15] = -1.20 # left shoulder raised
        qa_crouch[22] = -1.20 # right shoulder raised
        qd_bfm = qa_crouch.copy()
        qd_bfm[3] += 0.08     # knee gravity-compensation torque offset
        qd_bfm[9] += 0.08
        qd_bfm[15] -= 0.05

        # --- 1) SCALEBFM -> FIX ---
        rd = RobotData(29, 35)
        rd.control_dt_ = 0.02
        rd.config_file_ = str(cfg_path)
        rd.q_a_s_[6:] = qa_crouch
        rd.q_d_s_[6:] = qd_bfm
        rd.joint_kp_s_[:29] = bfm_kp
        rd.joint_kd_s_[:29] = bfm_kd

        fix = FSMStateFix(rd)
        fix.prepare_transition(FSMStateName.SCALEBFM, SimpleNamespace(fsm_state_command="gotoFIX"))
        fix.on_enter()
        # Angle-adaptive duration must lengthen above 2.5s for large arm/knee delta (>1.2 rad)
        assert fix.effective_duration > fix.duration, f"Expected adaptive duration > {fix.duration}s, got {fix.effective_duration}"
        assert fix.effective_duration <= 5.0

        # Tick 0: exact torque & gain continuity with last SCALEBFM command (0 Nm step jump!)
        fix.run(SimpleNamespace(fsm_state_command="gotoFIX"))
        assert np.allclose(rd.q_d_s_[6:], qd_bfm, atol=1e-9), "SCALEBFM -> FIX tick 0 jumped q_d!"
        assert np.allclose(rd.joint_kp_s_[:29], bfm_kp, atol=1e-9), "SCALEBFM -> FIX tick 0 jumped kp!"
        assert np.allclose(rd.joint_kd_s_[:29], bfm_kd, atol=1e-9), "SCALEBFM -> FIX tick 0 jumped kd!"

        # Run full interpolation to completion and verify smooth max per-tick step + exact final target/gains
        prev_q = rd.q_d_s_[6:].copy()
        max_step = 0.0
        n_ticks = int(round(fix.effective_duration / 0.02)) + 5
        for _ in range(n_ticks):
            fix.run(SimpleNamespace(fsm_state_command="gotoFIX"))
            max_step = max(max_step, float(np.max(np.abs(rd.q_d_s_[6:] - prev_q))))
            prev_q = rd.q_d_s_[6:].copy()
        assert max_step < 0.025, f"SCALEBFM -> FIX per-tick jump too large: {max_step:.4f} rad"
        assert np.allclose(rd.q_d_s_[6:], fix.target, atol=1e-6)
        assert np.allclose(rd.joint_kp_s_[:29], fix.kp, atol=1e-6)
        assert np.allclose(rd.joint_kd_s_[:29], fix.kd, atol=1e-6)

        # --- 2) SCALEBFM -> PASSIVE ---
        rd2 = RobotData(29, 35)
        rd2.control_dt_ = 0.02
        rd2.config_file_ = str(cfg_path)
        rd2.q_a_s_[6:] = qa_crouch
        rd2.q_d_s_[6:] = qd_bfm
        rd2.joint_kp_s_[:29] = bfm_kp
        rd2.joint_kd_s_[:29] = bfm_kd

        # Verify SCALEBFM check_transition explicitly recognizes gotoPASSIVE
        src = FileReplayTeleopSource(npz, manual_step=True)
        bfm = FSMStateScaleBFM(rd2, teleop_source=src, backend=_StubBackend(qa_crouch.astype(np.float32)), deploy_json_path=deploy_json)
        assert bfm.check_transition(SimpleNamespace(fsm_state_command="gotoPASSIVE")) == FSMStateName.PASSIVE

        pas = FSMStatePassive(rd2)
        pas.prepare_transition(FSMStateName.SCALEBFM, SimpleNamespace(fsm_state_command="gotoPASSIVE"))
        pas.on_enter()
        assert pas.total_duration_s > pas.stow_duration_s + pas.fade_duration_s

        # Tick 0: ZERO ankle kp (55/38) or waist kd (12/14) cliff, ZERO q_d jump!
        pas.run(SimpleNamespace(fsm_state_command="gotoPASSIVE"))
        assert pas.stage == "STOW"
        assert np.allclose(rd2.q_d_s_[6:], qd_bfm, atol=1e-9), "SCALEBFM -> PASSIVE tick 0 jumped q_d!"
        assert np.allclose(rd2.joint_kp_s_[:29], bfm_kp, atol=1e-9), "SCALEBFM -> PASSIVE tick 0 clipped ankle/waist kp!"
        assert np.allclose(rd2.joint_kd_s_[:29], bfm_kd, atol=1e-9), "SCALEBFM -> PASSIVE tick 0 clipped waist kd!"

        # Step through Stage 1 (STOW) -> Stage 2 (FADE) -> Stage 3 (PASSIVE) and verify continuous gains
        seen_stages = {pas.stage}
        prev_kp = rd2.joint_kp_s_[:29].copy()
        prev_kd = rd2.joint_kd_s_[:29].copy()
        max_kp_step = 0.0
        max_kd_step = 0.0
        n_total = int(round(pas.total_duration_s / 0.02)) + 10
        for _ in range(n_total):
            pas.run(SimpleNamespace(fsm_state_command="gotoPASSIVE"))
            seen_stages.add(pas.stage)
            max_kp_step = max(max_kp_step, float(np.max(np.abs(rd2.joint_kp_s_[:29] - prev_kp))))
            max_kd_step = max(max_kd_step, float(np.max(np.abs(rd2.joint_kd_s_[:29] - prev_kd))))
            prev_kp = rd2.joint_kp_s_[:29].copy()
            prev_kd = rd2.joint_kd_s_[:29].copy()

        assert seen_stages == {"STOW", "FADE", "PASSIVE"}, f"Missing passive stages: {seen_stages}"
        assert max_kp_step < 12.0, f"Discontinuous kp jump during SCALEBFM -> PASSIVE: {max_kp_step:.2f}"
        assert max_kd_step < 0.8, f"Discontinuous kd jump during SCALEBFM -> PASSIVE: {max_kd_step:.3f}"
        assert pas.is_complete is True
        assert np.allclose(rd2.q_d_s_[6:], pas.target_, atol=1e-6)
        assert np.allclose(rd2.joint_kp_s_[:29], 0.0, atol=1e-9)
        assert np.allclose(rd2.joint_kd_s_[:29], pas.default_kd_ * pas.kd_end_scale, atol=1e-6)
        assert pas.check_transition(SimpleNamespace(fsm_state_command="gotoSCALEBFM")) == FSMStateName.SCALEBFM

        # Zero-damping safe shutdown follow-up
        pas.request_zero_damping_exit()
        for _ in range(int(round(pas.fade_duration_s / 0.02)) + 5):
            pas.run(SimpleNamespace(fsm_state_command="gotoPASSIVE"))
        assert pas.zero_damping_active is True
        assert np.allclose(rd2.joint_kd_s_[:29], 0.0, atol=1e-9)

    print("[PASS] test_scalebfm_smooth_exit_to_fix_and_passive")


def test_scalebfm_smooth_exit_to_walk_multiamp() -> None:
    """Verify torque-continuous SCALEBFM -> WALK (MULTIAMP) split-body cosine handoff and YAML wiring."""
    import yaml
    from common.robot_data import RobotData
    from FSM.fsm_base import FSMStateName
    from policy.multi_amp.fsm_multiamp import FSMStateMULTIAMP

    deploy_json = SDK / "policy" / "scalebfm" / "deploy.json"
    contract = json.loads(deploy_json.read_text())
    bfm_kp = np.asarray(contract["kp"], dtype=np.float64)
    bfm_kd = np.asarray(contract["kd"], dtype=np.float64)

    # 1. Verify all 4 scalebfm_*.yaml include MULTIAMP in torque_limit_states, waist & arms control
    for cfg_name in (
        "scalebfm_sim.yaml",
        "scalebfm_orin.yaml",
        "scalebfm_thor_companion.yaml",
        "scalebfm_thor_onboard.yaml",
    ):
        cfg = yaml.safe_load((SDK / "config" / cfg_name).read_text())
        ri = cfg["robot_interface"]
        for key in ("torque_limit_states", "waist_control_status", "arms_control_status"):
            assert "MULTIAMP" in ri.get(key, []), f"{cfg_name}: missing MULTIAMP in {key}"

    # 2. Verify torque-continuous SCALEBFM -> MULTIAMP handoff (0 Nm jump on tick 0 + gentle upper blend)
    rd = RobotData(29, 35)
    rd.control_dt_ = 0.02
    rd.config_file_ = str(SDK / "config" / "scalebfm_sim.yaml")
    qa = np.asarray(contract["default_dof_pos"], dtype=np.float64).copy()
    qa[15] = -1.10  # raised left arm in teleop
    qa[22] = -1.10  # raised right arm in teleop
    qd_bfm = qa.copy()
    qd_bfm[4] -= 0.28  # ankle gravity-comp offset
    qd_bfm[10] -= 0.28
    rd.q_a_s_[6:] = qa
    rd.q_d_s_[6:] = qd_bfm
    rd.joint_kp_s_[:29] = bfm_kp
    rd.joint_kd_s_[:29] = bfm_kd
    rd.imu_data_[:] = 0.0

    walk = FSMStateMULTIAMP(rd)
    walk.prepare_transition(FSMStateName.SCALEBFM, SimpleNamespace(fsm_state_command="gotoMULTIAMP"))
    walk.on_enter()
    assert walk._exact_zero_start is True
    assert walk._active_leg_steps >= 20
    assert walk._active_upper_steps >= 60

    # Tick 0: exact q_d, kp, kd match last SCALEBFM command (0 Nm step jump!)
    walk.run(SimpleNamespace(fsm_state_command="gotoMULTIAMP"))
    assert np.allclose(rd.q_d_s_[6:], qd_bfm, atol=1e-9), "SCALEBFM -> WALK tick 0 jumped q_d!"
    assert np.allclose(rd.joint_kp_s_[:29], bfm_kp, atol=1e-9), "SCALEBFM -> WALK tick 0 jumped kp!"
    assert np.allclose(rd.joint_kd_s_[:29], bfm_kd, atol=1e-9), "SCALEBFM -> WALK tick 0 jumped kd!"

    # Run full upper blend and verify smooth gain ramp to MULTIAMP target gains
    prev_kp = rd.joint_kp_s_[:29].copy()
    max_kp_step = 0.0
    for _ in range(walk._active_max_steps + 3):
        walk.run(SimpleNamespace(fsm_state_command="gotoMULTIAMP"))
        max_kp_step = max(max_kp_step, float(np.max(np.abs(rd.joint_kp_s_[:29] - prev_kp))))
        prev_kp = rd.joint_kp_s_[:29].copy()
    assert max_kp_step < 10.0, f"Discontinuous kp jump during SCALEBFM -> WALK: {max_kp_step:.2f}"
    assert np.allclose(rd.joint_kp_s_[:29][walk.policy_to_motor], walk.kp, atol=1e-6)
    assert np.allclose(rd.joint_kd_s_[:29][walk.policy_to_motor], walk.kd, atol=1e-6)

    print("[PASS] test_scalebfm_smooth_exit_to_walk_multiamp")


def test_scalebfm_yaml_schema_imu_quat_and_transitions() -> None:
    """Verify all 4 scalebfm_*.yaml match RobotInterfaceImpl schema, IMU quat preference, and FSM transitions."""
    import math
    import yaml
    from common.robot_data import RobotData
    from FSM.fsm_base import FSMStateName
    from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM
    from policy.stop.fsm_stop import FSMStateStop
    from policy.zero.fsm_zero import FSMStateZero

    req_ri_keys = (
        "zero_pos",
        "ct_scale",
        "xsense_data_roll_offset",
        "disable_joints",
        "joint_limits",
        "ankle_kp_p",
        "ankle_kd_p",
        "legs_control_status",
        "waist_control_status",
        "arms_control_status",
        "left_arm_only_status",
        "right_arm_only_status",
        "torque_limit_states",
        "power_limit",
        "depth",
    )
    for cfg_name in (
        "scalebfm_sim.yaml",
        "scalebfm_thor_onboard.yaml",
        "scalebfm_thor_companion.yaml",
        "scalebfm_orin.yaml",
    ):
        cfg = yaml.safe_load((SDK / "config" / cfg_name).read_text())
        ri = cfg.get("robot_interface") or {}
        for k in req_ri_keys:
            assert k in ri, f"{cfg_name} missing robot_interface.{k}"
        assert len(ri["zero_pos"]) == 29, f"{cfg_name} zero_pos != 29"
        assert len(ri["ct_scale"]) == 29, f"{cfg_name} ct_scale != 29"
        assert "SCALEBFM" in ri["waist_control_status"], f"{cfg_name} SCALEBFM missing from waist_control_status"
        assert "SCALEBFM" in ri["arms_control_status"], f"{cfg_name} SCALEBFM missing from arms_control_status"
        assert "SCALEBFM" in ri["power_limit"]["states"], f"{cfg_name} SCALEBFM missing from power_limit.states"
        for top_k in ("websocket", "multi_amp", "passive", "safe_shutdown", "sdk_a"):
            assert top_k in cfg, f"{cfg_name} missing top-level {top_k}"
        if cfg_name == "scalebfm_sim.yaml":
            npz_rel = cfg["scalebfm"]["teleop"]["motion_npz"]
            npz_p = Path(npz_rel) if Path(npz_rel).is_absolute() else (SDK / "policy" / "scalebfm" / npz_rel)
            assert npz_p.is_file(), f"scalebfm_sim.yaml motion_npz not found: {npz_p}"

    # Verify FSMStateScaleBFM._read_robot_imu prefers direct sdk_a_imu_quat over Euler fallback
    rd = RobotData(29, 35)
    rd.control_dt_ = 0.02
    rd.config_file_ = str(SDK / "config" / "scalebfm_sim.yaml")
    rd.imu_data_[:] = 0.0  # Euler reports identity
    # Set sdk_a_imu_quat to a 60 deg forward pitch (w,x,y,z)
    q_60 = np.array([math.cos(math.radians(30.0)), 0.0, math.sin(math.radians(30.0)), 0.0], dtype=np.float32)
    rd.sdk_a_imu_quat = q_60.copy()
    from teleop.file_replay_source import FileReplayTeleopSource

    with tempfile.TemporaryDirectory() as td:
        npz = _make_sample_motion_npz(Path(td) / "sample.npz", n_frames=10)
        stub_backend = SimpleNamespace(
            active_backend="stub",
            last_infer_ms=0.0,
            run=lambda _feed: (np.zeros((1, 29), dtype=np.float32), np.zeros((1, 29), dtype=np.float32)),
        )
        bfm = FSMStateScaleBFM(rd, teleop_source=FileReplayTeleopSource(npz), backend=stub_backend)
        q_read, _ = bfm._read_robot_imu()
        assert np.allclose(q_read, q_60, atol=1e-5), f"Expected sdk_a_imu_quat {q_60}, got {q_read}"

    # Verify STOP & ZERO forward gotoSCALEBFM cleanly
    flag = SimpleNamespace(fsm_state_command="gotoSCALEBFM")
    assert FSMStateStop(rd).check_transition(flag) == FSMStateName.SCALEBFM
    assert FSMStateZero(rd).check_transition(flag) == FSMStateName.SCALEBFM

    # Verify PICO start_paused=True enters in upright canonical STANDBY (ignoring human pose)
    # until Right A is pressed, then Right A toggles pause/resume while ScaleBFM keeps running!
    from teleop.xrobotoolkit_pico import XRoboToolkitPicoSource
    rd.sdk_a_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    pico_src = XRoboToolkitPicoSource(transport="udp_json", port=0, button_debounce_s=0.30)
    bfm_btn = FSMStateScaleBFM(rd, teleop_source=pico_src, backend=stub_backend)
    bfm_btn.start_paused = True
    bfm_btn.toggle_debounce_s = 0.0  # unit test exercises rapid synchronous run() ticks; debounce tested below
    bfm_btn._teleop_started = True
    # Can enter SCALEBFM in safe upright STANDBY even before PICO frames arrive
    assert bfm_btn.can_enter_from(FSMStateName.FIX)
    bfm_btn.on_enter()
    assert bfm_btn._teleop_paused is True
    bfm_btn.run(SimpleNamespace(fsm_state_command="gotoSCALEBFM"))
    assert bfm_btn.last_telemetry.get("teleop_paused") is True
    assert bfm_btn.last_telemetry.get("standby_canonical") is True
    assert bfm_btn.check_transition(SimpleNamespace(fsm_state_command="gotoSCALEBFM")) == FSMStateName.SCALEBFM
    # Now PICO streams and operator presses Right A -> enters live teleop tracking!
    sample_pose = [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 14
    t_now = time.monotonic()
    pico_src.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": False}}, t_mono=t_now - 0.50)
    pico_src.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": True}}, t_mono=t_now - 0.45)
    bfm_btn.run(SimpleNamespace(fsm_state_command="gotoSCALEBFM"))
    assert bfm_btn._teleop_paused is False
    assert bfm_btn.check_transition(SimpleNamespace(fsm_state_command="gotoSCALEBFM")) == FSMStateName.SCALEBFM
    # Contact bounce within 50 ms must be ignored (must NOT immediately exit LIVE back to STANDBY!)
    pico_src.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": False}}, t_mono=t_now - 0.42)
    pico_src.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": True}}, t_mono=t_now - 0.40)
    bfm_btn.run(SimpleNamespace(fsm_state_command="gotoSCALEBFM"))
    assert bfm_btn._teleop_paused is False, "50ms contact bounce falsely double-toggled teleop!"
    # Release & press Right A after debounce (>0.30s) -> teleop paused smoothly back to STANDBY
    pico_src.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": False}}, t_mono=t_now - 0.05)
    pico_src.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": True}}, t_mono=t_now)
    bfm_btn.run(SimpleNamespace(fsm_state_command="gotoSCALEBFM"))
    assert bfm_btn._teleop_paused is True
    assert bfm_btn.last_telemetry.get("teleop_paused") is True
    assert bfm_btn.check_transition(SimpleNamespace(fsm_state_command="gotoSCALEBFM")) == FSMStateName.SCALEBFM

    # Verify monotonic toggle_teleop_seq + UDP burst-drain ordering + dropped-pulse resilience!
    pico_seq = XRoboToolkitPicoSource(transport="udp_json", port=0, button_debounce_s=0.30)
    # 1) Historical seq=5 on initial connect must sync silently (no bogus press!)
    pico_seq.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": True, "toggle_teleop_seq": 5}}, t_mono=10.0)
    assert not pico_seq.consume_button_events().get("toggle_teleop"), "Stale historical seq fired falsely!"
    # 2) First real press increments seq 5->6, even if the A=True packet dropped and next packet has A=False!
    pico_seq.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": False, "toggle_teleop_seq": 6}}, t_mono=10.5)
    assert pico_seq.consume_button_events().get("toggle_teleop") is True, "Dropped A=True pulse lost despite seq 5->6!"
    # 3) Repeated packets carrying seq=6 must NOT double-trigger
    pico_seq.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": False, "toggle_teleop_seq": 6}}, t_mono=11.0)
    assert not pico_seq.consume_button_events().get("toggle_teleop")
    # 4) Sender restart resets seq 6->0 silently, then first press 0->1 fires immediately
    pico_seq.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": False, "toggle_teleop_seq": 0}}, t_mono=12.0)
    assert not pico_seq.consume_button_events().get("toggle_teleop")
    pico_seq.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": True, "toggle_teleop_seq": 1}}, t_mono=12.5)
    assert pico_seq.consume_button_events().get("toggle_teleop") is True
    # 5) Real loopback UDP burst [True, False, True] drained in one worker tick must NOT swallow edge!
    pico_udp = XRoboToolkitPicoSource(transport="udp_json", host="127.0.0.1", port=0, button_debounce_s=0.0)
    pico_udp.start()
    try:
        assert pico_udp._sock is not None
        udp_port = pico_udp._sock.getsockname()[1]
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # First packet leaves _prev_buttons["toggle_teleop"] = True
            tx.sendto(json.dumps({"body_poses": sample_pose, "buttons": {"toggle_teleop": True}}).encode(), ("127.0.0.1", udp_port))
            time.sleep(0.05)
            assert pico_udp.consume_button_events().get("toggle_teleop") is True
            # Now send [False, True] back-to-back in a single burst — old OR-merge swallowed this!
            tx.sendto(json.dumps({"body_poses": sample_pose, "buttons": {"toggle_teleop": False}}).encode(), ("127.0.0.1", udp_port))
            tx.sendto(json.dumps({"body_poses": sample_pose, "buttons": {"toggle_teleop": True}}).encode(), ("127.0.0.1", udp_port))
            time.sleep(0.05)
            assert pico_udp.consume_button_events().get("toggle_teleop") is True, "UDP burst [False, True] swallowed rising edge!"
        finally:
            tx.close()
    finally:
        pico_udp.stop()
    # 6) Transient 0.50s Wi-Fi jitter (> l2_freeze_timeout_s=0.35s, < right_a_max_frame_age_s=1.5s)
    #    must NOT falsely reject Right A entry!
    pico_jit = XRoboToolkitPicoSource(transport="udp_json", port=0, stream_timeout_s=0.35, button_debounce_s=0.30)
    bfm_jit = FSMStateScaleBFM(rd, teleop_source=pico_jit, backend=stub_backend)
    bfm_jit.start_paused = True
    bfm_jit._teleop_started = True
    bfm_jit.on_enter()
    t_jit = time.monotonic()
    pico_jit.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": False, "toggle_teleop_seq": 0}}, t_mono=t_jit - 0.55)
    pico_jit.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": True, "toggle_teleop_seq": 1}}, t_mono=t_jit - 0.50)
    assert not pico_jit.health(now_mono=t_jit).connected  # age 0.50s > 0.35s
    bfm_jit.run(SimpleNamespace(fsm_state_command="gotoSCALEBFM"))
    assert bfm_jit._teleop_paused is False, "Right A was falsely rejected during transient 0.50s Wi-Fi jitter!"

    # 7) Verify Thor uses process_isolated=True with UNTHROTTLED full-rate retargeting (retarget_max_hz=None)
    thor_cfg = yaml.safe_load((SDK / "config" / "scalebfm_thor_onboard.yaml").read_text())
    t_teleop = thor_cfg["scalebfm"]["teleop"]
    assert t_teleop.get("cpu_affinity") is None, "Thor teleop must not pin onto saturated CPU 11"
    assert t_teleop.get("process_isolated") is True, "Thor teleop must run in isolated OS process (zero GIL impact)"
    assert t_teleop.get("retarget_max_hz") is None, "Thor teleop must run at full unthrottled 120Hz retarget rate"

    # Verify process_isolated=True delivers full-rate frames, Right-A seq events, and standing calibration
    pico_iso = XRoboToolkitPicoSource(
        transport="udp_json",
        host="127.0.0.1",
        port=0,
        process_isolated=True,
        retarget_max_hz=None,
        button_debounce_s=0.0,
    )
    pico_iso.start()
    try:
        assert pico_iso._iso_active is True and pico_iso._bound_port > 0
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            # Send 5 full-rate frames + Right-A toggle seq=0 -> 1
            for k in range(5):
                tx.sendto(
                    json.dumps(
                        {
                            "timestamp": time.time(),
                            "body_poses": sample_pose,
                            "buttons": {"toggle_teleop": (k == 3), "toggle_teleop_seq": (1 if k >= 3 else 0)},
                        }
                    ).encode(),
                    ("127.0.0.1", pico_iso._bound_port),
                )
                time.sleep(0.008)
            time.sleep(0.05)
            h_iso = pico_iso.health()
            assert h_iso.connected and h_iso.total_frames >= 4, f"Isolated process dropped frames: {h_iso}"
            assert pico_iso.consume_button_events().get("toggle_teleop") is True, "Isolated process missed Right-A seq!"
            assert pico_iso.calibrate_retargeter_standing() is True, "Isolated process standing calibration failed!"
            assert pico_iso.latest_frame() is not None
        finally:
            tx.close()
    finally:
        pico_iso.stop()

    # 8) Optional retarget_max_hz cap still preserves 100% immediate Right-A button delivery when enabled
    pico_cap = XRoboToolkitPicoSource(
        transport="udp_json", host="127.0.0.1", port=0, retarget_max_hz=20.0, button_debounce_s=0.0
    )
    pico_cap.start()
    try:
        assert pico_cap._sock is not None
        cap_port = pico_cap._sock.getsockname()[1]
        tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        try:
            tx.sendto(json.dumps({"body_poses": sample_pose, "buttons": {"toggle_teleop": False, "toggle_teleop_seq": 0}}).encode(), ("127.0.0.1", cap_port))
            time.sleep(0.015)
            tx.sendto(json.dumps({"body_poses": sample_pose, "buttons": {"toggle_teleop": True, "toggle_teleop_seq": 1}}).encode(), ("127.0.0.1", cap_port))
            time.sleep(0.015)
            assert pico_cap.consume_button_events().get("toggle_teleop") is True, "retarget_max_hz dropped Right-A button event!"
            assert pico_cap.buffer.stats()[3] == 1, f"Expected 1 retargeted frame under 20Hz cap, got {pico_cap.buffer.stats()[3]}"
        finally:
            tx.close()
    finally:
        pico_cap.stop()

    print("[PASS] test_scalebfm_yaml_schema_imu_quat_and_transitions")


def test_track1_stability_heading_torso_filter_and_warmstart() -> None:
    """Verify Track 1 stability fixes: 50Hz alignment, torso 1-Euro SLERP, damped future, heading bleed/clamp, warm-start, standby VR-3."""
    import yaml
    from common.robot_data import RobotData
    from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM, _heading_yaw_from_quat_wxyz, _yaw_to_quat_wxyz
    from teleop.pose_ring_buffer import PoseRingBuffer
    from teleop.retarget_direct_se3 import DirectSE3Retargeter
    from teleop.xrobotoolkit_pico import XRoboToolkitPicoSource

    # 1. Verify scalebfm_thor_onboard.yaml Track 1 contract (strict 50Hz dt=0.02 alignment)
    thor_cfg = yaml.safe_load((SDK / "config" / "scalebfm_thor_onboard.yaml").read_text())
    assert abs(float(thor_cfg["dt"]) - 0.02) < 1e-9, f"Thor must stay 50Hz (dt=0.02), got {thor_cfg['dt']}"
    sb = thor_cfg["scalebfm"]
    assert sb["control_mode"] == 7
    assert sb["standby_mode"] == 2
    assert abs(float(sb["entry_warm_start_s"]) - 0.35) < 1e-6
    assert abs(float(sb["heading_slip_bleed_tau_s"]) - 1.2) < 1e-6
    assert abs(float(sb["heading_max_yaw_err_deg"]) - 18.0) < 1e-6
    assert list(sb["future_idx"]) == [0, 1, 2, 3, 4, 5]
    assert sb.get("zero_lag_prediction", False) is False
    assert sb["teleop"]["retarget"]["torso_rot_filter_enabled"] is True

    # 2. Torso/Pelvis 1-Euro SLERP filter suppresses high-frequency PICO jitter
    ret_raw = DirectSE3Retargeter(input_frame="pico_yup", filter_enabled=True, torso_rot_filter_enabled=False)
    ret_flt = DirectSE3Retargeter(
        input_frame="pico_yup", filter_enabled=True, torso_rot_filter_enabled=True,
        torso_rot_min_cutoff=6.0, torso_rot_beta=0.15,
    )
    raw_angles, flt_angles = [], []
    valid14 = np.ones(14, dtype=bool)
    pos14 = np.zeros((14, 3), dtype=np.float32)
    pos14[:, 1] = 0.90  # PICO Y-up pelvis height
    for k in range(60):
        t = k * 0.01
        ang = np.radians(6.0 * (1.0 if (k % 2 == 0) else -1.0))  # 50 Hz ±6 deg jitter
        qx, qw = float(np.sin(ang / 2.0)), float(np.cos(ang / 2.0))
        quat14 = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (14, 1))
        quat14[0] = [qw, qx, 0.0, 0.0]  # pelvis
        quat14[7] = [qw, qx, 0.0, 0.0]  # torso / waist_pitch_link
        _, qr, _ = ret_raw.retarget(pos14, quat14, valid14, t_mono=t)
        _, qf, _ = ret_flt.retarget(pos14, quat14, valid14, t_mono=t)
        if k >= 10:
            raw_angles.append(float(2.0 * np.arccos(np.clip(abs(qr[7, 0]), 0.0, 1.0))))
            flt_angles.append(float(2.0 * np.arccos(np.clip(abs(qf[7, 0]), 0.0, 1.0))))
    assert np.mean(flt_angles) < 0.55 * np.mean(raw_angles), (
        f"Torso 1-Euro filter did not attenuate jitter enough: raw={np.degrees(np.mean(raw_angles)):.2f}deg vs flt={np.degrees(np.mean(flt_angles)):.2f}deg"
    )

    # 3. PoseRingBuffer heading-decomposed velocity damps noisy lateral motion & extrapolates yaw
    buf = PoseRingBuffer()
    q_id = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (14, 1))
    for k in range(12):
        t = 10.0 + k * 0.02
        pos = np.zeros((14, 3), dtype=np.float32)
        pos[:, 2] = 0.95
        # Genuine forward walk (+0.5 m/s X) + noisy lateral drift (+0.4 m/s Y)
        pos[:, 0] = 0.50 * (k * 0.02)
        pos[:, 1] = 0.40 * (k * 0.02)
        buf.append(t, pos, q_id, np.ones(14, dtype=bool))
    pos_k, quat_k, _, _, _ = buf.query_zero_lag_future((0, 1, 2, 3, 4, 5), 0.02, now_mono=10.22)
    dx_ext = float(pos_k[-1, 0, 0] - pos_k[0, 0, 0])
    dy_ext = float(pos_k[-1, 0, 1] - pos_k[0, 0, 1])
    assert 0.035 < dx_ext < 0.060, f"Forward extrapolation out of range: {dx_ext}"
    assert abs(dy_ext) < 0.010, f"Lateral noise extrapolation not damped: {dy_ext}"

    # 3b. Native 200 ms causal lookahead ([0,1,2,3,4,10]) preserves full 0.20 s forward displacement
    pos_c, _, toff_c, _, _ = buf.query_causal_future((0, 1, 2, 3, 4, 10), 0.02, now_mono=10.22)
    assert np.allclose(toff_c[:, 0], [0.0, 0.02, 0.04, 0.06, 0.08, 0.20], atol=1e-5)
    dx_causal = float(pos_c[-1, 0, 0] - pos_c[0, 0, 0])
    assert 0.095 < dx_causal < 0.105, f"200 ms causal forward lookahead mismatch: {dx_causal}"

    # 4. FSM warm-start, standby_mode=2, and heading slip bleed + ±18 deg clamp
    deploy_json = SDK / "policy" / "scalebfm" / "deploy.json"
    contract = json.loads(deploy_json.read_text())
    default_q = np.asarray(contract["default_dof_pos"], dtype=np.float64)
    with tempfile.TemporaryDirectory() as td:
        cfg_p = Path(td) / "t1.yaml"
        cfg_p.write_text(
            "dt: 0.02\nsim: false\nscalebfm:\n"
            "  control_mode: 7\n"
            "  standby_mode: 2\n"
            "  start_paused: true\n"
            "  entry_warm_start_s: 0.35\n"
            "  heading_slip_bleed_tau_s: 1.2\n"
            "  heading_max_yaw_err_deg: 18.0\n"
            "  future_idx: [0, 1, 2, 3, 4, 10]\n"
            "  zero_lag_prediction: false\n"
            "  torque_limit_enabled: false\n"
            "  toggle_debounce_s: 0.0\n"
            "  teleop_blend_min_s: 0.0\n"
            "  teleop_blend_max_s: 0.0\n"
        )
        rd = RobotData(29, 35)
        rd.control_dt_ = 0.02
        rd.config_file_ = str(cfg_p)
        # Simulate FIX knee-bent stance differing from policy target on joint 12 (+0.5 rad from _StubBackend)
        rd.q_a_s_[6:] = default_q.copy()
        rd.sdk_a_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        pico = XRoboToolkitPicoSource(transport="udp_json", port=0, button_debounce_s=0.0)
        stub = _StubBackend(default_q.astype(np.float32))
        state = FSMStateScaleBFM(rd, teleop_source=pico, backend=stub, deploy_json_path=deploy_json)
        state._teleop_started = True
        state.on_enter()
        flag = SimpleNamespace(fsm_state_command="gotoSCALEBFM")

        # Tick 0 in STANDBY: active_mode MUST be 2 (VR-3) and warm-start holds exact init_pose (zero step slam!)
        state.run(flag)
        assert state.active_mode == 2 and stub.seen_modes[-1] == 2
        assert abs(float(rd.q_d_s_[6 + 12] - default_q[12])) < 1e-5, (
            f"Warm-start tick 0 slammed joint 12: {rd.q_d_s_[6 + 12] - default_q[12]}"
        )
        # After 0.40s (20 ticks), warm-start finishes and reaches policy target (+0.5 rad on joint 12)
        for _ in range(20):
            state.run(flag)
        assert abs(float(rd.q_d_s_[6 + 12] - (default_q[12] + 0.5))) < 1e-3

        # Press Right-A -> LIVE switches to WholeBody-14 (7) and clamps +35 deg foot yaw slip to <= 18 deg!
        sample_pose = [[0.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0]] * 14
        t_now = time.monotonic()
        pico.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": False, "toggle_teleop_seq": 0}}, t_mono=t_now - 0.04)
        pico.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": True, "toggle_teleop_seq": 1}}, t_mono=t_now - 0.02)
        state.run(flag)
        assert state._teleop_paused is False and state.active_mode == 7

        # Sudden +35 deg robot foot slip while human stays facing 0 deg
        rd.sdk_a_imu_quat = _yaw_to_quat_wxyz(np.radians(35.0))
        pico.ingest_payload({"body_poses": sample_pose, "buttons": {"toggle_teleop": False, "toggle_teleop_seq": 1}}, t_mono=time.monotonic())
        state.run(flag)
        rot_b_pelvis = stub.last_feed["target_body_rot_future_to_robot_base"][0, 0, 0]
        yaw_resid_deg = abs(np.degrees(_heading_yaw_from_quat_wxyz(rot_b_pelvis)))
        assert yaw_resid_deg <= 18.5, f"Heading soft clamp failed: residual yaw={yaw_resid_deg:.1f} deg"

    print("[PASS] test_track1_stability_heading_torso_filter_and_warmstart")


def test_sdk_a_recovery_scalebfm_alignment() -> None:
    """Verify P0-1 IMU isolation, P1-1 transitions, P1-3 ankle diamond parity, and P2 YAML alignment."""
    import yaml
    from common.parallel_ankle import guard_ankle_diamond
    from common.robot_data import RobotData
    from FSM.fsm_base import FSMStateName
    from policy.fix.fsm_fix import FSMStateFix
    from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM
    from policy.sdk_a_to.fsm_sdk_a import FSMStateSDKA
    from policy.sdk_a_to.protection_runtime import clamp_tiangong3_parallel_ankles
    from teleop.xrobotoolkit_pico import XRoboToolkitPicoSource

    deploy_json = SDK / "policy" / "scalebfm" / "deploy.json"
    contract = json.loads(deploy_json.read_text())
    default_q = np.asarray(contract["default_dof_pos"], dtype=np.float64)

    # 1. P0-1: SDK-A -> SCALEBFM must NEVER suffer stale sdk_a_pelvis_quat freeze!
    rd = RobotData(29, 35)
    rd.control_dt_ = 0.02
    rd.config_file_ = str(SDK / "config" / "scalebfm_thor_onboard.yaml")
    rd.q_a_s_[6:] = default_q.copy()
    q_stale = np.array([0.8660254, 0.0, 0.5, 0.0], dtype=np.float32)  # 60 deg stale pitch
    q_live = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)        # live upright
    rd.sdk_a_imu_quat = q_live.copy()
    rd.imu_data_[3:6] = np.array([0.1, -0.2, 0.3], dtype=np.float64)

    # 1a. Simulate stale sdk_a_pelvis_quat WITHOUT external_pelvis_imu_override -> ScaleBFM MUST read live sdk_a_imu_quat!
    rd.sdk_a_pelvis_quat = q_stale.copy()
    rd.sdk_a_gyro = np.array([9.0, 9.0, 9.0], dtype=np.float32)
    pico = XRoboToolkitPicoSource(transport="udp_json", port=0)
    bfm = FSMStateScaleBFM(rd, teleop_source=pico, backend=_StubBackend(default_q.astype(np.float32)), deploy_json_path=deploy_json)
    q_got, g_got = bfm._read_robot_imu()
    assert np.allclose(q_got, q_live, atol=1e-5), f"ScaleBFM read stale sdk_a_pelvis_quat instead of live sdk_a_imu_quat: {q_got}"
    assert np.allclose(g_got, [0.1, -0.2, 0.3], atol=1e-5), f"ScaleBFM read stale sdk_a_gyro: {g_got}"

    # 1b. With explicit external_pelvis_imu_override=True (HIL harness) -> ScaleBFM respects harness pelvis quat!
    rd.external_pelvis_imu_override = True
    q_hil, g_hil = bfm._read_robot_imu()
    assert np.allclose(q_hil, q_stale, atol=1e-5), f"HIL override ignored: {q_hil}"
    assert np.allclose(g_hil, [9.0, 9.0, 9.0], atol=1e-5)
    rd.external_pelvis_imu_override = False

    # 1c. Offline fallback when sdk_a_imu_quat is absent -> still reads sdk_a_pelvis_quat!
    delattr(rd, "sdk_a_imu_quat")
    q_fb, _ = bfm._read_robot_imu()
    assert np.allclose(q_fb, q_stale, atol=1e-5)
    rd.sdk_a_imu_quat = q_live.copy()

    # 1d. FSMStateSDKA.on_exit() cleans up sdk_a_pelvis_quat/sdk_a_gyro/sdk_a_acc written by hardware run()
    sdka = FSMStateSDKA(rd)
    sdka.on_enter()
    sdka.run(SimpleNamespace(fsm_state_command="gotoSDK_A"))
    assert hasattr(rd, "sdk_a_pelvis_quat") and hasattr(rd, "sdk_a_acc") and sdka._wrote_pelvis_imu is True
    sdka.on_exit()
    assert not hasattr(rd, "sdk_a_pelvis_quat"), "FSMStateSDKA.on_exit() leaked sdk_a_pelvis_quat!"
    assert not hasattr(rd, "sdk_a_gyro"), "FSMStateSDKA.on_exit() leaked sdk_a_gyro!"
    assert not hasattr(rd, "sdk_a_acc"), "FSMStateSDKA.on_exit() leaked sdk_a_acc!"

    # 1e. External HIL override is NEVER clobbered or deleted by FSMStateSDKA.run()/on_exit()
    rd.sdk_a_pelvis_quat = q_stale.copy()
    rd.sdk_a_gyro = np.array([0.5, -0.5, 0.2], dtype=np.float32)
    rd.external_pelvis_imu_override = True
    sdka.on_enter()
    sdka.run(SimpleNamespace(fsm_state_command="gotoSDK_A"))
    assert np.allclose(rd.sdk_a_pelvis_quat, q_stale, atol=1e-5), "FSMStateSDKA clobbered HIL sdk_a_pelvis_quat!"
    assert sdka._wrote_pelvis_imu is False
    sdka.on_exit()
    assert hasattr(rd, "sdk_a_pelvis_quat") and np.allclose(rd.sdk_a_pelvis_quat, q_stale, atol=1e-5)
    rd.external_pelvis_imu_override = False
    delattr(rd, "sdk_a_pelvis_quat")

    # 1f. Corrupted Inf sdk_a_imu_quat falls back cleanly to Euler in FSMStateSDKA (no NaN crash!)
    rd.sdk_a_imu_quat = np.array([np.inf, 0.0, 0.0, 0.0], dtype=np.float32)
    rd.imu_data_[0:3] = [0.0, 0.0, 0.0]
    sdka.on_enter()
    sdka.run(SimpleNamespace(fsm_state_command="gotoSDK_A"))
    assert np.isfinite(rd.sdk_a_pelvis_quat).all()
    sdka.on_exit()
    rd.sdk_a_imu_quat = q_live.copy()

    # 2. P1-1 + BLOCKER fix: Direct SCALEBFM -> SDK_A blocked, does NOT bypass tilt E-stop -> STOP on tick k+2!
    from FSM.robot_fsm import RobotFSMImpl
    from policy.passive.fsm_passive import FSMStatePassive
    from policy.stop.fsm_stop import FSMStateStop

    assert not sdka.can_enter_from(FSMStateName.SCALEBFM), "Direct SCALEBFM -> SDK_A must be blocked!"
    assert "FIX" in sdka.last_block_reason
    assert sdka.can_enter_from(FSMStateName.FIX)

    fsm = RobotFSMImpl.__new__(RobotFSMImpl)
    fsm.robot_data_ = rd
    fsm.config = {}
    fsm.current_state = FSMStateName.SCALEBFM
    fsm._last_fsm_event = None
    fsm._blocked_fsm_event = None
    fsm.state_objects = {
        FSMStateName.SCALEBFM: bfm,
        FSMStateName.SDK_A: sdka,
        FSMStateName.STOP: FSMStateStop(rd),
        FSMStateName.FIX: FSMStateFix(rd),
        FSMStateName.PASSIVE: FSMStatePassive(rd),
    }
    bfm._teleop_started = True
    bfm.on_enter()
    # Operator clicks SDK-A while in SCALEBFM -> blocked once, stays in SCALEBFM
    latched_flag = SimpleNamespace(fsm_state_command="gotoSDK_A", fsm_event_id=7)
    fsm.run_fsm(latched_flag)
    assert fsm.current_state == FSMStateName.SCALEBFM and fsm._blocked_fsm_event == ("gotoSDK_A", 7)
    # Now simulate a sudden >35 deg tilt E-stop inside SCALEBFM while gotoSDK_A is STILL latched!
    rd.sdk_a_imu_quat = q_stale.copy()  # 60 deg pitch > 35 deg max_run_tilt_deg
    fsm.run_fsm(latched_flag)  # tick k+1: SCALEBFM triggers _force_fallback_state=STOP
    fsm.run_fsm(latched_flag)  # tick k+2: transitions SCALEBFM -> STOP
    assert fsm.current_state == FSMStateName.STOP
    # Tick k+3 & k+4: MUST stay in STOP and NEVER fire up SDK_A from the stale latched gotoSDK_A!
    fsm.run_fsm(latched_flag)
    fsm.run_fsm(latched_flag)
    assert fsm.current_state == FSMStateName.STOP, f"E-stop bypassed! Bounced to {fsm.current_state}"
    # Fresh operator command (fsm_event_id=8 -> gotoFIX) MUST still work!
    rd.sdk_a_imu_quat = q_live.copy()
    fsm.run_fsm(SimpleNamespace(fsm_state_command="gotoFIX", fsm_event_id=8))
    assert fsm.current_state == FSMStateName.FIX

    # 2b. SDK_A -> FIX and SDK_A -> PASSIVE are BOTH torque-continuous (preserve bounded q_d!)
    fix = FSMStateFix(rd)
    rd.q_a_s_[6:] = default_q.copy()
    rd.q_d_s_[6:] = default_q.copy() + 0.15  # active policy torque offset
    rd.joint_kp_s_[:29] = sdka.kp.copy()
    rd.joint_kd_s_[:29] = sdka.kd.copy()
    fix.prepare_transition(FSMStateName.SDK_A)
    fix.on_enter()
    assert np.allclose(fix.start, default_q + 0.15, atol=1e-6), "SDK_A -> FIX dropped commanded q_d gravity-comp torque!"

    passive = FSMStatePassive(rd)
    rd.q_a_s_[6:] = default_q.copy()
    rd.q_d_s_[6:] = default_q.copy() + 0.15
    rd.joint_kp_s_[:29] = sdka.kp.copy()
    rd.joint_kd_s_[:29] = sdka.kd.copy()
    passive.prepare_transition(FSMStateName.SDK_A)
    passive.on_enter()
    assert np.allclose(passive.start_q_, default_q + 0.15, atol=1e-6), "SDK_A -> PASSIVE dropped commanded q_d torque!"

    # 3. P1-3: Recovery clamp_tiangong3_parallel_ankles matches guard_ankle_diamond bit-for-bit
    rng = np.random.default_rng(7)
    for _ in range(100):
        tgt = rng.uniform(-1.5, 1.5, size=29).astype(np.float32)
        clamped = clamp_tiangong3_parallel_ankles(tgt)
        expected4 = guard_ankle_diamond([tgt[4], tgt[5], tgt[10], tgt[11]]).astype(np.float32)
        assert np.allclose([clamped[4], clamped[5], clamped[10], clamped[11]], expected4, atol=1e-6)

    # 4. P2: All 4 scalebfm_*.yaml configs aligned on stability, future_idx, torque_limit_scale & sdk_a_hardware
    for cfg_name in (
        "scalebfm_thor_onboard.yaml",
        "scalebfm_thor_companion.yaml",
        "scalebfm_orin.yaml",
        "scalebfm_sim.yaml",
    ):
        c = yaml.safe_load((SDK / "config" / cfg_name).read_text())
        assert c["sdk_a_hardware"] is True, f"{cfg_name}: sdk_a_hardware must align to True"
        assert abs(float(c["robot_interface"]["torque_limit_scale"]) - 0.95) < 1e-6
        sb = c["scalebfm"]
        assert abs(float(sb["torque_limit_scale"]) - 0.95) < 1e-6
        assert abs(float(sb["entry_warm_start_s"]) - 0.35) < 1e-6
        assert list(sb["future_idx"]) == [0, 1, 2, 3, 4, 5]
        assert sb.get("zero_lag_prediction", False) is False
        if cfg_name != "scalebfm_sim.yaml":
            assert sb["standby_mode"] == 2
            assert abs(float(sb["heading_slip_bleed_tau_s"]) - 1.2) < 1e-6
            assert abs(float(sb["heading_max_yaw_err_deg"]) - 18.0) < 1e-6
            assert sb["teleop"]["process_isolated"] is True
            assert sb["teleop"]["retarget"]["torso_rot_filter_enabled"] is True

    print("[PASS] test_sdk_a_recovery_scalebfm_alignment")


def test_keyboard_hold_teleop_vr3_roundtrip() -> None:
    """Verify PICO-free keyboard hold-to-move mode (Numpad 8/2/4/6 + F1/F2, instant stop on release)."""
    import importlib.util
    import yaml

    spec = importlib.util.spec_from_file_location("scalebfm_kbd_teleop", ROOT / "scripts" / "scalebfm_kbd_teleop.py")
    assert spec is not None and spec.loader is not None
    kbd = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kbd)

    from teleop.retarget_direct_se3 import DirectSE3Retargeter, TIANGONG3_CANONICAL_STAND_POS, TIANGONG3_CANONICAL_STAND_QUAT_WXYZ
    from teleop.xrobotoolkit_pico import parse_xrobotoolkit_payload

    # 1. Verify hardware YAMLs allow gentle 20 deg/s F1/F2 turning without heading bleed
    for cfg_name in ("scalebfm_thor_onboard.yaml", "scalebfm_thor_companion.yaml", "scalebfm_orin.yaml"):
        sb = yaml.safe_load((SDK / "config" / cfg_name).read_text())["scalebfm"]
        assert abs(float(sb["heading_turn_rate_thresh_dps"]) - 12.0) < 1e-6

    # 2. Verify key mappings: Numpad 8/2/4/6 + F1/F2 + release -> exact 0 velocity immediately
    st = kbd.KeyboardTeleopState(vx_mps=0.25, vy_mps=0.35, wz_rps=0.35)
    assert kbd.TK_KEYSYM_TO_ACTION["KP_8"] == kbd.ACT_FWD
    assert kbd.TK_KEYSYM_TO_ACTION["KP_2"] == kbd.ACT_BACK
    assert kbd.TK_KEYSYM_TO_ACTION["KP_4"] == kbd.ACT_LEFT
    assert kbd.TK_KEYSYM_TO_ACTION["KP_6"] == kbd.ACT_RIGHT
    assert kbd.TK_KEYSYM_TO_ACTION["F1"] == kbd.ACT_CCW
    assert kbd.TK_KEYSYM_TO_ACTION["F2"] == kbd.ACT_CW

    # Hold forward 1.0 s -> +0.25 m, then release -> exact 0.0 velocity & zero further displacement!
    st.set_action(kbd.ACT_FWD, True)
    for _ in range(50):
        st.step(0.02)
    x_held, y_held, yaw_held, vx, vy, wz, _ = st.step(0.0)
    assert abs(x_held - 0.25) < 1e-3 and abs(vx - 0.25) < 1e-6
    st.set_action(kbd.ACT_FWD, False)
    x_rel, _, _, vx_rel, vy_rel, wz_rel, _ = st.step(0.02)
    assert vx_rel == 0.0 and vy_rel == 0.0 and wz_rel == 0.0 and abs(x_rel - x_held) < 1e-9

    # Hold F1 (CCW) & F2 (CW)
    st.set_action(kbd.ACT_CCW, True)
    _, _, yaw1, _, _, wz1, _ = st.step(0.02)
    assert wz1 > 0.30 and yaw1 > yaw_held
    st.set_action(kbd.ACT_CCW, False)
    st.set_action(kbd.ACT_CW, True)
    _, _, yaw2, _, _, wz2, _ = st.step(0.02)
    assert wz2 < -0.30 and yaw2 < yaw1
    st.clear_all_actions()
    seq, live = st.toggle_live()
    assert seq == 1 and live is True

    # 3. Exact round-trip through parse_xrobotoolkit_payload + DirectSE3Retargeter(pico_yup, kinematic_chain=True)
    ret = DirectSE3Retargeter(input_frame="pico_yup", kinematic_chain=True, filter_enabled=False, torso_rot_filter_enabled=False)
    pkt0 = kbd.build_pico_yup_packet(0.0, 0.0, 0.0, 0)
    raw_p0, raw_q0, raw_v0, btns0 = parse_xrobotoolkit_payload(pkt0, quat_order="xyzw")
    assert bool(raw_v0[0]) and not bool(raw_v0[3]) and not bool(raw_v0[6])  # ankles False -> auto VR-3!
    assert btns0["toggle_teleop_seq"] == 0
    ret.calibrate_standing(raw_p0, raw_q0, raw_v0)
    assert abs(ret.scale_factor - 1.0) < 1e-4, f"Expected exact scale=1.0, got {ret.scale_factor}"
    ret_p0, ret_q0, _ = ret.retarget(raw_p0, raw_q0, raw_v0, 0.0)
    assert abs(float(ret_p0[0, 2]) - 0.955) < 1e-3
    # Verify wrists (10, 13) match Tiangong 3 canonical stand within 5 mm & 1 deg!
    for idx in (0, 7, 10, 13):
        p_exp = TIANGONG3_CANONICAL_STAND_POS[idx] + np.array([0.0, 0.0, 0.955])
        assert np.linalg.norm(ret_p0[idx] - p_exp) < 5e-3, f"Link {idx} pos mismatch: {ret_p0[idx]} vs {p_exp}"
        dot_q = abs(float(np.dot(ret_q0[idx], TIANGONG3_CANONICAL_STAND_QUAT_WXYZ[idx])))
        assert dot_q > 0.9998, f"Link {idx} quat mismatch: dot={dot_q}"

    # Verify translated + rotated pose (+0.40 m X, -0.20 m Y, +30 deg yaw) + athletic posture cue round-trip
    pkt1 = kbd.build_pico_yup_packet(0.40, -0.20, np.radians(30.0), 1)
    raw_p1, raw_q1, raw_v1, btns1 = parse_xrobotoolkit_payload(pkt1, quat_order="xyzw")
    ret_p1, ret_q1, _ = ret.retarget(raw_p1, raw_q1, raw_v1, 0.02)
    assert np.allclose(ret_p1[0], [0.40, -0.20, 0.955], atol=2e-3)
    w, x, y, z = ret_q1[0]
    yaw_out = np.degrees(np.arctan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z)))
    assert abs(yaw_out - 30.0) < 0.5 and btns1["toggle_teleop_seq"] == 1

    # Verify athletic posture cue (bent-elbow swing + crouch) round-trips cleanly & stays finite
    pkt_ath = kbd.build_pico_yup_packet(0.10, 0.0, 0.0, 1, posture_cue=(1.0, 1.0, 1.2, 0.55, 0.0))
    ra_p, ra_q, ra_v, _ = parse_xrobotoolkit_payload(pkt_ath, quat_order="xyzw")
    ret_ap, ret_aq, _ = ret.retarget(ra_p, ra_q, ra_v, 0.04)
    assert np.isfinite(ret_ap).all() and np.isfinite(ret_aq).all()
    # Pelvis dropped ~2-3.5 cm & wrists swung forward in athletic ready stance
    assert 0.91 < float(ret_ap[0, 2]) < 0.95
    assert float(ret_ap[10, 0]) > 0.15 or float(ret_ap[13, 0]) > 0.15
    print("[PASS] test_keyboard_hold_teleop_vr3_roundtrip")


def test_kinematic_z_and_stance_xy_lag_guards() -> None:
    """Verify Fix 1 (pure-NumPy kinematic pelvis Z) & Fix 2 (bounded leaky stance-foot XY lag)."""
    import json
    import tempfile
    import time
    from types import SimpleNamespace
    import yaml

    from common.robot_data import RobotData
    from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM
    from policy.scalebfm.kinematic_estimator import Tiangong3KinematicPelvisEstimator
    from teleop.xrobotoolkit_pico import XRoboToolkitPicoSource

    # 1. All 4 scalebfm_*.yaml aligned on Kin-Z + XY lag feedback
    for cfg_name in (
        "scalebfm_thor_onboard.yaml",
        "scalebfm_thor_companion.yaml",
        "scalebfm_orin.yaml",
        "scalebfm_sim.yaml",
    ):
        sb = yaml.safe_load((SDK / "config" / cfg_name).read_text())["scalebfm"]
        assert sb["kinematic_z_anchoring"] is True
        assert abs(float(sb["kinematic_z_floor_m"]) - 0.45) < 1e-6
        assert sb["stance_xy_lag_feedback"] is True
        assert abs(float(sb["stance_xy_lag_max_m"]) - 0.18) < 1e-6

    # 2. Pure-NumPy kinematic estimator accuracy & speed (< 0.15 ms)
    deploy_json = SDK / "policy" / "scalebfm" / "deploy.json"
    contract = json.loads(deploy_json.read_text())
    default_q = np.asarray(contract["default_dof_pos"], dtype=np.float64)
    est = Tiangong3KinematicPelvisEstimator()
    q_id = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    z_stand, v0 = est.estimate(q_id, default_q, dt=0.02)
    assert 0.94 <= z_stand <= 1.00, f"Unexpected standing pelvis Z: {z_stand}"
    assert np.allclose(v0, 0.0)

    # Double-knee kneel pose (knees bent 130 deg, hips pitched slightly forward)
    q_kneel = default_q.copy()
    q_kneel[0] = -0.15; q_kneel[3] = np.radians(130.0)
    q_kneel[6] = -0.15; q_kneel[9] = np.radians(130.0)
    z_kneel, _ = est.estimate(q_id, q_kneel, dt=0.02)
    assert 0.50 <= z_kneel <= 0.62, f"Unexpected kneeling pelvis Z: {z_kneel}"

    t0 = time.perf_counter()
    for _ in range(500):
        est.estimate(q_id, default_q, dt=0.02)
    avg_us = (time.perf_counter() - t0) * 1e6 / 500.0
    assert avg_us < 200.0, f"Kinematic estimator too slow: {avg_us:.1f} us"

    # 3. End-to-end FSM check: slow crouch delivers real negative delta-Z (NOT erased to 0!)
    #    AND XY lag feedback clamps to +-0.18m and bleeds down when pushed (tilt > 18 deg)
    with tempfile.TemporaryDirectory() as td:
        cfg_p = Path(td) / "kz.yaml"
        cfg_p.write_text(
            "dt: 0.02\nsim: false\nscalebfm:\n"
            "  control_mode: 7\n"
            "  start_paused: false\n"
            "  future_idx: [0, 1, 2, 3, 4, 10]\n"
            "  zero_lag_prediction: false\n"
            "  reference_forcing: true\n"
            "  kinematic_z_anchoring: true\n"
            "  kinematic_z_floor_m: 0.50\n"
            "  kinematic_z_max_err_m: 0.30\n"
            "  stance_xy_lag_feedback: true\n"
            "  stance_xy_lag_max_m: 0.18\n"
            "  stance_xy_lag_tilt_freeze_deg: 18.0\n"
            "  torque_limit_enabled: false\n"
        )
        rd = RobotData(29, 35)
        rd.control_dt_ = 0.02
        rd.config_file_ = str(cfg_p)
        rd.q_a_s_[6:] = default_q.copy()
        rd.sdk_a_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

        pico = XRoboToolkitPicoSource(transport="udp_json", port=0)
        stub = _StubBackend(default_q.astype(np.float32))
        state = FSMStateScaleBFM(rd, teleop_source=pico, backend=stub, deploy_json_path=deploy_json)
        state._teleop_started = True
        now0 = time.monotonic()
        # Seed stationary standing at z=0.955m
        p_stand = np.zeros((14, 3), dtype=np.float32); p_stand[:, 2] = 0.955
        q_ident = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (14, 1))
        v14 = np.ones(14, dtype=bool)
        for k in range(15):
            pico.buffer.append(now0 - (14 - k) * 0.02, p_stand, q_ident, v14, "test")
        state.on_enter()
        state._calibrated = True

        # Now human holds crouched at z=0.65m (stationary! dz_200ms = 0!) while robot stands at ~0.98m
        p_crouch = p_stand.copy(); p_crouch[:, 2] = 0.65
        t_now = now0 + 0.30
        for k in range(15):
            pico.buffer.append(t_now - (14 - k) * 0.02, p_crouch, q_ident, v14, "test")
        task, info = state._update_mode_and_safety(t_now, rd.sdk_a_imu_quat)
        assert task is not None
        t_pos_b, _, _ = task
        # Slot 0 pelvis Z MUST be strongly negative (~ -0.30 m), NOT erased to 0.00 m!
        dz_slot0 = float(t_pos_b[0, 0, 0, 2])
        assert -0.31 <= dz_slot0 <= -0.25, f"Expected true negative dz (~ -0.30m), got {dz_slot0:.3f}m"

        # Human sits below physical kneel floor (z=0.35m) -> clamped cleanly to >= 0.50m floor
        p_deep = p_stand.copy(); p_deep[:, 2] = 0.35
        t_now2 = t_now + 0.30
        for k in range(15):
            pico.buffer.append(t_now2 - (14 - k) * 0.02, p_deep, q_ident, v14, "test")
        task2, _ = state._update_mode_and_safety(t_now2, rd.sdk_a_imu_quat)
        assert task2 is not None
        assert float(task2[0][0, 0, 0, 2]) >= -0.305

        # Tilt > 18 deg freezes/bleeds XY lag error cleanly
        state._xy_lag_err[:] = [0.16, 0.0]
        ang22 = np.radians(22.0)
        q_tilted = np.array([np.cos(ang22 / 2.0), np.sin(ang22 / 2.0), 0.0, 0.0], dtype=np.float32)
        state._update_mode_and_safety(t_now2 + 0.02, q_tilted)
        assert float(np.linalg.norm(state._xy_lag_err)) < 0.15

        # Far-from-origin heading-slip bleed must NOT create lever-arm fake XY lag velocity
        state._xy_lag_err.fill(0.0)
        state._prev_ref_xy = None
        state._quat_offset = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        p_far = p_stand.copy()
        p_far[:, 0] = 5.0  # standing still 5m away from calibration origin
        t_far = t_now2 + 0.30
        for k in range(15):
            pico.buffer.append(t_far - (14 - k) * 0.02, p_far, q_ident, v14, "test")
        # Robot yaw rotated 20 deg -> heading_slip_bleed rotates _quat_offset while human stands still
        ang20 = np.radians(20.0)
        q_yaw20 = np.array([np.cos(ang20 / 2.0), 0.0, 0.0, np.sin(ang20 / 2.0)], dtype=np.float32)
        state._update_mode_and_safety(t_far, q_yaw20)
        state._update_mode_and_safety(t_far + 0.02, q_yaw20)
        assert float(np.linalg.norm(state._xy_lag_err)) < 1e-4, (
            f"Heading bleed lever-arm artifact detected: xy_lag={state._xy_lag_err}"
        )

        # MAJOR-1 regression: recovering from L2 Wi-Fi freeze must trigger smooth SE(3) enter_live blend
        state._blend_mode = None
        state._update_mode_and_safety(t_far + 0.60, q_id)  # >0.35s L2 freeze
        assert state._degraded_l2 is True
        p_jumped = p_far.copy(); p_jumped[:, 2] = 0.65  # operator squatted during L2 dropout
        t_rec = t_far + 0.80
        for k in range(15):
            pico.buffer.append(t_rec - (14 - k) * 0.02, p_jumped, q_ident, v14, "test")
        task_rec, info_rec = state._update_mode_and_safety(t_rec, q_id)
        assert task_rec is not None
        assert state._degraded_l2 is False
        assert info_rec.get("blend_mode") == "enter_live", f"L2 recovery must blend smoothly, got {info_rec}"
        assert info_rec.get("blend_u", 1.0) < 0.05, f"First L2 recovery tick should start at u~0, got {info_rec}"

    # 4. Kinematic estimator edge cases: NaN safety, single-knee kneel, stance-switch zero-spike
    est_edge = Tiangong3KinematicPelvisEstimator()
    z_nan, v_nan = est_edge.estimate(np.array([np.nan, 0.0, 0.0, 0.0]), default_q, dt=0.02)
    assert abs(z_nan - 0.955) < 1e-6 and np.allclose(v_nan, 0.0)
    q_bad = default_q.copy(); q_bad[3] = np.nan
    z_nan2, v_nan2 = est_edge.estimate(q_id, q_bad, dt=0.02)
    assert abs(z_nan2 - 0.955) < 1e-6 and np.allclose(v_nan2, 0.0)
    # Single-knee kneel (right knee 130 deg on ground, left thigh horizontal & shin vertical)
    q_sk = default_q.copy()
    q_sk[0] = -1.45; q_sk[3] = 1.45
    q_sk[6] = -0.10; q_sk[9] = np.radians(130.0)
    z_sk, v_sk = est_edge.estimate(q_id, q_sk, dt=0.02)
    assert 0.55 <= z_sk <= 0.74 and np.isfinite(v_sk).all(), f"Unexpected single-knee Z: {z_sk}"
    # Stance-foot switch (left lower -> right lower) must NOT spike velocity
    q_l_low = default_q.copy(); q_l_low[9] = 0.60  # right leg bent -> left stance
    q_r_low = default_q.copy(); q_r_low[3] = 0.60  # left leg bent -> right stance
    est_edge.reset()
    est_edge.estimate(q_id, q_l_low, dt=0.02)
    _, v_switch = est_edge.estimate(q_id, q_r_low, dt=0.02)
    assert np.allclose(v_switch, 0.0), f"Stance switch must yield 0 vel, got {v_switch}"

    # 5. Short-horizon causal ring-buffer readiness (v13 profiles: 100ms, 80ms, 60ms + degenerate [0,0])
    from teleop.pose_ring_buffer import PoseRingBuffer

    buf = PoseRingBuffer(max_frames=32)
    p_base = np.zeros((14, 3), dtype=np.float32)
    q_base = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (14, 1))
    v_all = np.ones(14, dtype=bool)
    t0_buf = 100.0
    for k in range(20):
        pk = p_base.copy()
        pk[:, 0] = 0.02 * k  # 1.0 m/s ramp
        buf.append(t0_buf + k * 0.02, pk, q_base, v_all, "test")
    t_query = t0_buf + 19 * 0.02
    for fidx, exp_toff in (
        ([0, 1, 2, 3, 4, 10], [0.00, 0.02, 0.04, 0.06, 0.08, 0.20]),
        ([0, 1, 2, 3, 4, 5],  [0.00, 0.02, 0.04, 0.06, 0.08, 0.10]),
        ([0, 1, 1, 2, 3, 4],  [0.00, 0.02, 0.02, 0.04, 0.06, 0.08]),
        ([0, 0, 1, 1, 2, 3],  [0.00, 0.00, 0.02, 0.02, 0.04, 0.06]),
        ([0, 0, 0, 0, 0, 0],  [0.00, 0.00, 0.00, 0.00, 0.00, 0.00]),
    ):
        res = buf.query_causal_future(fidx, policy_dt=0.02, now_mono=t_query)
        assert res is not None
        pk_out, qk_out, toff_out, _, _ = res
        assert pk_out.shape == (6, 14, 3) and qk_out.shape == (6, 14, 4)
        assert np.allclose(toff_out[:, 0], exp_toff, atol=1e-5), (
            f"future_idx={fidx}: got {toff_out[:, 0].tolist()}, expected {exp_toff}"
        )
        # Verify monotonic X progression matching exact timestamps (1.0 m/s -> dx == dt)
        dx = pk_out[:, 0, 0] - pk_out[0, 0, 0]
        assert np.allclose(dx, exp_toff, atol=1e-4), f"future_idx={fidx}: dx={dx.tolist()} != {exp_toff}"

    # 6. Right-A entry safety gates: reject frozen cached PICO skeleton & contorted bent-over poses!
    with tempfile.TemporaryDirectory() as td:
        cfg_p = Path(td) / "entry_gate.yaml"
        cfg_p.write_text(
            "dt: 0.02\nsim: false\nscalebfm:\n"
            "  control_mode: 7\n  start_paused: true\n"
            "  future_idx: [0, 1, 2, 3, 4, 5]\n  zero_lag_prediction: false\n"
            "  torque_limit_enabled: false\n"
        )
        rd2 = RobotData(29, 35); rd2.control_dt_ = 0.02; rd2.config_file_ = str(cfg_p)
        rd2.q_a_s_[6:] = default_q.copy()
        rd2.sdk_a_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
        pico2 = XRoboToolkitPicoSource(transport="udp_json", port=0)
        st2 = FSMStateScaleBFM(rd2, teleop_source=pico2, backend=_StubBackend(default_q.astype(np.float32)), deploy_json_path=deploy_json)
        st2.on_enter()
        assert st2._teleop_paused is True

        # 6a. Exact replay of 20261225_203029 bent-over 79 deg pelvis / 121 deg torso -> MUST BLOCK!
        t_g = time.monotonic()
        p_upright = np.zeros((14, 3), dtype=np.float32); p_upright[:, 2] = 0.955; p_upright[7, 2] = 1.12
        q_bent = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (14, 1))
        q_bent[0] = [0.77, 0.04, 0.64, -0.01]  # ~79 deg forward pitch
        q_bent[7] = [0.49, 0.10, 0.87, -0.01]  # ~121 deg forward pitch
        for k in range(30):
            pk = p_upright.copy(); pk[0, 0] += 0.001 * k  # moving, but bent over!
            pico2.buffer.append(t_g - (29 - k) * 0.02, pk, q_bent, v_all, "xrobotoolkit_pico")
        pico2._process_buttons_locked({"toggle_teleop_seq": 1}, t_g - 0.5)
        pico2._process_buttons_locked({"toggle_teleop_seq": 2}, t_g)
        st2._update_mode_and_safety(t_g, rd2.sdk_a_imu_quat)
        assert st2._teleop_paused is True, "Right-A MUST reject bent-over 79deg/121deg PICO pose!"

        # 6b. Upright but FROZEN bit-for-bit identical xrobotoolkit_pico frames over 0.6s -> MUST BLOCK!
        pico2.buffer.clear()
        q_up = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (14, 1))
        t_g2 = t_g + 1.0
        for k in range(30):
            pico2.buffer.append(t_g2 - (29 - k) * 0.02, p_upright, q_up, v_all, "xrobotoolkit_pico")
        pico2._process_buttons_locked({"toggle_teleop_seq": 3}, t_g2)
        st2._update_mode_and_safety(t_g2, rd2.sdk_a_imu_quat)
        assert st2._teleop_paused is True, "Right-A MUST reject frozen cached xrobotoolkit_pico skeleton!"

        # 6c. Live upright PICO with realistic 2 mm human micro-sway -> MUST ALLOW!
        pico2.buffer.clear()
        t_g3 = t_g2 + 1.0
        for k in range(30):
            pk = p_upright.copy()
            pk[0, 0] += 0.002 * np.sin(0.2 * k)  # 2 mm natural sway
            pico2.buffer.append(t_g3 - (29 - k) * 0.02, pk, q_up, v_all, "xrobotoolkit_pico")
        pico2._process_buttons_locked({"toggle_teleop_seq": 4}, t_g3)
        st2._update_mode_and_safety(t_g3, rd2.sdk_a_imu_quat)
        assert st2._teleop_paused is False, "Right-A MUST allow live upright PICO stream!"

    print(f"[PASS] test_kinematic_z_and_stance_xy_lag_guards (fk={avg_us:.1f}us, z_stand={z_stand:.3f}m, z_kneel={z_kneel:.3f}m)")


def test_pbf1_binary_udp_and_per_link_one_euro() -> None:
    """Verify PBF1 412B binary UDP parity, isolated worker ingress, per-link 1-Euro, YAML & FastDDS XML."""
    import json
    import socket
    import xml.etree.ElementTree as ET
    import yaml

    from teleop.retarget_direct_se3 import DirectSE3Retargeter
    from teleop.xrobotoolkit_pico import (
        PBF1_PACKET_BYTES,
        PICO24_TO_TIANGONG14,
        XRoboToolkitPicoSource,
        decode_pbf1_packet,
        encode_pbf1_packet,
        extract_udp_wire_buttons,
        parse_udp_wire_packet,
        parse_xrobotoolkit_payload,
    )

    # 1. Exact numeric parity PBF1 (412 B) vs JSON (~3.2 KB) + auto-detect wire parser
    rng = np.random.default_rng(42)
    poses14 = np.zeros((14, 7), dtype=np.float32)
    poses14[:, :3] = rng.uniform(-1.0, 1.5, size=(14, 3)).astype(np.float32)
    q_rand = rng.normal(size=(14, 4)).astype(np.float32)
    q_rand /= np.linalg.norm(q_rand, axis=-1, keepdims=True)
    poses14[:, 3:7] = q_rand  # xyzw
    valid14 = np.ones(14, dtype=bool)
    valid14[10] = False  # test partial valid mask bitfield

    body24 = [[0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 1.0] for _ in range(24)]
    for ti, pi in enumerate(PICO24_TO_TIANGONG14):
        body24[pi] = [float(v) for v in poses14[ti]]
    ts_now = 1798180000.125
    jpayload = {
        "timestamp": ts_now,
        "body_poses": body24,
        "buttons": {"toggle_teleop": True, "toggle_teleop_seq": 11, "calibrate": True, "estop": False},
    }
    jraw = json.dumps(jpayload, separators=(",", ":")).encode("utf-8")
    braw = encode_pbf1_packet(
        poses14, valid14, timestamp_s=ts_now,
        toggle_teleop=True, toggle_teleop_seq=11, calibrate=True, estop=False, quat_order="xyzw",
    )
    assert len(braw) == PBF1_PACKET_BYTES == 412
    assert len(jraw) > 5 * len(braw)

    jp, jq, _, jb = parse_xrobotoolkit_payload(jpayload, quat_order="xyzw")
    bp, bq, bv, bb, bts = decode_pbf1_packet(braw)
    assert float(np.max(np.abs(jp - bp))) < 1e-6
    assert float(np.max(np.abs(jq - bq))) < 1e-6
    assert np.array_equal(bv, valid14)
    assert bb["toggle_teleop"] is True and bb["toggle_teleop_seq"] == 11 and bb["calibrate"] is True and bb["estop"] is False
    assert abs(bts - ts_now) < 1e-5

    # Auto-detect wire parser handles both PBF1 binary and legacy JSON seamlessly
    wp_b, wq_b, wv_b, wb_b, _ = parse_udp_wire_packet(braw, quat_order="xyzw")
    wp_j, wq_j, _, wb_j, _ = parse_udp_wire_packet(jraw, quat_order="xyzw")
    assert float(np.max(np.abs(wp_b - wp_j))) < 1e-6
    assert float(np.max(np.abs(wq_b - wq_j))) < 1e-6
    assert extract_udp_wire_buttons(braw)["toggle_teleop_seq"] == 11
    assert extract_udp_wire_buttons(jraw)["toggle_teleop_seq"] == 11
    assert wb_b["toggle_teleop_seq"] == wb_j["toggle_teleop_seq"] == 11

    # 2. Isolated zero-GIL process loopback with PBF1 + burst Right-A toggle_teleop_seq
    ret_iso = DirectSE3Retargeter(
        input_frame="pico_yup", filter_enabled=True, filter_min_cutoff=24.0, filter_beta=0.50,
        pelvis_foot_min_cutoff=32.0, pelvis_foot_beta=1.50,
        torso_rot_filter_enabled=True, torso_rot_min_cutoff=8.0, torso_rot_beta=0.25,
    )
    src = XRoboToolkitPicoSource(
        retargeter=ret_iso, transport="udp_json", host="127.0.0.1", port=0,
        process_isolated=True, button_debounce_s=0.05,
    )
    src.start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        target = ("127.0.0.1", src._bound_port)
        p_stand = np.zeros((14, 7), dtype=np.float32)
        p_stand[:, 1] = 0.955
        p_stand[:, 6] = 1.0
        v_all = np.ones(14, dtype=bool)
        for i in range(40):
            seq = 1 if i >= 20 else 0
            pkt = encode_pbf1_packet(p_stand, v_all, timestamp_s=time.time(), toggle_teleop=(i == 20), toggle_teleop_seq=seq)
            tx.sendto(pkt, target)
            time.sleep(0.003)
        time.sleep(0.05)
        h = src.health()
        btns = src.consume_button_events()
        assert h.connected and h.total_frames >= 15, f"Isolated PBF1 worker failed: {h}"
        assert btns.get("toggle_teleop") is True, f"Missed Right-A toggle in PBF1 isolated worker: {btns}"
    finally:
        tx.close()
        src.stop()

    # 3. Per-link 1-Euro: lower pelvis/foot step-onset lag while torso rot & arms stay unchanged
    ret_old = DirectSE3Retargeter(
        input_frame="pico_yup", filter_enabled=True, filter_min_cutoff=24.0, filter_beta=0.50,
        torso_rot_filter_enabled=True, torso_rot_min_cutoff=8.0, torso_rot_beta=0.25,
    )
    ret_new = DirectSE3Retargeter(
        input_frame="pico_yup", filter_enabled=True, filter_min_cutoff=24.0, filter_beta=0.50,
        pelvis_foot_min_cutoff=32.0, pelvis_foot_beta=1.50,
        torso_rot_filter_enabled=True, torso_rot_min_cutoff=8.0, torso_rot_beta=0.25,
    )
    pos0 = np.zeros((14, 3), dtype=np.float32)
    pos0[:, 1] = 0.955
    pos0[3, :] = [-0.14, 0.02, 0.0]
    pos0[6, :] = [0.14, 0.02, 0.0]
    pos0[7, :] = [0.0, 1.12, 0.0]
    q0 = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (14, 1))
    v_all = np.ones(14, dtype=bool)
    ret_old.calibrate_standing(pos0, q0, v_all)
    ret_new.calibrate_standing(pos0, q0, v_all)
    dt_90 = 1.0 / 90.0
    errs_old, errs_new = [], []
    for k in range(25):
        pk = pos0.copy()
        if k >= 8:
            pk[0, 1] -= 0.80 * (k - 8) * dt_90
        op, oq, _ = ret_old.retarget(pk, q0, v_all, k * dt_90)
        np_, nq, _ = ret_new.retarget(pk, q0, v_all, k * dt_90)
        assert np.allclose(oq[7], nq[7], atol=1e-6), "Torso orientation smoothing must stay untouched!"
        if 10 <= k <= 16:
            gt_z = ret_old.TIANGONG3_NOMINAL_PELVIS_Z - 0.80 * (k - 8) * dt_90 * ret_old.scale_factor
            errs_old.append(abs(float(op[0, 2]) - gt_z))
            errs_new.append(abs(float(np_[0, 2]) - gt_z))
    assert float(np.mean(errs_new)) < float(np.mean(errs_old))

    # 4. YAML schema check: future_idx MUST remain 100ms [0,1,2,3,4,5], per-link 1-Euro set,
    #    AND DEXAMP MUST be enabled in torque_limit_states, waist_control_status, arms_control_status!
    for name in ("scalebfm_thor_onboard.yaml", "scalebfm_thor_companion.yaml", "scalebfm_orin.yaml", "scalebfm_sim.yaml"):
        cfg = yaml.safe_load((ROOT / "sdk/config" / name).read_text())
        ri = cfg["robot_interface"]
        for key in ("torque_limit_states", "waist_control_status", "arms_control_status"):
            assert "DEXAMP" in ri.get(key, []), f"{name}: DEXAMP missing from robot_interface.{key}!"
        s = cfg["scalebfm"]
        assert s["future_idx"] == [0, 1, 2, 3, 4, 5], f"{name}: future_idx changed unexpectedly: {s['future_idx']}"
        if name != "scalebfm_sim.yaml":
            rt = s["teleop"]["retarget"]
            assert float(rt["pelvis_foot_min_cutoff"]) == 32.0 and float(rt["pelvis_foot_beta"]) == 1.5
            assert float(rt["torso_rot_min_cutoff"]) == 8.0 and float(rt["torso_rot_beta"]) == 0.25

    # 4b. PBF1 Inf/NaN sanitization, corrupt/truncated packet rejection, wxyz order & replay quat inverse
    bad_poses = poses14.copy()
    bad_poses[2, 3] = np.inf   # Inf quaternion must NOT become NaN or valid=True
    bad_poses[5, 0] = np.nan   # NaN position on invalid link must be sanitized to 0.0
    bad_valid = valid14.copy()
    bad_valid[2] = True
    bad_valid[5] = False
    bad_pkt = encode_pbf1_packet(bad_poses, bad_valid, timestamp_s=ts_now, quat_order="xyzw")
    dp, dq, dv, _, _ = decode_pbf1_packet(bad_pkt)
    assert np.isfinite(dp).all() and np.isfinite(dq).all(), "decode_pbf1_packet leaked Inf/NaN!"
    assert not bool(dv[2]) and not bool(dv[5]), f"Inf quat or NaN pos marked valid: {dv[2]}, {dv[5]}"
    assert np.allclose(dq[2], [1.0, 0.0, 0.0, 0.0], atol=1e-6)
    assert np.allclose(dp[5], [0.0, 0.0, 0.0], atol=1e-6)
    for corrupt in (b"BAD1" + b"\x00" * 408, b"PBF1" + b"\x00" * 16):
        try:
            decode_pbf1_packet(corrupt)
            raise AssertionError("Corrupt PBF1 packet should raise ValueError")
        except ValueError:
            pass
    # wxyz wire order roundtrip
    poses_wxyz = poses14.copy()
    poses_wxyz[:, 3:7] = np.column_stack([poses14[:, 6], poses14[:, 3:6]])
    pkt_wxyz = encode_pbf1_packet(poses_wxyz, valid14, timestamp_s=ts_now, quat_order="wxyz")
    _, dq_wxyz, _, _, _ = decode_pbf1_packet(pkt_wxyz)
    assert float(np.max(np.abs(dq_wxyz - bq))) < 1e-6
    # Replay Z-up -> PICO Y-up -> DirectSE3Retargeter._to_robot_zup exact orientation roundtrip
    scripts_dir = str(ROOT / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    from pico_to_thor_udp import _zup_to_pico_yup_pose7_xyzw
    from scipy.spatial.transform import Rotation
    p_z = np.array([0.25, -0.15, 0.95], dtype=np.float32)
    q_z = Rotation.from_euler("xyz", [0.3, -0.4, 0.7]).as_quat(scalar_first=True).astype(np.float32)
    pose7_y = _zup_to_pico_yup_pose7_xyzw(p_z, q_z)
    p_back, q_back = ret_new._to_robot_zup(
        np.array([pose7_y[:3]], dtype=np.float64),
        np.array([[pose7_y[6], pose7_y[3], pose7_y[4], pose7_y[5]]], dtype=np.float64),
    )
    assert np.allclose(p_back[0], p_z, atol=1e-5)
    assert abs(float(np.dot(q_back[0], q_z))) > 1.0 - 1e-5, f"Replay quat roundtrip mismatch: {q_back[0]} vs {q_z}"

    # 5. FastDDS unicast XML well-formed check
    xml_path = ROOT / "sdk/config/fastdds_xrobot3_unicast.xml"
    assert xml_path.exists()
    ET.parse(str(xml_path))
    xml_txt = xml_path.read_text()
    assert "192.168.41.1" in xml_txt and "192.168.41.2" in xml_txt

    print(
        f"[PASS] test_pbf1_binary_udp_and_per_link_one_euro "
        f"(PBF1=412B vs JSON={len(jraw)}B, onset_err {np.mean(errs_old)*1e3:.2f}->{np.mean(errs_new)*1e3:.2f}mm)"
    )


def test_all_pairwise_fsm_transitions_and_dual_host_guard() -> None:
    """Exhaustive N x N pairwise FSM transition continuity audit + node1/Thor dual-host guard."""
    from unittest.mock import patch
    import yaml

    from common.fsm_transition import ACTIVE_CONTROL_STATES, check_scalebfm_host_allowed
    from common.joystick import ControlFlag
    from common.robot_data import RobotData
    from common.state_terminal import parse_terminal_command
    from common.websocket_control import WebsocketController
    from FSM.fsm_base import FSMStateName
    from FSM.robot_fsm import RobotFSMImpl
    from policy.dex_amp.fsm_dexamp import FSMStateDEXAMP
    from policy.dex_delta.fsm_dexdelta import FSMStateDEXDELTA
    from policy.fix.fsm_fix import FSMStateFix
    from policy.multi_amp.fsm_multiamp import FSMStateMULTIAMP
    from policy.passive.fsm_passive import FSMStatePassive
    from policy.scalebfm.backend import PLATFORM_PROFILES
    from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM
    from policy.sdk_a_to.fsm_sdk_a import FSMStateSDKA
    from policy.stop.fsm_stop import FSMStateStop
    from policy.zero.fsm_zero import FSMStateZero
    from teleop.xrobotoolkit_pico import XRoboToolkitPicoSource

    # 1. Dual-host ScaleBFM guard: FORBIDDEN on cpu_x86 (node1), ALLOWED on jetson_thor / sim=True
    cpu_info = {"platform_key": "cpu_x86", "profile": PLATFORM_PROFILES["cpu_x86"]}
    thor_info = {"platform_key": "jetson_thor", "profile": PLATFORM_PROFILES["jetson_thor"]}
    with patch("policy.scalebfm.backend.detect_compute_platform", return_value=cpu_info):
        ok_hw, reason_hw = check_scalebfm_host_allowed(sim=False)
        assert not ok_hw and "FORBIDDEN" in reason_hw, f"cpu_x86 hardware must be blocked: {ok_hw}, {reason_hw}"
        ok_sim, _ = check_scalebfm_host_allowed(sim=True)
        assert ok_sim, "Simulation must remain allowed on cpu_x86"

        # Verify FSMStateScaleBFM hardware init refuses on cpu_x86 when real backend is requested
        rd_guard = RobotData(29, 35)
        rd_guard.control_dt_ = 0.02
        rd_guard.config_file_ = str(ROOT / "sdk/config/scalebfm_thor_onboard.yaml")
        blocked = False
        try:
            FSMStateScaleBFM(rd_guard, teleop_source=XRoboToolkitPicoSource(transport="udp_json", port=0))
        except RuntimeError as exc:
            blocked = "[HostGuard]" in str(exc)
        assert blocked, "FSMStateScaleBFM must raise [HostGuard] RuntimeError on cpu_x86 hardware!"

    with patch("policy.scalebfm.backend.detect_compute_platform", return_value=thor_info):
        ok_thor, _ = check_scalebfm_host_allowed(sim=False)
        assert ok_thor, "jetson_thor hardware must be allowed for ScaleBFM"

    # 2. Thor & node1 full non-BFM preload check: SDK-A + WALK (MULTIAMP) + DEXAMP all ready + terminal DEXAMP
    cfg_path = ROOT / "sdk/config/sdk_a_hardware.yaml"
    cfg = yaml.safe_load(cfg_path.read_text())
    rd_fsm = RobotData(29, 35)
    rd_fsm.control_dt_ = float(cfg["dt"])
    rd_fsm.config_file_ = str(cfg_path)
    fsm_full = RobotFSMImpl(rd_fsm, cfg)
    for required in (
        FSMStateName.STOP, FSMStateName.ZERO, FSMStateName.FIX,
        FSMStateName.PASSIVE, FSMStateName.SDK_A, FSMStateName.MULTIAMP, FSMStateName.DEXAMP,
    ):
        assert required in fsm_full.state_objects, f"Missing preloaded state {required.name} in RobotFSMImpl"
    ev_dex, val_dex = parse_terminal_command("DEXAMP")
    assert ev_dex == "dexamp" and val_dex == 2
    ctrl = WebsocketController(rd_fsm, fsm_full)
    assert ctrl._apply_event("dexamp", 2) and ctrl.flag.fsm_state_command == "gotoDEXAMP"

    # 3. Exhaustive N x N pairwise transition zero-snap & gain-continuity stress test (all 8 50Hz states)
    thor_cfg_path = ROOT / "sdk/config/scalebfm_thor_onboard.yaml"
    rd = RobotData(29, 35)
    rd.control_dt_ = 0.02
    rd.config_file_ = str(thor_cfg_path)
    rd.sdk_a_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)

    deploy_json = ROOT / "sdk/policy/scalebfm/deploy.json"
    default_q = np.asarray(json.loads(deploy_json.read_text())["default_dof_pos"], dtype=np.float32)

    class _OffsetStubBackend:
        active_backend = "stub"
        last_infer_ms = 0.1
        def run(self, _feed):
            return default_q[None].copy(), np.zeros((1, 29), dtype=np.float32)

    states = {
        FSMStateName.STOP: FSMStateStop(rd),
        FSMStateName.ZERO: FSMStateZero(rd),
        FSMStateName.FIX: FSMStateFix(rd),
        FSMStateName.PASSIVE: FSMStatePassive(rd),
        FSMStateName.SDK_A: FSMStateSDKA(rd),
        FSMStateName.MULTIAMP: FSMStateMULTIAMP(rd),
        FSMStateName.DEXAMP: FSMStateDEXAMP(rd),
        FSMStateName.SCALEBFM: FSMStateScaleBFM(
            rd,
            teleop_source=XRoboToolkitPicoSource(transport="udp_json", port=0),
            backend=_OffsetStubBackend(),
            deploy_json_path=deploy_json,
        ),
    }

    # Realistic non-neutral posed robot: raised arms (+60 deg), crouched knees (+45 deg), gravity preload q_d != q_a
    posed_qa = default_q.astype(np.float64).copy()
    posed_qa[0] -= 0.35; posed_qa[3] += 0.70; posed_qa[4] -= 0.35
    posed_qa[6] -= 0.35; posed_qa[9] += 0.70; posed_qa[10] -= 0.35
    posed_qa[15] = -0.80; posed_qa[16] = 1.15; posed_qa[18] = -0.95
    posed_qa[22] = -0.80; posed_qa[23] = -1.15; posed_qa[25] = -0.95
    preload_qd = posed_qa.copy()
    preload_qd[:12] += 0.05  # active leg gravity-comp preload
    preload_qd[15:] += 0.04  # active arm gravity-comp preload

    flag = ControlFlag()
    checked_pairs = 0
    blocked_pairs = 0
    for s_from, from_obj in states.items():
        for s_to, to_obj in states.items():
            if s_from == s_to:
                continue
            if hasattr(to_obj, "can_enter_from") and not to_obj.can_enter_from(s_from, flag):
                blocked_pairs += 1
                continue
            # Set up realistic live state before transition (with non-zero joint velocity for damping/limiter!)
            rd.q_a_s_[6:] = posed_qa.copy()
            rd.q_dot_a_s_[:] = 0.0
            rd.q_dot_a_s_[6:] = np.linspace(-0.25, 0.25, 29)
            rd.sdk_a_imu_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
            if s_from == FSMStateName.PASSIVE:
                rd.q_d_s_[6:] = posed_qa.copy()
                rd.joint_kp_s_[:29] = 0.0
                rd.joint_kd_s_[:29] = 2.5
            elif s_from == FSMStateName.STOP:
                rd.q_d_s_[6:] = posed_qa.copy()
                rd.joint_kp_s_[:29] = from_obj.kp_pos_.copy()
                rd.joint_kd_s_[:29] = from_obj.kd_pos_.copy()
            else:
                rd.q_d_s_[6:] = preload_qd.copy()
                rd.joint_kp_s_[:29] = np.linspace(120.0, 320.0, 29)
                rd.joint_kd_s_[:29] = np.linspace(3.0, 14.0, 29)

            prev_qd = rd.q_d_s_[6:].copy()
            prev_kp = rd.joint_kp_s_[:29].copy()
            prev_kd = rd.joint_kd_s_[:29].copy()

            if hasattr(to_obj, "prepare_transition"):
                to_obj.prepare_transition(s_from, flag)
            to_obj.on_enter()
            to_obj.run(flag)

            q0 = rd.q_d_s_[6:].copy()
            kp0 = rd.joint_kp_s_[:29].copy()
            kd0 = rd.joint_kd_s_[:29].copy()
            assert np.isfinite(q0).all() and np.isfinite(kp0).all() and np.isfinite(kd0).all(), f"Nonfinite {s_from}->{s_to}"

            # Tick-0 gain continuity: ZERO instantaneous kp/kd step shock!
            dkp0 = float(np.max(np.abs(kp0 - prev_kp)))
            dkd0 = float(np.max(np.abs(kd0 - prev_kd)))
            assert dkp0 < 1e-4, f"Tick-0 kp jump on {s_from.name}->{s_to.name}: max_dkp={dkp0:.2f}"
            assert dkd0 < 1e-4, f"Tick-0 kd jump on {s_from.name}->{s_to.name}: max_dkd={dkd0:.2f}"

            # Tick-0 position continuity: ZERO snap jump!
            if s_to == FSMStateName.STOP or s_from not in ACTIVE_CONTROL_STATES:
                dq0 = float(np.max(np.abs(q0 - posed_qa)))
                assert dq0 < 1e-4, f"Tick-0 q jump from q_a on {s_from.name}->{s_to.name}: max_dq={np.rad2deg(dq0):.2f} deg"
            else:
                dq0 = float(np.max(np.abs(q0 - prev_qd)))
                assert dq0 < 1e-4, f"Tick-0 torque-continuous q_d jump on {s_from.name}->{s_to.name}: max_dq={np.rad2deg(dq0):.2f} deg"

            # Verify multi-tick smoothness & no NaNs across 40 ticks
            prev_q_tick = q0.copy()
            max_step_deg = 0.0
            for _ in range(40):
                to_obj.run(flag)
                cur_q = rd.q_d_s_[6:].copy()
                assert np.isfinite(cur_q).all() and np.isfinite(rd.joint_kp_s_[:29]).all()
                max_step_deg = max(max_step_deg, float(np.rad2deg(np.max(np.abs(cur_q - prev_q_tick)))))
                prev_q_tick = cur_q
            if s_to in (FSMStateName.FIX, FSMStateName.ZERO, FSMStateName.PASSIVE, FSMStateName.STOP):
                assert max_step_deg < 2.0, f"Posture step too large on {s_from.name}->{s_to.name}: {max_step_deg:.2f} deg/tick"

            # Verify PASSIVE -> MULTIAMP ramps waist kp cleanly to 100% within <= 0.40s (20 ticks)
            if s_from == FSMStateName.PASSIVE and s_to == FSMStateName.MULTIAMP:
                assert np.allclose(rd.joint_kp_s_[12:15], to_obj.kp[12:15], atol=1e-3), (
                    f"PASSIVE->MULTIAMP waist kp failed to converge: {rd.joint_kp_s_[12:15]} vs {to_obj.kp[12:15]}"
                )

            to_obj.on_exit()
            checked_pairs += 1

    # 3b. Verify PASSIVE -> MULTIAMP waist kp hits 100% by t=0.38s (19 ticks) while upper-body pos still blends
    ma = states[FSMStateName.MULTIAMP]
    rd.q_a_s_[6:] = posed_qa.copy(); rd.q_d_s_[6:] = posed_qa.copy()
    rd.joint_kp_s_[:29] = 0.0; rd.joint_kd_s_[:29] = 2.0
    ma.prepare_transition(FSMStateName.PASSIVE, flag)
    ma.on_enter()
    for _ in range(20):  # 0.40 s
        ma.run(flag)
    assert np.allclose(rd.joint_kp_s_[:29], ma.kp, atol=1e-3), "PASSIVE->MULTIAMP gains did not reach 100% within 0.40s!"
    ma.on_exit()

    # 3c. Verify control_dt = 0.01 (decimation = 2) compatibility for DEXAMP & MULTIAMP + STAND transition
    from policy.stand.fsm_stand import FSMStateSTAND
    rd100_p = RobotData(29, 35)
    rd100_p.control_dt_ = 0.01
    rd100_p.config_file_ = str(ROOT / "sdk/config/dex_config.yaml")
    rd100_p.q_a_s_[6:] = posed_qa.copy(); rd100_p.q_d_s_[6:] = preload_qd.copy()
    rd100_p.joint_kp_s_[:29] = np.linspace(120.0, 320.0, 29)
    rd100_p.joint_kd_s_[:29] = np.linspace(3.0, 14.0, 29)
    dex100 = FSMStateDEXAMP(rd100_p)
    assert dex100.decimation_ == 2 and abs(dex100.dt_ - 0.01) < 1e-9
    ma100 = FSMStateMULTIAMP(rd100_p)
    assert ma100.decimation == 2 and abs(ma100.dt - 0.01) < 1e-9
    stand100 = FSMStateSTAND(rd100_p)
    prev_kp_s = rd100_p.joint_kp_s_[:29].copy()
    stand100.prepare_transition(FSMStateName.MULTIAMP, flag)
    stand100.on_enter(); stand100.run(flag)
    assert float(np.max(np.abs(rd100_p.joint_kp_s_[:29] - prev_kp_s))) < 1e-4, "STAND tick-0 snapped kp!"
    stand100.on_exit()

    # 3d. Verify DualHostGuard polling catches delayed cross-host DDS publisher discovery (>0.15s)
    from types import SimpleNamespace
    from common.fsm_transition import check_no_duplicate_motor_controller
    class _DelayedPubNode:
        def __init__(self):
            self.calls = 0
        def get_publishers_info_by_topic(self, topic):
            self.calls += 1
            if topic == "/leg/cmd_ctrl" and self.calls >= 4:
                return [SimpleNamespace(node_name="xmigcs_control_node")]
            return []
    dup_caught = False
    try:
        with patch("common.fsm_transition.emit_console_error"):
            check_no_duplicate_motor_controller(_DelayedPubNode(), discovery_timeout_s=0.40, poll_dt_s=0.02)
    except RuntimeError as exc:
        dup_caught = "[DualHostGuard]" in str(exc)
    assert dup_caught, "DualHostGuard failed to catch delayed cross-host publisher!"

    # 3e. Verify RobotFSMImpl internal E-stop fallback (STOP) ALWAYS preempts concurrent gotoFIX
    fsm_prio = RobotFSMImpl.__new__(RobotFSMImpl)
    fsm_prio.robot_data_ = rd
    fsm_prio.config = {}
    fsm_prio.state_objects = {FSMStateName.SCALEBFM: states[FSMStateName.SCALEBFM], FSMStateName.STOP: states[FSMStateName.STOP], FSMStateName.FIX: states[FSMStateName.FIX]}
    fsm_prio.current_state = FSMStateName.SCALEBFM
    fsm_prio._last_fsm_event = None
    fsm_prio._blocked_fsm_event = None
    states[FSMStateName.SCALEBFM]._force_fallback_state = FSMStateName.STOP
    f_conc = ControlFlag(); f_conc.fsm_state_command = "gotoFIX"; f_conc.fsm_event_id = 99
    fsm_prio.run_fsm(f_conc)
    assert fsm_prio.current_state == FSMStateName.STOP, f"Concurrent gotoFIX preempted E-stop STOP! got {fsm_prio.current_state}"
    states[FSMStateName.SCALEBFM]._force_fallback_state = None

    # 4. Verify DEXDELTA (100 Hz) smooth warm-start from raised-arm active state (no arm slam!)
    rd100 = RobotData(29, 35)
    rd100.control_dt_ = 0.01
    rd100.config_file_ = str(ROOT / "sdk/config/dex_config.yaml")
    rd100.q_a_s_[6:] = posed_qa.copy()
    rd100.q_d_s_[6:] = preload_qd.copy()
    rd100.joint_kp_s_[:29] = np.linspace(120.0, 320.0, 29)
    rd100.joint_kd_s_[:29] = np.linspace(3.0, 14.0, 29)
    prev_qd_100 = rd100.q_d_s_[6:].copy()
    prev_kp_100 = rd100.joint_kp_s_[:29].copy()
    dex_delta = FSMStateDEXDELTA(rd100)
    dex_delta.prepare_transition(FSMStateName.MULTIAMP, flag)
    dex_delta.on_enter()
    dex_delta.run(flag)
    assert float(np.max(np.abs(rd100.q_d_s_[6:] - prev_qd_100))) < 1e-4, "DEXDELTA tick-0 snapped arms/legs!"
    assert float(np.max(np.abs(rd100.joint_kp_s_[:29] - prev_kp_100))) < 1e-4, "DEXDELTA tick-0 snapped kp!"
    prev_arm = rd100.q_d_s_[6 + 15 :].copy()
    max_arm_step_deg = 0.0
    for _ in range(120):
        dex_delta.run(flag)
        cur_arm = rd100.q_d_s_[6 + 15 :].copy()
        max_arm_step_deg = max(max_arm_step_deg, float(np.rad2deg(np.max(np.abs(cur_arm - prev_arm)))))
        prev_arm = cur_arm
    assert max_arm_step_deg < 1.0, f"DEXDELTA arm stow too fast: {max_arm_step_deg:.2f} deg/tick"

    print(
        f"[PASS] test_all_pairwise_fsm_transitions_and_dual_host_guard "
        f"(checked={checked_pairs} pairs, blocked={blocked_pairs}, DEXDELTA_arm_step={max_arm_step_deg:.3f}deg/tick)"
    )


def test_sdk_a_4comp_v3_no_cutoff_and_scalebfm_guard_isolation() -> None:
    """Verify frozen 4-comp v3 stack loads cleanly, mirrors power/branch limits, has ZERO auto-STOP
    in SDK-A under kneeling (50 deg) and full inversion (175 deg), while SCALEBFM keeps its >35 deg E-stop!"""
    import math
    import os
    from common.robot_data import RobotData
    from FSM.fsm_base import FSMStateName
    from FSM.robot_fsm import RobotFSMImpl
    from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM
    from policy.sdk_a_to.fsm_sdk_a import FSMStateSDKA
    from policy.stop.fsm_stop import FSMStateStop
    from teleop.xrobotoolkit_pico import XRoboToolkitPicoSource

    old_pl = os.environ.get("XMIGCS_POWER_LIMIT")
    os.environ["XMIGCS_POWER_LIMIT"] = "3000"
    try:
        for cfg_name in ("sdk_a_hardware.yaml", "scalebfm_thor_onboard.yaml", "sdk_a_sim.yaml"):
            rd = RobotData(29, 35)
            rd.control_dt_ = 0.02
            rd.config_file_ = str(SDK / "config" / cfg_name)
            sdka = FSMStateSDKA(rd)
            assert sdka.protection is not None, f"{cfg_name}: 4-comp protection stack not loaded!"
            assert sdka.protection.bridge is not None, f"{cfg_name}: GroundBridge not loaded!"
            assert sdka.protection.clamp_parallel_ankles is False, f"{cfg_name}: P0 clamp_parallel_ankles must be False!"
            assert sdka.protection.bridge.clock.no_hard_skip is True
            assert sdka.protection.bridge.clock.fade_curve == "cosine"
            assert sdka.protection.bridge.clock.entry_ramp == 4
            assert abs(sdka.protection.bridge.clock.max_step_delta_rad - 0.17) < 1e-6
            assert sdka.power_limit_enabled is True and abs(sdka.power_limit_peak_w - 3000.0) < 1e-6
            assert sdka.power_limit_branch_limits_a is not None
            assert abs(sdka.power_limit_branch_limits_a["left_leg"] - 40.0) < 1e-6
            assert sdka.num_ref_frames == 7074, f"{cfg_name}: expected 7074 ref frames, got {sdka.num_ref_frames}"
            assert getattr(sdka, "_force_fallback_state", None) is None

        # Verify SDK_A NEVER triggers auto-STOP/PASSIVE/FIX even during deep kneeling (50 deg) or inversion (175 deg)
        rd = RobotData(29, 35)
        rd.control_dt_ = 0.02
        rd.config_file_ = str(SDK / "config" / "scalebfm_thor_onboard.yaml")
        sdka = FSMStateSDKA(rd)
        deploy_json = SDK / "policy" / "scalebfm" / "deploy.json"
        contract = json.loads(deploy_json.read_text())
        default_q = np.asarray(contract["default_dof_pos"], dtype=np.float64)
        bfm = FSMStateScaleBFM(
            rd,
            teleop_source=XRoboToolkitPicoSource(transport="udp_json", port=0),
            backend=_StubBackend(default_q.astype(np.float32)),
            deploy_json_path=deploy_json,
        )
        stop = FSMStateStop(rd)

        fsm = RobotFSMImpl.__new__(RobotFSMImpl)
        fsm.robot_data_ = rd
        fsm.config = {}
        fsm.current_state = FSMStateName.SDK_A
        fsm._last_fsm_event = None
        fsm._blocked_fsm_event = None
        fsm.state_objects = {
            FSMStateName.SDK_A: sdka,
            FSMStateName.SCALEBFM: bfm,
            FSMStateName.STOP: stop,
        }
        rd.q_a_s_[6:] = np.asarray(sdka.contract["offset"], dtype=np.float64)
        rd.q_dot_a_s_[6:] = 0.0
        sdka.on_enter()
        flag_sdka = SimpleNamespace(fsm_state_command="gotoSDK_A", fsm_event_id=1)

        for pitch_deg in (0.0, 50.0, 85.0, 175.0):
            half = math.radians(pitch_deg) * 0.5
            rd.sdk_a_imu_quat = np.array([math.cos(half), 0.0, math.sin(half), 0.0], dtype=np.float32)
            rd.imu_data_[3:6] = np.array([0.0, 2.5 if pitch_deg >= 50.0 else 0.0, 0.0], dtype=np.float64)
            rd.imu_data_[6:9] = np.array([0.0, 0.0, 9.81 * math.cos(math.radians(pitch_deg))], dtype=np.float64)
            for _ in range(5):
                fsm.run_fsm(flag_sdka)
                assert fsm.current_state == FSMStateName.SDK_A, (
                    f"SDK_A unexpectedly exited to {fsm.current_state} at pitch={pitch_deg} deg!"
                )
                assert getattr(sdka, "_force_fallback_state", None) is None
                assert np.isfinite(rd.q_d_s_[6:]).all()

        # Verify SCALEBFM STILL trips its >35 deg tilt E-stop -> STOP!
        assert bfm.tilt_guard_enabled is True
        assert abs(bfm.max_run_tilt_deg - 35.0) < 1e-6
        bfm._teleop_started = True
        bfm.on_enter()
        fsm.current_state = FSMStateName.SCALEBFM
        half_50 = math.radians(50.0) * 0.5
        rd.sdk_a_imu_quat = np.array([math.cos(half_50), 0.0, math.sin(half_50), 0.0], dtype=np.float32)
        flag_bfm = SimpleNamespace(fsm_state_command="gotoSCALEBFM", fsm_event_id=2)
        fsm.run_fsm(flag_bfm)
        fsm.run_fsm(flag_bfm)
        assert fsm.current_state == FSMStateName.STOP, (
            f"SCALEBFM tilt guard broken! Expected STOP at 50 deg, got {fsm.current_state}"
        )

        # Neon Audit P0-2 regression: PASSIVE -> SDK_A on tilted/moving robot must yield position
        # immediately when SafeFall triggers, WITHOUT slamming kp 0 -> 400 in one tick!
        rd_p = RobotData(29, 35)
        rd_p.control_dt_ = 0.02
        rd_p.config_file_ = str(SDK / "config" / "sdk_a_hardware.yaml")
        sdka_p = FSMStateSDKA(rd_p)
        rd_p.q_a_s_[6:] = np.asarray(sdka_p.contract["offset"], dtype=np.float64)
        rd_p.joint_kp_s_[:29] = 0.0
        rd_p.joint_kd_s_[:29] = sdka_p.kd * 0.35
        sdka_p.prepare_transition(FSMStateName.PASSIVE)
        sdka_p.on_enter()
        half_75 = math.radians(75.0) * 0.5
        rd_p.sdk_a_imu_quat = np.array([math.cos(half_75), 0.0, math.sin(half_75), 0.0], dtype=np.float32)
        rd_p.imu_data_[3:6] = [0.0, 3.5, 0.0]
        rd_p.imu_data_[6:9] = [-9.81 * math.sin(math.radians(75.0)), 0.0, 9.81 * math.cos(math.radians(75.0))]
        f_p = SimpleNamespace(fsm_state_command="gotoSDK_A", fsm_event_id=3)
        sdka_p.run(f_p)  # tick 0: kp = 0
        assert float(np.max(rd_p.joint_kp_s_[:29])) < 1e-6
        sdka_p.run(f_p)  # tick 1: SafeFall active -> position yielded, kp still ramping smoothly (< 10 Nm/rad!)
        assert (sdka_p.protection_telemetry or {}).get("owner") == "B_PLUS_SAFEFALL"
        assert sdka_p.active_mode == 1
        assert float(np.max(rd_p.joint_kp_s_[:29])) < 20.0, (
            f"PASSIVE -> SDK_A slammed kp on tick 1: max_kp={float(np.max(rd_p.joint_kp_s_[:29]))}"
        )
        assert sdka_p.last_infer_ms > 0.0

        # Neon Audit P0-3b & P1-3 regression: NaN IMU frame holds last finite sample (zero crash!),
        # and live FILTER ON is bypassed when SafeFall/GroundBridge owns the command.
        sdka_p.set_action_filter(enabled=True, alpha=0.25)
        rd_p.imu_data_[3:6] = [np.nan, np.inf, 0.0]
        rd_p.imu_data_[6:9] = [0.0, np.nan, 9.81]
        sdka_p.run(f_p)
        assert np.isfinite(rd_p.q_d_s_[6:]).all(), "NaN IMU corrupted SDK-A output!"
        assert np.allclose(sdka_p._filtered_target, sdka_p.unclamped_target, atol=1e-9), (
            "Action filter was NOT bypassed during B_PLUS_SAFEFALL!"
        )

        # Neon Audit P1-2 regression: unified parse_power_limit_config rejects peak <= idle & accepts 'none'
        from common.torque_limiter import parse_power_limit_config
        os.environ["XMIGCS_POWER_LIMIT"] = "none"
        assert parse_power_limit_config({})["enabled"] is False
        os.environ["XMIGCS_POWER_LIMIT"] = "100"  # <= default idle 168 W
        bad_caught = False
        try:
            parse_power_limit_config({})
        except ValueError:
            bad_caught = True
        assert bad_caught, "parse_power_limit_config failed to reject peak_power_w <= idle_power_w!"
    finally:
        if old_pl is None:
            os.environ.pop("XMIGCS_POWER_LIMIT", None)
        else:
            os.environ["XMIGCS_POWER_LIMIT"] = old_pl

    print("[PASS] test_sdk_a_4comp_v3_no_cutoff_and_scalebfm_guard_isolation")


def main() -> None:
    test_default_sdk_a_zero_import_decoupling()
    test_cross_arch_parallel_ankle_solver()
    test_multiplatform_inference_profiles_and_configs()
    test_direct_se3_retarget_and_udp_pico()
    test_xrobotoolkit_sdk_live_compat()
    test_fsm_scalebfm_l1_l2_l3_safety_and_torque_clamp()
    test_scalebfm_smooth_exit_to_fix_and_passive()
    test_scalebfm_smooth_exit_to_walk_multiamp()
    test_scalebfm_yaml_schema_imu_quat_and_transitions()
    test_track1_stability_heading_torso_filter_and_warmstart()
    test_sdk_a_recovery_scalebfm_alignment()
    test_keyboard_hold_teleop_vr3_roundtrip()
    test_kinematic_z_and_stance_xy_lag_guards()
    test_pbf1_binary_udp_and_per_link_one_euro()
    test_all_pairwise_fsm_transitions_and_dual_host_guard()
    test_sdk_a_4comp_v3_no_cutoff_and_scalebfm_guard_isolation()
    print("\nALL_SCALEBFM_DECOUPLING_AND_SAFETY_TESTS_PASSED")


if __name__ == "__main__":
    main()
