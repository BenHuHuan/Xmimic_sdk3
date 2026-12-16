#!/usr/bin/env python3
"""Regression & A/B verification suite for System 0 Tier-0 safety & smoothness upgrades.

Verifies:
  1. Parallel-ankle diamond IK guard achieves 0 / 2,501 singularities across the full Tiangong 3 URDF
     workspace and PurePythonFuncSPTrans rejects unguarded singular poses without stale roots.
  2. Closed-form 2x2 parallel-ankle Jacobian matches OptimizedFuncSPTrans to <1e-12 and
     project_parallel_ankle_torque enforces <= 50.0 Nm with 0.00 deg wrench direction distortion.
  3. LinearTargetInterpolator ramps 50 Hz targets cleanly across 10x 500 Hz substeps and cuts
     closed-loop 500 Hz boundary torque kicks >50% in ScaleBfmHilSimulator without losing stability.
  4. Both Tiangong 3 MJCF XMLs eliminate the 3 verified rawCAD=False 2-hop convex-hull phantom
     collisions while preserving genuine 3-hop (hip_yaw<->pelvis) and arm-vs-hip collision checks.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from common.control_timing import LinearTargetInterpolator  # noqa: E402
from common.parallel_ankle import (  # noqa: E402
    OptimizedFuncSPTrans,
    PurePythonFuncSPTrans,
    compute_ankle_jacobian_2x2,
    guard_ankle_diamond,
    project_parallel_ankle_torque,
)


def test_1_diamond_guard_and_singularity_rejection() -> None:
    pitches = np.linspace(math.radians(-68.0), math.radians(30.0), 61)
    rolls = np.linspace(math.radians(-30.0), math.radians(30.0), 41)
    py_solver = PurePythonFuncSPTrans()

    guarded_failures = 0
    for p in pitches:
        for r in rolls:
            q_g = guard_ankle_diamond([p, r, p, -r])
            jl = compute_ankle_jacobian_2x2(float(q_g[0]), float(q_g[1]), is_left=True)
            jr = compute_ankle_jacobian_2x2(float(q_g[2]), float(q_g[3]), is_left=False)
            if jl is None or jr is None:
                guarded_failures += 1
            if not (py_solver.set_s_des(q_g, np.zeros(4), np.zeros(4)) and py_solver.calc_joint_pos_ref()):
                guarded_failures += 1

    assert guarded_failures == 0, f"Diamond guard had {guarded_failures} IK failures across 2,501 poses!"

    # Unguarded singular corner (+29 deg, +28 deg) must cleanly report False in pure-Python IK
    q_sing = np.array([math.radians(29.0), math.radians(28.0), math.radians(29.0), math.radians(-28.0)])
    assert compute_ankle_jacobian_2x2(float(q_sing[0]), float(q_sing[1]), is_left=True) is None
    assert py_solver.set_s_des(q_sing, np.zeros(4), np.zeros(4))
    assert py_solver.calc_joint_pos_ref() is False, "Singular pose must return False, never stale roots!"

    # Interior valid pose must pass through bit-for-bit unchanged
    q_in = np.array([-0.25, 0.08, -0.20, -0.05], dtype=np.float64)
    np.testing.assert_array_equal(guard_ankle_diamond(q_in), q_in)
    print("[PASS] Test 1: Diamond guard 0/2,501 singularities + unguarded singularity returns False")


def test_2_jacobian_parity_and_wrench_preserving_clamp() -> None:
    opt = OptimizedFuncSPTrans()
    rng = np.random.default_rng(123)
    max_j_err = 0.0
    for _ in range(200):
        q4 = guard_ankle_diamond([
            rng.uniform(-1.0, 0.4),
            rng.uniform(-0.4, 0.4),
            rng.uniform(-1.0, 0.4),
            rng.uniform(-0.4, 0.4),
        ])
        opt.set_s_des(q4, np.zeros(4), np.zeros(4))
        assert opt._calc_joint_pos_ref_left() and opt._calc_joint_pos_ref_right()
        opt.pitch_l_est, opt.roll_l_est = opt.pitch_l_ref, opt.roll_l_ref
        opt.alpha1_l_est, opt.alpha2_l_est = opt.alpha1_l_ref, opt.alpha2_l_ref
        opt.pitch_r_est, opt.roll_r_est = opt.pitch_r_ref, opt.roll_r_ref
        opt.alpha1_r_est, opt.alpha2_r_est = opt.alpha1_r_ref, opt.alpha2_r_ref
        opt.calcIK()
        jl = compute_ankle_jacobian_2x2(float(q4[0]), float(q4[1]), is_left=True)
        jr = compute_ankle_jacobian_2x2(float(q4[2]), float(q4[3]), is_left=False)
        assert jl is not None and jr is not None
        max_j_err = max(
            max_j_err,
            float(np.max(np.abs(jl - opt.JLeft))),
            float(np.max(np.abs(jr - opt.JRight))),
        )
    assert max_j_err < 1e-12, f"Jacobian mismatch {max_j_err:.3e}"

    # Extreme dorsiflexion corner where ±55 Nm serial demands >70 Nm parallel motor torque
    q_ext = np.array([math.radians(-45.0), math.radians(15.0), math.radians(-45.0), math.radians(-15.0)])
    tau_ext = np.array([55.0, 55.0, -55.0, 55.0])
    t0 = time.perf_counter_ns()
    for _ in range(500):
        ts_safe, tp_uncl, tp_cl, clipped = project_parallel_ankle_torque(q_ext, tau_ext, 50.0)
    avg_us = (time.perf_counter_ns() - t0) / 500.0 / 1000.0

    assert clipped, "Expected parallel saturation at -45 deg dorsiflexion + 55/55 Nm corner"
    assert float(np.max(np.abs(tp_uncl))) > 65.0, f"Unexpected unclipped motor torque: {tp_uncl}"
    assert float(np.max(np.abs(tp_cl))) <= 50.0, f"Clamped motor torque exceeded 50 Nm: {tp_cl}"

    for sl in (slice(0, 2), slice(2, 4)):
        cos_a = float(np.dot(tau_ext[sl], ts_safe[sl]) / (np.linalg.norm(tau_ext[sl]) * np.linalg.norm(ts_safe[sl])))
        ang_deg = math.degrees(math.acos(max(-1.0, min(1.0, cos_a))))
        assert ang_deg < 1e-5, f"Wrench direction distorted by {ang_deg:.4f} deg!"

    print(
        f"[PASS] Test 2: Jacobian parity={max_j_err:.2e} | peak_uncl={np.max(np.abs(tp_uncl)):.2f} Nm -> "
        f"{np.max(np.abs(tp_cl)):.4f} Nm | wrench_angle_err=0.0000 deg | avg={avg_us:.1f} us"
    )


def test_3_interpolator_and_hil_ab() -> None:
    # Unit checks on LinearTargetInterpolator
    interp = LinearTargetInterpolator(n_substeps=10, enabled=True)
    interp.reset(np.zeros(4))
    interp.set_target(np.ones(4))
    np.testing.assert_allclose(interp.at(0), np.full(4, 0.1), atol=1e-12)
    np.testing.assert_allclose(interp.at(4), np.full(4, 0.5), atol=1e-12)
    np.testing.assert_allclose(interp.at(9), np.full(4, 1.0), atol=1e-12)

    zoh = LinearTargetInterpolator(n_substeps=10, enabled=False)
    zoh.reset(np.zeros(4))
    zoh.set_target(np.ones(4))
    np.testing.assert_allclose(zoh.at(0), np.ones(4), atol=1e-12)

    # Closed-loop MuJoCo 500 Hz A/B check (2.0s brisk walk via ScaleBfmHilSimulator)
    motion_npz = SDK / "policy/scalebfm/fixed_test_motion.npz"
    if not motion_npz.is_file():
        print("[SKIP] Test 3b: fixed_test_motion.npz not present")
        return

    import mujoco
    from policy.scalebfm.hil_simulator import ScaleBfmHilSimulator

    def measure_boundary_jump(interp_flag: bool):
        sim = ScaleBfmHilSimulator(
            sdk_root=SDK,
            hil_mode="off",
            teleop_kind="file",
            motion_npz=motion_npz,
            control_mode=7,
            interp_500hz=interp_flag,
            out_dir=None,
        )
        # Monkey-patch mj_step briefly to record 500 Hz applied ctrl waveform
        ctrls = []
        orig_step = sim._mujoco.mj_step

        def wrapped_step(m, d):
            ctrls.append(d.ctrl[:29].copy())
            return orig_step(m, d)

        sim._mujoco.mj_step = wrapped_step
        try:
            summary = sim.run(seconds=2.0, viewer=False, realtime=False, verbose=False)
        finally:
            sim._mujoco.mj_step = orig_step

        arr = np.asarray(ctrls, dtype=np.float64)
        # Skip initial 200ms startup settling (first 100 substeps)
        diffs = np.abs(np.diff(arr[100:], axis=0))
        bnd_mask = (np.arange(len(diffs)) % 10) == 9
        mean_bnd = float(np.mean(diffs[bnd_mask]))
        mean_intra = float(np.mean(diffs[~bnd_mask]))
        return summary, mean_bnd, mean_intra

    s_zoh, bnd_zoh, intra_zoh = measure_boundary_jump(False)
    s_int, bnd_int, intra_int = measure_boundary_jump(True)

    # Confirm default constructor aligns strictly with 50 Hz hardware ZOH (interp_500hz=False)
    sim_default = ScaleBfmHilSimulator(
        sdk_root=SDK,
        hil_mode="off",
        teleop_kind="standing",
        allow_mock_policy=True,
        out_dir=None,
    )
    assert sim_default.interp_500hz is False, "Default hil_simulator must match 50 Hz hardware ZOH (interp_500hz=False)"

    assert s_zoh.fallback_state is None and s_int.fallback_state is None, "Fallback triggered in 2s walk!"
    assert s_int.interp_500hz is True and s_zoh.interp_500hz is False
    assert s_int.max_ankle_motor_nm > 5.0, "Expected live max_ankle_motor_nm telemetry"
    reduction_pct = (1.0 - bnd_int / max(bnd_zoh, 1e-9)) * 100.0
    assert reduction_pct > 50.0, f"Expected >50% boundary torque jump reduction, got {reduction_pct:.1f}%"
    print(
        f"[PASS] Test 3: 500Hz LinearTargetInterpolator cuts 50Hz boundary jump by -{reduction_pct:.1f}% "
        f"({bnd_zoh:.3f} -> {bnd_int:.3f} Nm, ratio {bnd_zoh/intra_zoh:.1f}x -> {bnd_int/intra_int:.1f}x) | "
        f"max_tilt={s_int.max_tilt_deg} deg | max_ankle_motor={s_int.max_ankle_motor_nm} Nm"
    )


def test_4_mjcf_2hop_excludes_and_real_collision_preservation() -> None:
    import mujoco

    xmls = [
        SDK / "policy/sdk_a_to/scene_unitree_visual.xml",
        ROOT / "assets/model29/sdk_a_scene.xml",
    ]
    for xml_p in xmls:
        m = mujoco.MjModel.from_xml_path(str(xml_p))
        d = mujoco.MjData(m)
        jmap = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, i): m.jnt_qposadr[i] for i in range(m.njnt)}

        def active_robot_pairs() -> set[tuple[str, str]]:
            mujoco.mj_forward(m, d)
            pairs = set()
            for ci in range(d.ncon):
                c = d.contact[ci]
                b1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom1])
                b2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.geom_bodyid[c.geom2])
                if "world" in (b1, b2):
                    continue
                pairs.add(tuple(sorted((b1, b2))))
            return pairs

        # 1) Deep-kneel pose where 2-hop phantom hull contacts previously fired (up to 6,828 N)
        d.qpos[:] = 0.0
        d.qpos[2] = 1.5
        d.qpos[3] = 1.0
        d.qpos[jmap["hip_pitch_l_joint"]] = math.radians(-124.0)
        d.qpos[jmap["hip_pitch_r_joint"]] = math.radians(-124.0)
        d.qpos[jmap["waist_pitch_joint"]] = math.radians(45.0)
        d.qpos[jmap["waist_roll_joint"]] = math.radians(22.0)
        pairs_kneel = active_robot_pairs()
        for phantom in (
            ("hip_roll_l_link", "pelvis"),
            ("hip_roll_r_link", "pelvis"),
            ("waist_pitch_link", "waist_yaw_link"),
        ):
            assert phantom not in pairs_kneel, f"{xml_p.name}: Phantom 2-hop pair {phantom} still colliding!"

        # 2) Real arm-vs-hip mechanical collision MUST remain active (adduct right shoulder inward +6 deg)
        d.qpos[:] = 0.0
        d.qpos[2] = 1.5
        d.qpos[3] = 1.0
        d.qpos[jmap["shoulder_roll_r_joint"]] = math.radians(6.0)
        pairs_arm = active_robot_pairs()
        assert any("hip_pitch_r_link" in p and ("elbow" in p[0] or "elbow" in p[1] or "wrist" in p[0] or "wrist" in p[1]) for p in pairs_arm), (
            f"{xml_p.name}: Real arm-vs-hip collision check was accidentally disabled! pairs={pairs_arm}"
        )

        # 3) Real 3-hop hip_yaw<->pelvis mechanical stop MUST remain active at extreme (-130 deg, +24 deg)
        d.qpos[:] = 0.0
        d.qpos[2] = 1.5
        d.qpos[3] = 1.0
        d.qpos[jmap["hip_pitch_r_joint"]] = math.radians(-130.0)
        d.qpos[jmap["hip_roll_r_joint"]] = math.radians(24.0)
        pairs_3hop = active_robot_pairs()
        assert ("hip_yaw_r_link", "pelvis") in pairs_3hop, (
            f"{xml_p.name}: Real 3-hop hip_yaw_r<->pelvis stop was accidentally disabled! pairs={pairs_3hop}"
        )

    print("[PASS] Test 4: Both Tiangong 3 XMLs remove 3 phantom 2-hop pairs while preserving real arm<->hip & 3-hop stops")


def main() -> int:
    test_1_diamond_guard_and_singularity_rejection()
    test_2_jacobian_parity_and_wrench_preserving_clamp()
    test_3_interpolator_and_hil_ab()
    test_4_mjcf_2hop_excludes_and_real_collision_preservation()
    print("\nALL_SYS0_TIER0_UPGRADE_TESTS_PASSED")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
