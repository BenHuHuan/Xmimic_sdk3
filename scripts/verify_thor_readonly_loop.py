#!/usr/bin/env python3
"""STRICTLY READ-ONLY Jetson Thor <-> body_control + UDP:9765 end-to-end dry-run verifier.

Safety guarantee:
  - Creates ZERO ROS 2 motor command publishers (`/leg|/waist|/arm/cmd_ctrl` are NEVER opened).
  - Only subscribes read-only to `/leg/status`, `/waist/status`, `/arm/status`, `/imu/status`.
  - Runs the REAL `scalebfm_thor_onboard.yaml` + `FSMStateScaleBFM` + `policy_thor_fp16.engine`
    (TensorRT 10 FP16 + CUDA Graph) + `PurePythonFuncSPTrans` (parallel ankle FK/IK) +
    PR #32 `clamp_pd_target_by_total_power(3000W, 40A/leg)` + real `XRoboToolkitPicoSource`
    listening on UDP 0.0.0.0:9765 (fed by `node1` 192.168.41.1 over gigabit Ethernet).
"""
from __future__ import annotations

import argparse
import json
import math
import queue
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Dict

import numpy as np
import rclpy
import yaml
from bodyctrl_msgs.msg import Imu, MotorStatusMsg
from rclpy.node import Node
from scipy.spatial.transform import Rotation

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "sdk"))

from common.body_id_map import BodyServoIdMap
from common.parallel_ankle import FuncSPTrans, guard_ankle_diamond, project_parallel_ankle_torque
from common.robot_data import RobotData
from common.torque_limiter import clamp_pd_target_by_total_power
from policy.scalebfm.fsm_scalebfm import FSMStateScaleBFM


class ReadOnlyHardwareProbe(Node):
    """Subscribes read-only to body_control topics; creates ZERO publishers."""

    def __init__(self) -> None:
        super().__init__("scalebfm_thor_readonly_smoke")
        self.id_map = BodyServoIdMap()
        self.id_map.body_can_id_map_init()
        # O(1) latest-message slots (matches real robot_interface.py PeekableQueue;
        # avoids unpacking 29 motors 1000x/sec under the Python GIL).
        self.last_msgs: Dict[str, Any] = {"leg": None, "waist": None, "arm": None, "imu": None}
        self.counts = {"leg": 0, "waist": 0, "arm": 0, "imu": 0}

        self.create_subscription(MotorStatusMsg, "/leg/status", lambda m: self._on_msg("leg", m), 1)
        self.create_subscription(MotorStatusMsg, "/waist/status", lambda m: self._on_msg("waist", m), 1)
        self.create_subscription(MotorStatusMsg, "/arm/status", lambda m: self._on_msg("arm", m), 1)
        self.create_subscription(Imu, "/imu/status", lambda m: self._on_msg("imu", m), 1)

    def _on_msg(self, key: str, msg: Any) -> None:
        self.last_msgs[key] = msg
        self.counts[key] += 1

    def snapshot(self) -> Dict[str, Any]:
        q_p = np.zeros(29, dtype=np.float64)
        dq_p = np.zeros(29, dtype=np.float64)
        tau_p = np.zeros(29, dtype=np.float64)
        for grp in ("leg", "waist", "arm"):
            msg = self.last_msgs[grp]
            if msg is not None:
                for st in msg.status:
                    idx = self.id_map.get_index_by_id(st.name)
                    if 0 <= idx < 29:
                        q_p[idx] = float(st.pos)
                        dq_p[idx] = float(st.speed)
                        tau_p[idx] = float(st.current)
        imu = self.last_msgs["imu"]
        if imu is not None:
            imu_quat_wxyz = np.array(
                [imu.orientation.w, imu.orientation.x, imu.orientation.y, imu.orientation.z],
                dtype=np.float64,
            )
            imu_euler_rpy = np.array([imu.euler.roll, imu.euler.pitch, imu.euler.yaw], dtype=np.float64)
            imu_gyro = np.array(
                [imu.angular_velocity.x, imu.angular_velocity.y, imu.angular_velocity.z],
                dtype=np.float64,
            )
        else:
            imu_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            imu_euler_rpy = np.zeros(3, dtype=np.float64)
            imu_gyro = np.zeros(3, dtype=np.float64)
        return {
            "q_p": q_p,
            "dq_p": dq_p,
            "tau_p": tau_p,
            "imu_quat_wxyz": imu_quat_wxyz,
            "imu_euler_rpy": imu_euler_rpy,
            "imu_gyro": imu_gyro,
            "counts": dict(self.counts),
        }


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--config", type=Path, default=ROOT / "sdk/config/scalebfm_thor_onboard.yaml")
    p.add_argument("--ticks", type=int, default=250, help="Number of 50 Hz read-only dry-run ticks")
    p.add_argument("--udp-wait-s", type=float, default=10.0)
    args = p.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    ri_cfg = cfg["robot_interface"]
    pl_cfg = ri_cfg["power_limit"]
    pct = np.asarray(pl_cfg["power_ct_scale"], dtype=np.float64)
    r_ohm = np.full(29, float(pl_cfg["winding_resistance_ohm"]), dtype=np.float64)
    br_lim = {str(k): float(v) for k, v in pl_cfg["branch_current_limits_a"].items()}
    zero_pos = np.asarray(ri_cfg["zero_pos"], dtype=np.float64)
    ct_scale = np.asarray(ri_cfg["ct_scale"], dtype=np.float64)

    rclpy.init()
    node = ReadOnlyHardwareProbe()
    spin_stop = threading.Event()

    def _spinner() -> None:
        while rclpy.ok() and not spin_stop.is_set():
            rclpy.spin_once(node, timeout_sec=0.01)

    t_spin = threading.Thread(target=_spinner, daemon=True)
    t_spin.start()

    try:
        # 1. Wait for live body_control sensor frames (READ-ONLY)
        t0 = time.monotonic()
        while time.monotonic() - t0 < 5.0:
            snap = node.snapshot()
            if all(snap["counts"][k] > 0 for k in ("leg", "waist", "arm", "imu")):
                break
            time.sleep(0.05)
        snap = node.snapshot()
        assert all(snap["counts"][k] > 0 for k in ("leg", "waist", "arm", "imu")), (
            f"Missing live body_control topics: {snap['counts']}"
        )

        # Verify real-robot IMU quat vs Euler frame parity
        q_msg = snap["imu_quat_wxyz"]
        q_norm = float(np.linalg.norm(q_msg))
        r_quat = Rotation.from_quat(q_msg / max(q_norm, 1e-8), scalar_first=True)
        r_eul = Rotation.from_euler("xyz", snap["imu_euler_rpy"])
        imu_parity_deg = float(np.rad2deg((r_quat.inv() * r_eul).magnitude()))
        print(
            f"[READONLY-THOR] Live body_control connected (counts={snap['counts']})\n"
            f"  IMU quat_norm={q_norm:.5f}, euler_rpy_deg={np.round(np.rad2deg(snap['imu_euler_rpy']), 2).tolist()}, "
            f"quat_vs_euler_diff={imu_parity_deg:.3f} deg",
            flush=True,
        )

        # 2. Initialize real FSMStateScaleBFM with scalebfm_thor_onboard.yaml (TRT FP16 + UDP 9765)
        rd = RobotData(29, 35)
        rd.control_dt_ = 0.02
        rd.config_file_ = str(args.config)
        bfm = FSMStateScaleBFM(rd)
        sp = FuncSPTrans()
        ankle_idx = np.array([4, 5, 10, 11], dtype=int)

        bfm.teleop.start()
        bfm._teleop_started = True
        print(
            f"[READONLY-THOR] FSMStateScaleBFM ready: backend={bfm.backend.active_backend}, "
            f"ankle_solver={type(sp).__name__}, waiting for UDP:{cfg['scalebfm']['teleop']['port']}...",
            flush=True,
        )

        tw = time.monotonic()
        while time.monotonic() - tw < args.udp_wait_s:
            h = bfm.teleop.health()
            if h.connected and h.total_frames >= 3:
                break
            time.sleep(0.05)
        h = bfm.teleop.health()
        assert h.connected and h.total_frames >= 3, f"Did not receive UDP teleop frames on :9765 (health={h})"
        print(
            f"[READONLY-THOR] Live UDP:9765 teleop LOCKED: frames={h.total_frames}, "
            f"ankles_valid={h.ankles_valid}, age={h.frame_age_s*1000:.1f}ms, retarget={h.retarget_ms:.3f}ms",
            flush=True,
        )

        # Populate initial RobotData from live body_control and enter ScaleBFM (read-only!)
        def _sync_rd_from_hw() -> None:
            s = node.snapshot()
            q_p = s["q_p"] - zero_pos
            dq_p = s["dq_p"]
            tau_p = s["tau_p"] * ct_scale
            rd.q_a_p_[6:] = q_p
            rd.q_dot_a_p_[6:] = dq_p
            rd.tau_a_p_[6:] = tau_p
            rd.q_a_s_[6:] = q_p
            rd.q_dot_a_s_[6:] = dq_p
            rd.tau_a_s_[6:] = tau_p
            # Parallel -> serial ankles
            sp.set_p_est(q_p[ankle_idx], dq_p[ankle_idx], tau_p[ankle_idx])
            sp.calcFK()
            sp.calcIK()
            ok, q_s, dq_s, tau_s = sp.get_s_state()
            assert ok and np.isfinite(q_s).all(), "PurePythonFuncSPTrans FK/IK failed on live hardware pose"
            rd.q_a_s_[6 + ankle_idx] = q_s
            rd.q_dot_a_s_[6 + ankle_idx] = dq_s
            rd.tau_a_s_[6 + ankle_idx] = tau_s
            rd.sdk_a_imu_quat = s["imu_quat_wxyz"].copy()
            rd.imu_data_[0] = s["imu_euler_rpy"][2]
            rd.imu_data_[1] = s["imu_euler_rpy"][1]
            rd.imu_data_[2] = s["imu_euler_rpy"][0]
            rd.imu_data_[3:6] = s["imu_gyro"]

        _sync_rd_from_hw()
        bfm.on_enter()
        # Disable runtime tilt E-stop ONLY for read-only bench dry-run if real robot is currently seated/folded
        bfm.tilt_guard_enabled = False

        tick_ms = []
        infer_ms = []
        ankle_ms = []
        p_before_max = 0.0
        p_after_max = 0.0
        pl_clips = 0
        flag = SimpleNamespace(fsm_state_command="gotoSCALEBFM")

        for k in range(args.ticks):
            t_loop = time.perf_counter()
            _sync_rd_from_hw()
            bfm.run(flag)
            # Run PR #32 power & per-branch limiter (in-memory only, NEVER published!)
            q_d_safe, _tau_d, alpha, p_b, p_a, clipped = clamp_pd_target_by_total_power(
                q_d=rd.q_d_s_[6:],
                q_a=rd.q_a_s_[6:],
                q_dot_a=rd.q_dot_a_s_[6:],
                kp=rd.joint_kp_s_,
                kd=rd.joint_kd_s_,
                peak_power_w=float(pl_cfg["peak_power_w"]),
                idle_power_w=float(pl_cfg["idle_power_w"]),
                efficiency=float(pl_cfg["efficiency"]),
                ct_scale=pct,
                winding_resistance_ohm=r_ohm,
                branch_current_limits_a=br_lim,
                bus_voltage_v=float(pl_cfg["bus_voltage_v"]),
            )
            # Run serial -> parallel ankle command projection (in-memory only, NEVER published!)
            t_ank = time.perf_counter()
            q_d_ank = guard_ankle_diamond(q_d_safe[ankle_idx])
            q_a_ank = rd.q_a_s_[6 + ankle_idx]
            dq_a_ank = rd.q_dot_a_s_[6 + ankle_idx]
            tau_s_ank = rd.joint_kp_s_[ankle_idx] * (q_d_ank - q_a_ank) - rd.joint_kd_s_[ankle_idx] * dq_a_ank
            tau_s_proj, _, _, _ = project_parallel_ankle_torque(q_a_ank, tau_s_ank, motor_limit_nm=np.full(4, 50.0))
            sp.set_s_des(q_d_ank, np.zeros(4), tau_s_proj)
            sp.calc_joint_pos_ref()
            sp.calc_joint_tor_des()
            ok_p, q_dp, dq_dp, tau_dp = sp.get_p_des()
            ankle_ms.append((time.perf_counter() - t_ank) * 1000.0)
            assert ok_p and np.isfinite(q_dp).all() and np.isfinite(tau_dp).all()
            assert np.isfinite(q_d_safe).all()

            p_before_max = max(p_before_max, float(p_b))
            p_after_max = max(p_after_max, float(p_a))
            if clipped:
                pl_clips += 1
            infer_ms.append(float(bfm.backend.last_infer_ms))
            elapsed_ms = (time.perf_counter() - t_loop) * 1000.0
            tick_ms.append(elapsed_ms)

            rem = 0.02 - (time.perf_counter() - t_loop)
            if rem > 0:
                time.sleep(rem)

        bfm.shutdown()
        end_snap = node.snapshot()
        end_h = bfm.teleop.health()
        summary = {
            "mode": "STRICTLY_READ_ONLY_ZERO_PUBLISHERS",
            "publishers_created": 0,
            "ticks_completed": args.ticks,
            "backend": bfm.backend.active_backend,
            "ankle_solver": type(sp).__name__,
            "active_mode": bfm.last_telemetry.get("active_mode"),
            "degraded_l1": bfm.last_telemetry.get("degraded_l1"),
            "degraded_l2": bfm.last_telemetry.get("degraded_l2"),
            "udp_frames_received": end_h.total_frames,
            "udp_age_ms": round(end_h.frame_age_s * 1000.0, 2),
            "retarget_ms": round(end_h.retarget_ms, 3),
            "ros2_rx_counts": end_snap["counts"],
            "imu_quat_vs_euler_diff_deg": round(imu_parity_deg, 3),
            "imu_euler_rpy_deg": [round(float(x), 2) for x in np.rad2deg(end_snap["imu_euler_rpy"])],
            "trt_infer_ms_median": round(float(np.median(infer_ms)), 3),
            "trt_infer_ms_p99": round(float(np.percentile(infer_ms, 99)), 3),
            "ankle_s2p_ms_median": round(float(np.median(ankle_ms)), 3),
            "full_tick_ms_median": round(float(np.median(tick_ms)), 3),
            "full_tick_ms_p99": round(float(np.percentile(tick_ms, 99)), 3),
            "full_tick_ms_max": round(float(np.max(tick_ms)), 3),
            "power_limit_peak_w": float(pl_cfg["peak_power_w"]),
            "p_before_max_w": round(p_before_max, 1),
            "p_after_max_w": round(p_after_max, 1),
            "pl_clip_ticks": pl_clips,
        }
        print("\n=== THOR READ-ONLY E2E DRY-RUN SUMMARY ===", flush=True)
        print(json.dumps(summary, indent=2), flush=True)
        assert summary["full_tick_ms_max"] < 20.0, f"Full tick max exceeded 50 Hz budget: {summary['full_tick_ms_max']}ms"
        assert summary["full_tick_ms_p99"] < 19.5, f"Full tick p99 too high: {summary['full_tick_ms_p99']}ms"
        assert summary["p_after_max_w"] <= float(pl_cfg["peak_power_w"]) + 5.0
        print("\nTHOR_READONLY_E2E_DRYRUN_PASSED", flush=True)
    finally:
        spin_stop.set()
        t_spin.join(timeout=2.0)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
