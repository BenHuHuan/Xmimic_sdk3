"""Shared torque-continuous FSM transition blender & dual-host policy guard.

Guarantees two hardware safety invariants across ALL Xrobot3 FSM states:
  1. **Zero-Snap Pairwise Transitions**:
     - Every active-to-active transition latches torque-continuous `start_q` from the
       previous state's last commanded `q_d` (clamped near measured `q_a` so gravity-comp
       preload never drops to 0 Nm on tick 0).
     - Every transition latches the previous state's live `kp`/`kd` (including `kp=0` when
       exiting `PASSIVE`) and smoothly raised-cosine blends BOTH `q_d` AND `kp/kd` starting
       at exact `u = 0.0` on tick 0.
     - Optional leg vs upper-body split durations let legs take over balance quickly
       (`0.35-0.45 s`) while raised waist/arms glide down smoothly (`0.80-2.00 s`) with
       peak joint-speed capping.
  2. **Dual-Host Policy Governance (`node1` vs `Thor`)**:
     - `ScaleBFM` hardware deployment (`sim=False`) is strictly BLOCKED on CPU-only /
       `node1` x86_64 hosts (no NVIDIA GPU; ~11 ms CPU inference starves RT-99 `body_control`).
     - `Thor` (Blackwell GPU, TensorRT FP16) runs ALL policies (`SCALEBFM`, `SDK-A`,
       `MULTIAMP`/`WALK`, `DEXAMP`, `FIX`, `ZERO`, `PASSIVE`, `STOP`).
"""
from __future__ import annotations

import math
import os
import platform
import sys
import time
from typing import Optional, Tuple

import numpy as np

from FSM.fsm_base import FSMStateName

# States that actively command joint positions with positive holding/policy stiffness.
ACTIVE_CONTROL_STATES = frozenset(
    {
        FSMStateName.FIX,
        FSMStateName.ZERO,
        FSMStateName.SDK_A,
        FSMStateName.MULTIAMP,
        FSMStateName.DEXAMP,
        FSMStateName.DEXDELTA,
        FSMStateName.SCALEBFM,
        FSMStateName.STAND,
        FSMStateName.WALKAMP,
        FSMStateName.WALKDEPTH,
        FSMStateName.WALKDEPTH100HZ,
        FSMStateName.BEYONDMIMIC,
        FSMStateName.WALKLION,
        FSMStateName.WALKLIONDWAQ,
    }
)


def cosine_ease(u: float) -> float:
    """C^1 raised-cosine ease in [0, 1] with zero velocity at both endpoints."""
    if u <= 0.0:
        return 0.0
    if u >= 1.0:
        return 1.0
    return 0.5 * (1.0 - math.cos(math.pi * u))


def velocity_scaled_duration(
    start_q: np.ndarray,
    target_q: np.ndarray,
    min_s: float,
    max_s: float,
    max_vel_rad_s: float = 0.65,
) -> float:
    """Compute raised-cosine duration T so peak joint speed (pi/2)*delta/T <= max_vel."""
    if min_s <= 0.0 and max_s <= 0.0:
        return 0.0
    delta = float(np.max(np.abs(np.asarray(target_q, dtype=np.float64) - np.asarray(start_q, dtype=np.float64))))
    if not math.isfinite(delta) or delta <= 1e-6 or max_vel_rad_s <= 0.0:
        return float(max(0.0, min_s))
    needed = (0.5 * math.pi * delta) / float(max_vel_rad_s)
    return float(min(max(min_s, needed), max(min_s, max_s)))


def latch_handoff_state(
    robot_data,
    prev_state: Optional[FSMStateName],
    target_kp: np.ndarray,
    target_kd: np.ndarray,
    *,
    motor_num: int = 29,
    qd_clamp_rad: float = 0.60,
    max_kp: float = 2000.0,
    max_kd: float = 100.0,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, bool]:
    """Latch torque-continuous (start_q, start_kp, start_kd, from_passive) in serial motor order.

    Rules:
      - Coming from an active control state: start_q = clip(q_d, q_a +/- qd_clamp_rad) so
        gravity-compensation torque preload does not drop to 0 Nm on tick 0.
      - Coming from STOP / PASSIVE / startup: start_q = q_a (if finite & nonzero, else q_d).
      - Coming from PASSIVE: preserve live kp (0.0) and live kd (soft damping) so gains ramp
        smoothly up from 0 instead of slamming full stiffness on tick 0.
      - Coming from any state with positive finite gains: preserve exact live gains so there
        is zero tick-0 gain discontinuity.
    """
    tkp = np.asarray(target_kp, dtype=np.float64)
    tkd = np.asarray(target_kd, dtype=np.float64)
    if robot_data is None:
        return np.zeros(motor_num, dtype=np.float64), tkp.copy(), tkd.copy(), False

    qa = np.asarray(robot_data.q_a_s_[-motor_num:], dtype=np.float64)
    qd = np.asarray(robot_data.q_d_s_[-motor_num:], dtype=np.float64)
    has_qa = bool(qa.shape == (motor_num,) and np.isfinite(qa).all() and np.any(qa))
    has_qd = bool(qd.shape == (motor_num,) and np.isfinite(qd).all() and np.any(qd))

    from_active = prev_state in ACTIVE_CONTROL_STATES
    if from_active and has_qd:
        if has_qa:
            start_q = np.clip(qd, qa - qd_clamp_rad, qa + qd_clamp_rad).copy()
        else:
            start_q = qd.copy()
    elif has_qa:
        start_q = qa.copy()
    elif has_qd:
        start_q = qd.copy()
    else:
        start_q = np.zeros(motor_num, dtype=np.float64)

    prev_kp = np.asarray(robot_data.joint_kp_s_[:motor_num], dtype=np.float64)
    prev_kd = np.asarray(robot_data.joint_kd_s_[:motor_num], dtype=np.float64)
    kp_hi = np.maximum(tkp, max_kp)
    kd_hi = np.maximum(tkd, max_kd)

    from_passive = prev_state == FSMStateName.PASSIVE
    if from_passive:
        # Preserve actual 0 kp and soft damping kd from PASSIVE so gains ramp up smoothly.
        start_kp = np.where(np.isfinite(prev_kp) & (prev_kp >= 0.0), np.clip(prev_kp, 0.0, kp_hi), 0.0).copy()
        start_kd = np.where(np.isfinite(prev_kd) & (prev_kd >= 0.0), np.clip(prev_kd, 0.0, kd_hi), tkd * 0.35).copy()
    else:
        has_live_kp = np.isfinite(prev_kp) & (prev_kp > 0.0)
        has_live_kd = np.isfinite(prev_kd) & (prev_kd > 0.0)
        start_kp = np.where(has_live_kp, np.clip(prev_kp, 0.0, kp_hi), tkp).copy()
        start_kd = np.where(has_live_kd, np.clip(prev_kd, 0.0, kd_hi), tkd).copy()

    return start_q, start_kp, start_kd, from_passive


class JointWarmStartBlender:
    """Reusable raised-cosine position + PD-gain blender with leg/upper split.

    Always starts at exact `u = 0.0` on tick 0 (`elapsed == 0.0`), so tick 0 reproduces
    `(start_q, start_kp, start_kd)` with zero jump and zero torque discontinuity.
    """

    def __init__(self, motor_num: int = 29, leg_count: int = 12):
        self.motor_num = int(motor_num)
        self.is_leg_mask = np.zeros(self.motor_num, dtype=bool)
        self.is_leg_mask[: min(leg_count, self.motor_num)] = True
        self.start_q = np.zeros(self.motor_num, dtype=np.float64)
        self.start_kp = np.zeros(self.motor_num, dtype=np.float64)
        self.start_kd = np.zeros(self.motor_num, dtype=np.float64)
        self.leg_duration_s = 0.0
        self.upper_duration_s = 0.0
        self.gain_duration_s = 0.0
        self.elapsed_s = 0.0
        self.active = False
        self._upper_max_vel_rad_s: Optional[float] = None
        self._upper_max_duration_s: float = 2.0
        self._duration_locked: bool = True

    def reset(
        self,
        start_q: np.ndarray,
        start_kp: np.ndarray,
        start_kd: np.ndarray,
        *,
        leg_duration_s: float,
        upper_duration_s: Optional[float] = None,
        gain_duration_s: Optional[float] = None,
        upper_max_vel_rad_s: Optional[float] = None,
        upper_max_duration_s: float = 2.0,
    ) -> None:
        self.start_q = np.asarray(start_q, dtype=np.float64).copy()
        self.start_kp = np.asarray(start_kp, dtype=np.float64).copy()
        self.start_kd = np.asarray(start_kd, dtype=np.float64).copy()
        self.leg_duration_s = max(0.0, float(leg_duration_s))
        self.upper_duration_s = (
            max(self.leg_duration_s, float(upper_duration_s))
            if upper_duration_s is not None
            else self.leg_duration_s
        )
        self.gain_duration_s = (
            max(0.0, float(gain_duration_s))
            if gain_duration_s is not None
            else 0.0
        )
        self._upper_max_vel_rad_s = upper_max_vel_rad_s
        self._upper_max_duration_s = max(self.upper_duration_s, float(upper_max_duration_s))
        # If upper_max_vel_rad_s is set, adapt upper_duration_s once on tick 0 using the actual policy target.
        self._duration_locked = upper_max_vel_rad_s is None
        self.elapsed_s = 0.0
        self.active = (self.leg_duration_s > 0.0) or (self.upper_duration_s > 0.0) or (self.gain_duration_s > 0.0)

    def yield_position_keep_gains(self) -> None:
        """Immediately yield position blending (e.g. SafeFall/GroundBridge preemption)
        while allowing any in-progress `gain_duration_s` ramp (e.g. PASSIVE 0 -> kp)
        to complete smoothly without a single-tick stiffness slam."""
        if not self.active:
            return
        self.leg_duration_s = 0.0
        self.upper_duration_s = 0.0
        self._duration_locked = True
        if self.gain_duration_s <= 1e-9 or self.elapsed_s >= self.gain_duration_s - 1e-9:
            self.active = False

    def step(
        self,
        target_q: np.ndarray,
        target_kp: np.ndarray,
        target_kd: np.ndarray,
        dt: float,
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Blend (target_q, target_kp, target_kd) and advance internal timer by `dt`."""
        tq = np.asarray(target_q, dtype=np.float64)
        tkp = np.asarray(target_kp, dtype=np.float64)
        tkd = np.asarray(target_kd, dtype=np.float64)
        if not self.active:
            return tq.copy(), tkp.copy(), tkd.copy()

        if not self._duration_locked and self._upper_max_vel_rad_s is not None:
            upper_mask = ~self.is_leg_mask
            self.upper_duration_s = velocity_scaled_duration(
                self.start_q[upper_mask],
                tq[upper_mask],
                min_s=self.upper_duration_s,
                max_s=self._upper_max_duration_s,
                max_vel_rad_s=self._upper_max_vel_rad_s,
            )
            self._duration_locked = True

        t = self.elapsed_s
        b_leg = cosine_ease(t / self.leg_duration_s) if self.leg_duration_s > 1e-9 else 1.0
        b_up = cosine_ease(t / self.upper_duration_s) if self.upper_duration_s > 1e-9 else 1.0
        blend_q = np.where(self.is_leg_mask, b_leg, b_up)
        if self.gain_duration_s > 1e-9:
            b_g = cosine_ease(t / self.gain_duration_s)
            blend_g = np.full(self.motor_num, b_g, dtype=np.float64)
        else:
            blend_g = blend_q

        out_q = (1.0 - blend_q) * self.start_q + blend_q * tq
        out_kp = (1.0 - blend_g) * self.start_kp + blend_g * tkp
        out_kd = (1.0 - blend_g) * self.start_kd + blend_g * tkd

        self.elapsed_s += max(float(dt), 0.0)
        max_dur = max(self.leg_duration_s, self.upper_duration_s, self.gain_duration_s)
        if t >= max_dur - 1e-9:
            self.active = False
        return out_q, out_kp, out_kd


def check_scalebfm_host_allowed(sim: bool = False) -> Tuple[bool, str]:
    """Enforce dual-host safety policy: ScaleBFM hardware MUST NOT run on CPU-only / node1 hosts.

    Returns `(allowed, reason)`.
      - Always allowed in simulation (`sim=True`) or when `XMIGCS_ALLOW_CPU_SCALEBFM=1`.
      - On real hardware (`sim=False`), requires an NVIDIA GPU compute profile
        (`jetson_thor`, `jetson_orin_64g`, `jetson_orin_32g`, or `desktop_gpu`).
      - Hard-blocks `cpu_x86` / `cpu_arm64` (e.g. `node1` 192.168.41.1 Intel Ultra 7 without
        NVIDIA GPU, where ~11 ms CPU Transformer inference starves RT-99 `body_control`).
    """
    if sim:
        return True, "simulation"
    if os.environ.get("XMIGCS_ALLOW_CPU_SCALEBFM", "").strip().lower() in ("1", "true", "yes", "on"):
        return True, "env_override(XMIGCS_ALLOW_CPU_SCALEBFM=1)"

    from policy.scalebfm.backend import detect_compute_platform

    info = detect_compute_platform()
    key = str(info.get("platform_key", "cpu_x86"))
    prof = info.get("profile")
    label = getattr(prof, "label", key)
    if key in ("jetson_thor", "jetson_orin_64g", "jetson_orin_32g", "desktop_gpu"):
        return True, f"{key} ({label})"

    arch = platform.machine().lower()
    return (
        False,
        f"ScaleBFM real-hardware deployment is FORBIDDEN on CPU-only host "
        f"(profile={key}, arch={arch}, no NVIDIA GPU; ~11 ms CPU Transformer "
        f"inference starves RT-99 body_control on node1). Run ScaleBFM on Jetson AGX Thor "
        f"(192.168.41.2, ~/start_scalebfm.sh) instead! Non-BFM policies (SDK-A / WALK / DEXAMP) "
        f"remain allowed on node1.",
    )


def emit_console_error(msg: str) -> None:
    """Mirror critical startup guard errors to TG_CONSOLE_FD (operator terminal) and stderr."""
    print(msg, file=sys.stderr, flush=True)
    fd_str = os.environ.get("TG_CONSOLE_FD")
    if fd_str:
        try:
            os.write(int(fd_str), (msg + "\n").encode("utf-8", errors="replace"))
        except OSError:
            pass


def check_no_duplicate_motor_controller(
    ros_node,
    *,
    discovery_timeout_s: float = 0.70,
    poll_dt_s: float = 0.05,
    topics: Tuple[str, ...] = ("/leg/cmd_ctrl", "/waist/cmd_ctrl", "/arm/cmd_ctrl"),
) -> None:
    """Poll DDS discovery and abort if another host/process already publishes motor commands."""
    deadline = time.monotonic() + max(float(discovery_timeout_s), 0.0)
    step_s = max(float(poll_dt_s), 0.01)
    while True:
        conflicts = []
        for topic in topics:
            try:
                pubs = ros_node.get_publishers_info_by_topic(topic)
            except Exception:
                pubs = []
            for p in pubs:
                nname = getattr(p, "node_name", "unknown")
                if nname:
                    conflicts.append(f"{nname}({topic})")
        if conflicts:
            summary = ", ".join(sorted(set(conflicts)))
            err_msg = (
                f"[DualHostGuard] Refusing to start: another live controller is already publishing "
                f"motor commands on ROS_DOMAIN_ID={os.environ.get('ROS_DOMAIN_ID', '0')}: {summary}. "
                f"Stop the controller on the other host (node1 or Thor) first! "
                f"(Override only for diagnostics with XMIGCS_SKIP_DUP_CTRL_CHECK=1)"
            )
            emit_console_error(err_msg)
            raise RuntimeError(err_msg)
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            break
        time.sleep(min(step_s, rem))
