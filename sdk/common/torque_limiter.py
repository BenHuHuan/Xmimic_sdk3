"""Simulation-aligned PD torque-limit protection for Xrobot3 hardware & sim.

Ensures that position targets (and parallel-ankle sptlib commands) sent to motor
drivers never generate onboard PD torques exceeding the simulation actuator
effort limits (`deploy.json['effort']` / `sdk_a_scene.xml` `ctrlrange`).
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any, Dict, Tuple

import numpy as np


DEFAULT_CONTRACT_PATH = (
    Path(__file__).resolve().parents[1] / "policy" / "sdk_a_to" / "deploy.json"
)


def load_sim_effort_limits(
    contract_path: str | Path | None = None,
    explicit_limits: list[float] | np.ndarray | None = None,
    scale: float = 1.0,
    expected_dof: int = 29,
) -> np.ndarray:
    """Load 29-DOF simulation effort limits (Nm) and apply positive scale."""
    scale = float(scale)
    if not np.isfinite(scale) or scale <= 0.0:
        raise ValueError(f"torque_limit_scale must be finite and > 0, got {scale}")

    if explicit_limits is not None:
        effort = np.asarray(explicit_limits, dtype=np.float64)
    else:
        path = Path(contract_path) if contract_path else DEFAULT_CONTRACT_PATH
        contract = json.loads(path.read_text())
        effort = np.asarray(contract["effort"], dtype=np.float64)

    if effort.shape != (expected_dof,) or not np.isfinite(effort).all() or np.any(effort <= 0.0):
        raise ValueError(
            f"Invalid simulation effort limits: shape={effort.shape}, values={effort}"
        )
    return effort * scale


def clamp_pd_target_by_torque(
    q_d: np.ndarray,
    q_a: np.ndarray,
    q_dot_a: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    effort_limit: np.ndarray,
    q_dot_d: np.ndarray | None = None,
    tau_d: np.ndarray | None = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Bound `(q_d, tau_d)` so `kp*(q_d - q_a) + kd*(q_dot_d - q_dot_a) + tau_d` stays in `[-effort_limit, +effort_limit]`.

    Unsaturated joints (`|tau_raw| <= effort_limit`) preserve `q_d` and `tau_d`
    bit-for-bit without floating-point perturbation.

    Returns:
        `(q_d_safe, tau_d_safe, tau_raw, tau_clip, clipped_mask)`
    """
    q_d_arr = np.asarray(q_d, dtype=np.float64)
    q_a_arr = np.asarray(q_a, dtype=np.float64)
    dq_a_arr = np.asarray(q_dot_a, dtype=np.float64)
    kp_arr = np.asarray(kp, dtype=np.float64)
    kd_arr = np.asarray(kd, dtype=np.float64)
    lim_arr = np.asarray(effort_limit, dtype=np.float64)
    dq_d_arr = np.zeros_like(q_d_arr) if q_dot_d is None else np.asarray(q_dot_d, dtype=np.float64)
    tau_d_arr = np.zeros_like(q_d_arr) if tau_d is None else np.asarray(tau_d, dtype=np.float64)

    n = q_d_arr.shape[0]
    for arr, name in (
        (q_d_arr, "q_d"),
        (q_a_arr, "q_a"),
        (dq_a_arr, "q_dot_a"),
        (kp_arr, "kp"),
        (kd_arr, "kd"),
        (lim_arr, "effort_limit"),
        (dq_d_arr, "q_dot_d"),
        (tau_d_arr, "tau_d"),
    ):
        if arr.shape != (n,) or not np.isfinite(arr).all():
            raise FloatingPointError(f"Non-finite or mismatched shape in torque limiter input '{name}'")
    if np.any(lim_arr <= 0.0) or np.any(kp_arr < 0.0) or np.any(kd_arr < 0.0):
        raise ValueError("Invalid negative gains or non-positive effort_limit")

    damping_term = kd_arr * (dq_d_arr - dq_a_arr)
    tau_raw = kp_arr * (q_d_arr - q_a_arr) + damping_term + tau_d_arr
    clipped_mask = np.abs(tau_raw) > lim_arr

    q_d_safe = q_d_arr.copy()
    tau_d_safe = tau_d_arr.copy()
    tau_clip = np.clip(tau_raw, -lim_arr, lim_arr)

    if np.any(clipped_mask):
        pos_ctrl = clipped_mask & (kp_arr > 1e-8)
        if np.any(pos_ctrl):
            # Use a tiny sub-mNm safety margin (1 - 1e-6) on saturated joints so
            # downstream float32 wire serialization never rounds 1 ULP over effort_limit.
            safe_tau = np.clip(tau_raw[pos_ctrl], -lim_arr[pos_ctrl] * (1.0 - 1e-6), lim_arr[pos_ctrl] * (1.0 - 1e-6))
            q_d_safe[pos_ctrl] = (
                q_a_arr[pos_ctrl]
                + (safe_tau - damping_term[pos_ctrl] - tau_d_arr[pos_ctrl]) / kp_arr[pos_ctrl]
            )
            tau_clip[pos_ctrl] = safe_tau

        tor_ctrl = clipped_mask & (kp_arr <= 1e-8)
        if np.any(tor_ctrl):
            safe_tau = np.clip(tau_raw[tor_ctrl], -lim_arr[tor_ctrl] * (1.0 - 1e-6), lim_arr[tor_ctrl] * (1.0 - 1e-6))
            tau_d_safe[tor_ctrl] = safe_tau - damping_term[tor_ctrl]
            tau_clip[tor_ctrl] = safe_tau

    return q_d_safe, tau_d_safe, tau_raw, tau_clip, clipped_mask


def clamp_parallel_ankle_torque(
    tor_d_p: np.ndarray,
    effort_limit_4: np.ndarray,
) -> Tuple[np.ndarray, bool]:
    """Direction-preserving torque bound for the 4 parallel ankle motors `[L1, L2, R1, R2]`.

    Scales each ankle's `(m1, m2)` motor pair proportionally when either actuator
    exceeds `effort_limit_4`, preserving the serial `(pitch, roll)` wrench ratio.
    """
    out = np.asarray(tor_d_p, dtype=np.float64).copy()
    lim = np.asarray(effort_limit_4, dtype=np.float64)
    if out.shape != (4,) or lim.shape != (4,) or not np.isfinite(out).all() or np.any(lim <= 0.0):
        raise ValueError("Invalid parallel ankle torque vector or effort limit")

    clipped = False
    for pair in (slice(0, 2), slice(2, 4)):
        ratios = np.abs(out[pair]) / lim[pair]
        peak = float(np.max(ratios))
        if peak > 1.0:
            out[pair] *= (1.0 - 1e-6) / peak
            clipped = True
    return out, clipped


def enforce_wire_float32_torque_limit(
    q_d_motor: np.ndarray,
    q_dot_d_motor: np.ndarray,
    tau_d_motor: np.ndarray,
    q_a_p: np.ndarray,
    q_dot_a_p: np.ndarray,
    kp_p: np.ndarray,
    kd_p: np.ndarray,
    zero_offset: np.ndarray,
    zero_cnt: np.ndarray,
    motor_dir: np.ndarray,
    zero_pos: np.ndarray,
    effort_limit: np.ndarray,
) -> None:
    """In-place guard ensuring IEEE-754 `float32` `MotorCtrl` commands respect `effort_limit`."""
    pos_a_motor = ((q_a_p - zero_offset - 2.0 * np.pi * zero_cnt) * motor_dir + zero_pos).astype(np.float32)
    spd_a_motor = (q_dot_a_p * motor_dir).astype(np.float32)

    pos_d_f32 = q_d_motor.astype(np.float32)
    spd_d_f32 = q_dot_d_motor.astype(np.float32)
    tor_d_f32 = tau_d_motor.astype(np.float32)
    kp_f32 = kp_p.astype(np.float32)
    kd_f32 = kd_p.astype(np.float32)
    lim_f64 = np.asarray(effort_limit, dtype=np.float64)

    tau_wire = (
        kp_f32.astype(np.float64) * (pos_d_f32.astype(np.float64) - pos_a_motor.astype(np.float64))
        + kd_f32.astype(np.float64) * (spd_d_f32.astype(np.float64) - spd_a_motor.astype(np.float64))
        + tor_d_f32.astype(np.float64)
    )
    over = np.flatnonzero(np.abs(tau_wire) > lim_f64)
    for idx in over:
        sign = 1.0 if tau_wire[idx] > 0.0 else -1.0
        target_tau = sign * lim_f64[idx] * (1.0 - 1e-6)
        damp = float(kd_f32[idx]) * (float(spd_d_f32[idx]) - float(spd_a_motor[idx]))
        if kp_f32[idx] > 1e-8:
            p_new = np.float32(float(pos_a_motor[idx]) + (target_tau - damp - float(tor_d_f32[idx])) / float(kp_f32[idx]))
            # Step 1 ULP toward pos_a_motor if float32 rounding still slightly exceeds lim
            for _ in range(4):
                t_chk = float(kp_f32[idx]) * (float(p_new) - float(pos_a_motor[idx])) + damp + float(tor_d_f32[idx])
                if abs(t_chk) <= lim_f64[idx]:
                    break
                p_new = np.nextafter(p_new, pos_a_motor[idx])
            q_d_motor[idx] = float(p_new)
        else:
            t_new = np.float32(target_tau - damp)
            for _ in range(4):
                if abs(damp + float(t_new)) <= lim_f64[idx]:
                    break
                t_new = np.nextafter(t_new, np.float32(0.0))
            tau_d_motor[idx] = float(t_new)


def estimate_total_electrical_power_w(
    tau: np.ndarray,
    q_dot_a: np.ndarray,
    ct_scale: np.ndarray | None = None,
    winding_resistance_ohm: np.ndarray | None = None,
    efficiency: float = 0.85,
    idle_power_w: float = 168.0,
) -> tuple[float, float, float]:
    """Estimate instantaneous total DC bus power `(P_total, a_copper, b_mech)` in watts.

    Model:
        P_total(tau) = idle_power_w + b_mech + a_copper
        b_mech       = sum(max(0, tau_i * q_dot_i)) / efficiency
        a_copper     = sum((tau_i / ct_scale_i)^2 * R_i)    [optional, 0 if R_i omitted]
    """
    tau_arr = np.asarray(tau, dtype=np.float64)
    dq_arr = np.asarray(q_dot_a, dtype=np.float64)
    b_mech = float(np.sum(np.maximum(0.0, tau_arr * dq_arr))) / float(efficiency)
    if winding_resistance_ohm is not None and ct_scale is not None:
        r_arr = np.asarray(winding_resistance_ohm, dtype=np.float64)
        ct_arr = np.asarray(ct_scale, dtype=np.float64)
        currents = tau_arr / ct_arr
        a_copper = float(np.sum((currents * currents) * r_arr))
    else:
        a_copper = 0.0
    return float(idle_power_w) + a_copper + b_mech, a_copper, b_mech


DEFAULT_BRANCH_GROUPS_29DOF: dict[str, tuple[int, ...]] = {
    "left_leg": (0, 1, 2, 3, 4, 5),
    "right_leg": (6, 7, 8, 9, 10, 11),
    "waist": (12, 13, 14),
    "left_arm": (15, 16, 17, 18, 19, 20, 21),
    "right_arm": (22, 23, 24, 25, 26, 27, 28),
}


def clamp_pd_target_by_total_power(
    q_d: np.ndarray,
    q_a: np.ndarray,
    q_dot_a: np.ndarray,
    kp: np.ndarray,
    kd: np.ndarray,
    peak_power_w: float = 2700.0,
    idle_power_w: float = 168.0,
    efficiency: float = 0.85,
    ct_scale: np.ndarray | None = None,
    winding_resistance_ohm: np.ndarray | None = None,
    q_dot_d: np.ndarray | None = None,
    tau_d: np.ndarray | None = None,
    branch_current_limits_a: dict[str, float] | None = None,
    bus_voltage_v: float = 48.0,
) -> Tuple[np.ndarray, np.ndarray, float, float, float, bool]:
    """Per-branch-first + whole-body electrical power cap (opt-in, 1:1 aligned with MLAB4_Fast v11).

    1. When `branch_current_limits_a` is provided (e.g. `{'left_leg': 40.0, 'right_leg': 40.0, ...}`
       at nominal `bus_voltage_v=48.0 V`), scales each overflowing power-board branch independently
       first so an arm/waist transient never cuts leg support torques.
    2. Then checks whole-body DC bus power and scales all joints uniformly by one shared scalar
       `alpha_tot in (0, 1]` whenever total power exceeds `peak_power_w`.
    When within all budgets, `q_d` and `tau_d` are returned unchanged.

    Returns:
        `(q_d_safe, tau_d_safe, alpha, p_before_w, p_after_w, clipped)`
    """
    q_d_arr = np.asarray(q_d, dtype=np.float64)
    q_a_arr = np.asarray(q_a, dtype=np.float64)
    dq_a_arr = np.asarray(q_dot_a, dtype=np.float64)
    kp_arr = np.asarray(kp, dtype=np.float64)
    kd_arr = np.asarray(kd, dtype=np.float64)
    dq_d_arr = np.zeros_like(q_d_arr) if q_dot_d is None else np.asarray(q_dot_d, dtype=np.float64)
    tau_d_arr = np.zeros_like(q_d_arr) if tau_d is None else np.asarray(tau_d, dtype=np.float64)

    peak_w = float(peak_power_w)
    idle_w = float(idle_power_w)
    eff = float(efficiency)
    budget_w = peak_w - idle_w
    if not (np.isfinite(peak_w) and np.isfinite(idle_w) and np.isfinite(eff) and eff > 0.0 and eff <= 1.0 and budget_w > 0.0):
        raise ValueError(f"Invalid total power limit params: peak={peak_w}, idle={idle_w}, eff={eff}")

    damping_term = kd_arr * (dq_d_arr - dq_a_arr)
    tau_raw = kp_arr * (q_d_arr - q_a_arr) + damping_term + tau_d_arr
    p_before, a_cu_init, b_mech_init = estimate_total_electrical_power_w(
        tau_raw, dq_a_arr, ct_scale=ct_scale,
        winding_resistance_ohm=winding_resistance_ohm,
        efficiency=eff, idle_power_w=idle_w,
    )

    # Stage A (optional): isolate per-branch DC bus overcurrent before whole-body projection.
    br_clipped = False
    br_alpha_min = 1.0
    tau_br = tau_raw.copy()
    if branch_current_limits_a:
        v_bus = float(bus_voltage_v)
        if not (np.isfinite(v_bus) and v_bus > 0.0):
            raise ValueError(f"Invalid bus_voltage_v={bus_voltage_v!r}")
        r_arr = np.asarray(winding_resistance_ohm, dtype=np.float64) if winding_resistance_ohm is not None else None
        ct_arr = np.asarray(ct_scale, dtype=np.float64) if ct_scale is not None else None
        for bname, lim_a in branch_current_limits_a.items():
            idxs = DEFAULT_BRANCH_GROUPS_29DOF.get(str(bname))
            if idxs is None:
                raise ValueError(f"Unknown power branch {bname!r}; expected one of {sorted(DEFAULT_BRANCH_GROUPS_29DOF)}")
            lim_f = float(lim_a)
            if not (np.isfinite(lim_f) and lim_f > 0.0):
                raise ValueError(f"Invalid branch_current_limits_a[{bname!r}]={lim_a!r}")
            idx_arr = np.asarray(idxs, dtype=np.int64)
            br_cap_w = lim_f * v_bus
            b_m = float(np.sum(np.maximum(0.0, tau_raw[idx_arr] * dq_a_arr[idx_arr]))) / eff
            if r_arr is not None and ct_arr is not None:
                c_b = tau_raw[idx_arr] / ct_arr[idx_arr]
                a_b = float(np.sum((c_b * c_b) * r_arr[idx_arr]))
            else:
                a_b = 0.0
            if a_b + b_m > br_cap_w:
                if a_b > 1e-12:
                    disc_b = max(0.0, b_m * b_m + 4.0 * a_b * br_cap_w)
                    alpha_b = (2.0 * br_cap_w) / (b_m + float(np.sqrt(disc_b)))
                elif b_m > 1e-12:
                    alpha_b = br_cap_w / b_m
                else:
                    alpha_b = 1.0
                alpha_b = float(np.clip(alpha_b * (1.0 - 1e-6), 0.0, 1.0))
                tau_br[idx_arr] *= alpha_b
                br_clipped = True
                br_alpha_min = min(br_alpha_min, alpha_b)

    if br_clipped:
        p_mid, a_cu, b_mech = estimate_total_electrical_power_w(
            tau_br, dq_a_arr, ct_scale=ct_scale,
            winding_resistance_ohm=winding_resistance_ohm,
            efficiency=eff, idle_power_w=idle_w,
        )
    else:
        p_mid, a_cu, b_mech = p_before, a_cu_init, b_mech_init

    # Stage B: uniform whole-body BMS projection if total power still exceeds peak_power_w.
    if p_mid <= peak_w and not br_clipped:
        return q_d_arr.copy(), tau_d_arr.copy(), 1.0, p_before, p_before, False

    if p_mid > peak_w:
        if a_cu > 1e-12:
            disc = max(0.0, b_mech * b_mech + 4.0 * a_cu * budget_w)
            alpha_tot = (2.0 * budget_w) / (b_mech + float(np.sqrt(disc)))
        elif b_mech > 1e-12:
            alpha_tot = budget_w / b_mech
        else:
            alpha_tot = 1.0
        alpha_tot = float(np.clip(alpha_tot * (1.0 - 1e-6), 0.0, 1.0))
    else:
        alpha_tot = 1.0

    tau_safe = alpha_tot * tau_br
    q_d_safe = q_d_arr.copy()
    tau_d_safe = tau_d_arr.copy()
    pos_ctrl = kp_arr > 1e-8
    if np.any(pos_ctrl):
        q_d_safe[pos_ctrl] = (
            q_a_arr[pos_ctrl]
            + (tau_safe[pos_ctrl] - damping_term[pos_ctrl] - tau_d_arr[pos_ctrl]) / kp_arr[pos_ctrl]
        )
    tor_ctrl = ~pos_ctrl
    if np.any(tor_ctrl):
        tau_d_safe[tor_ctrl] = tau_safe[tor_ctrl] - damping_term[tor_ctrl]

    p_after, _, _ = estimate_total_electrical_power_w(
        tau_safe, dq_a_arr, ct_scale=ct_scale,
        winding_resistance_ohm=winding_resistance_ohm,
        efficiency=eff, idle_power_w=idle_w,
    )
    return q_d_safe, tau_d_safe, float(alpha_tot * br_alpha_min), p_before, p_after, True


_POWER_LIMIT_OFF_TOKENS = frozenset({"0", "off", "false", "no", "none", "disable", "disabled"})


def parse_power_limit_config(
    cfg: Dict[str, Any] | None,
    *,
    expected_dof: int = 29,
    default_states: Tuple[str, ...] = ("SDK_A", "FIX", "ZERO", "WALKAMP", "MULTIAMP", "DEXAMP", "SCALEBFM"),
) -> Dict[str, Any]:
    """Unified YAML + env-var parser for whole-body & per-branch power limiting.

    Shared by `RobotInterfaceImpl` and `FSMStateSDKA` so YAML keys, `XMIGCS_POWER_LIMIT` /
    `XMIGCS_POWER_LIMIT_W` overrides, and fail-fast validation (`peak_power_w > idle_power_w`)
    can never diverge across layers.
    """
    cfg_dict = dict(cfg or {})
    iface_cfg = dict(cfg_dict.get("robot_interface") or {})
    pl_cfg = dict(iface_cfg.get("power_limit") or cfg_dict.get("power_limit") or {})

    enabled = bool(pl_cfg.get("enabled", False))
    peak_w = float(pl_cfg.get("peak_power_w", 2700.0))
    idle_w = float(pl_cfg.get("idle_power_w", 168.0))
    eff = float(pl_cfg.get("efficiency", 0.85))

    r_raw = pl_cfg.get("winding_resistance_ohm")
    if r_raw is not None:
        if np.isscalar(r_raw):
            r_val = float(r_raw)
            if not math.isfinite(r_val) or r_val < 0.0:
                raise ValueError("power_limit.winding_resistance_ohm scalar must be finite and >= 0")
            winding_r = np.full(expected_dof, r_val, dtype=np.float64)
        else:
            r_arr = np.asarray(r_raw, dtype=np.float64)
            if r_arr.shape != (expected_dof,) or not np.isfinite(r_arr).all() or np.any(r_arr < 0.0):
                raise ValueError(
                    f"power_limit.winding_resistance_ohm must be a scalar or {expected_dof} non-negative finite floats"
                )
            winding_r = r_arr
    else:
        winding_r = None

    pct_raw = pl_cfg.get("power_ct_scale")
    if pct_raw is not None:
        pct_arr = np.asarray(pct_raw, dtype=np.float64)
        if pct_arr.shape != (expected_dof,) or not np.isfinite(pct_arr).all() or np.any(pct_arr <= 0.0):
            raise ValueError(f"power_limit.power_ct_scale must be {expected_dof} positive finite floats")
        power_ct_scale = pct_arr
    else:
        power_ct_scale = None

    br_raw = pl_cfg.get("branch_current_limits_a")
    if br_raw is not None:
        if not isinstance(br_raw, dict) or len(br_raw) == 0:
            raise ValueError("power_limit.branch_current_limits_a must be a non-empty mapping")
        branch_limits_a: Dict[str, float] | None = {}
        for k, v in br_raw.items():
            vf = float(v)
            if not math.isfinite(vf) or vf <= 0.0:
                raise ValueError(f"power_limit.branch_current_limits_a[{k!r}] must be finite > 0, got {v!r}")
            branch_limits_a[str(k)] = vf
    else:
        branch_limits_a = None

    bus_volt_v = float(pl_cfg.get("bus_voltage_v", 48.0))
    if not math.isfinite(bus_volt_v) or bus_volt_v <= 0.0:
        raise ValueError(f"power_limit.bus_voltage_v must be finite > 0, got {bus_volt_v!r}")

    raw_states = pl_cfg.get("states")
    if raw_states is None:
        state_names = [str(s).strip().upper() for s in default_states]
    else:
        state_names = [str(s).strip().upper() for s in raw_states]

    env_name = "XMIGCS_POWER_LIMIT"
    pl_env = os.environ.get("XMIGCS_POWER_LIMIT")
    if pl_env is None or pl_env.strip() == "":
        pl_env = os.environ.get("XMIGCS_POWER_LIMIT_W")
        env_name = "XMIGCS_POWER_LIMIT_W"
    if pl_env is not None and pl_env.strip() != "":
        pl_text = pl_env.strip().lower()
        if pl_text in _POWER_LIMIT_OFF_TOKENS:
            enabled = False
            source = "cli"
        else:
            pl_env_w = float(pl_text)
            if not math.isfinite(pl_env_w) or pl_env_w <= 0.0:
                raise ValueError(f"{env_name} must be finite > 0 or 'off', got {pl_env!r}")
            enabled = True
            peak_w = pl_env_w
            source = "cli"
    else:
        source = "yaml"

    if enabled:
        if not (math.isfinite(peak_w) and math.isfinite(idle_w) and math.isfinite(eff) and 0.0 < eff <= 1.0):
            raise ValueError(f"Invalid power_limit params: peak={peak_w}, idle={idle_w}, eff={eff}")
        if peak_w <= idle_w:
            raise ValueError(
                f"power_limit.peak_power_w ({peak_w}) must exceed idle_power_w ({idle_w})"
            )

    return {
        "enabled": enabled,
        "peak_power_w": peak_w,
        "idle_power_w": idle_w,
        "efficiency": eff,
        "winding_resistance_ohm": winding_r,
        "power_ct_scale": power_ct_scale,
        "branch_current_limits_a": branch_limits_a,
        "bus_voltage_v": bus_volt_v,
        "state_names": state_names,
        "source": source,
    }
