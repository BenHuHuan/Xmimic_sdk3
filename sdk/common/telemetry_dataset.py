"""Research-Grade Telemetry Dataset Loader & Secondary Post-Processing Utilities (Xmimic_sdk3).

Every run of `rl_control_node.py` (hardware / sim), `robot_telemetry_probe.py`, and
`scalebfm_hil_sim.py` writes raw timestamp-synchronized numerical logs to disk BY DEFAULT
before/independent of visualization:

  1. Onboard / Probe / ROS 2 Control runs (`synced_telemetry.npz` + `synced_summary.csv` + `meta.json`):
       - 50 Hz monotonic-clock aligned 31-motor arrays (pos, vel, rpm, current, temp, mos, error)
       - IMU quat/euler/gyro/acc, parallel-ankle serial FK/IK, SLAM pose, 6-branch power, SBUS
       - Per-channel arrival age & raw hardware ROS timestamps (`ros_stamp_ns`)
       - SDK control targets (`fsm_state_name`, `cmd_q_d_s`, `cmd_q_d_p`, `cmd_tau_d_p`, `policy_infer_ms`)
  2. ScaleBFM HIL Simulation runs (`hil_telemetry.npz` + `hil_summary.csv` + `hil_summary.json`):
       - 50 Hz `t_s`, `q_obs_29`, `qd_obs_29`, `q_des_29`, `tau_cmd_29`, `ankle_parallel_cmd_4`,
         `pelvis_quat_wxyz`, `tilt_deg`, `policy_step_ms`, `ankle_us`.

This zero-dependency NumPy module lets researchers load any recorded run cleanly for
secondary analysis (tracking RMSE, thermal/current curves, energy integration, latency
percentiles, paper figures) or replay it offline in the Terminal TUI (`scripts/telemetry_tui.py --replay`).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np


def _finite_round(val: Any, digits: int = 2) -> Optional[float]:
    if val is None:
        return None
    try:
        fv = float(val)
        return round(fv, digits) if math.isfinite(fv) else None
    except (TypeError, ValueError):
        return None


def _quat_wxyz_to_euler_deg(q: np.ndarray) -> Tuple[Optional[float], Optional[float], Optional[float]]:
    if not np.isfinite(q).all():
        return None, None, None
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    sinr_cosp = 2.0 * (w * x + y * z)
    cosr_cosp = 1.0 - 2.0 * (x * x + y * y)
    roll = math.degrees(math.atan2(sinr_cosp, cosr_cosp))
    sinp = max(-1.0, min(1.0, 2.0 * (w * y - z * x)))
    pitch = math.degrees(math.asin(sinp))
    siny_cosp = 2.0 * (w * z + x * y)
    cosy_cosp = 1.0 - 2.0 * (y * y + z * z)
    yaw = math.degrees(math.atan2(siny_cosp, cosy_cosp))
    return roll, pitch, yaw


class TelemetryRunDataset:
    """Loaded numerical telemetry run for secondary research analysis & offline TUI replay."""

    def __init__(
        self,
        run_dir: Path,
        kind: str,
        arrays: Dict[str, np.ndarray],
        meta: Dict[str, Any],
    ) -> None:
        self.run_dir = Path(run_dir)
        self.kind = kind  # "synced_robot" | "scalebfm_hil"
        self.arrays = arrays
        self.meta = meta

    @property
    def num_frames(self) -> int:
        t = self.time_s
        return int(len(t))

    @property
    def time_s(self) -> np.ndarray:
        if "t_rel_s" in self.arrays:
            return np.asarray(self.arrays["t_rel_s"], dtype=np.float64)
        if "t_s" in self.arrays:
            return np.asarray(self.arrays["t_s"], dtype=np.float64)
        return np.zeros(0, dtype=np.float64)

    @property
    def motor_names(self) -> List[str]:
        if "motor_names" in self.arrays:
            return [str(x) for x in self.arrays["motor_names"].tolist()]
        if "joint_names_29" in self.arrays:
            return [str(x) for x in self.arrays["joint_names_29"].tolist()]
        cat = self.meta.get("motor_catalog") or []
        if cat:
            return [str(m["name"]) for m in cat]
        n = self._motor_dim()
        return [f"joint_{i}" for i in range(n)]

    @property
    def motor_can_ids(self) -> List[int]:
        if "motor_can_ids" in self.arrays:
            return [int(x) for x in self.arrays["motor_can_ids"].tolist()]
        cat = self.meta.get("motor_catalog") or []
        if cat:
            return [int(m["id"]) for m in cat]
        return list(range(self._motor_dim()))

    def _motor_dim(self) -> int:
        for k in ("motor_pos_rad", "q_obs_29"):
            if k in self.arrays and self.arrays[k].ndim == 2:
                return int(self.arrays[k].shape[1])
        return 0

    def resolve_motor_slot(self, key: Union[int, str]) -> int:
        """Resolve a motor by CAN ID, joint name, or 0-based slot index."""
        if isinstance(key, str):
            names = self.motor_names
            if key in names:
                return names.index(key)
            for idx, nm in enumerate(names):
                if key.lower() == nm.lower():
                    return idx
            raise KeyError(f"Unknown motor name: {key!r}")
        ids = self.motor_can_ids
        if key in ids:
            return ids.index(key)
        if 0 <= key < self._motor_dim():
            return int(key)
        raise KeyError(f"Unknown motor CAN ID or slot: {key!r}")

    def motor_series(self, key: Union[int, str]) -> Dict[str, np.ndarray]:
        """Extract all synchronized 1D NumPy series for one motor/joint (ready for plotting/analysis)."""
        slot = self.resolve_motor_slot(key)
        out: Dict[str, np.ndarray] = {"t_s": self.time_s}
        if self.kind == "synced_robot":
            mapping = {
                "pos_rad": "motor_pos_rad",
                "vel_rad_s": "motor_vel_rad_s",
                "rpm": "motor_rpm",
                "current_a": "motor_current_a",
                "temp_c": "motor_temp_c",
                "mos_temp_c": "motor_mos_temp_c",
                "error": "motor_error",
            }
            for dst, src in mapping.items():
                if src in self.arrays and self.arrays[src].ndim == 2 and slot < self.arrays[src].shape[1]:
                    out[dst] = np.asarray(self.arrays[src][:, slot], dtype=np.float64)
            for cmd_k in ("cmd_q_d_s", "cmd_q_d_p", "cmd_tau_d_p"):
                if cmd_k in self.arrays and self.arrays[cmd_k].ndim == 2 and slot < self.arrays[cmd_k].shape[1]:
                    out[cmd_k] = np.asarray(self.arrays[cmd_k][:, slot], dtype=np.float64)
        else:
            for dst, src in (("pos_rad", "q_obs_29"), ("vel_rad_s", "qd_obs_29"), ("cmd_q_d_s", "q_des_29"), ("cmd_tau_d_p", "tau_cmd_29")):
                if src in self.arrays and self.arrays[src].ndim == 2 and slot < self.arrays[src].shape[1]:
                    out[dst] = np.asarray(self.arrays[src][:, slot], dtype=np.float64)
            if "vel_rad_s" in out:
                out["rpm"] = out["vel_rad_s"] * (60.0 / (2.0 * math.pi))
        return out

    def research_metrics(self) -> Dict[str, Any]:
        """Compute solid quantitative research summary metrics from the raw numerical arrays."""
        t = self.time_s
        n = len(t)
        dur = float(t[-1] - t[0]) if n >= 2 else 0.0
        dt = np.diff(t) if n >= 2 else np.zeros(0)
        valid_dt = dt[dt > 1e-6]
        eff_hz = float(1.0 / np.median(valid_dt)) if len(valid_dt) else 0.0
        dt_jitter_ms = float(np.std(valid_dt) * 1000.0) if len(valid_dt) >= 2 else 0.0

        metrics: Dict[str, Any] = {
            "run_dir": str(self.run_dir),
            "kind": self.kind,
            "frames": n,
            "duration_s": round(dur, 3),
            "effective_hz": round(eff_hz, 2),
            "dt_jitter_ms": round(dt_jitter_ms, 3),
        }

        if self.kind == "synced_robot":
            if "imu_quat_wxyz" in self.arrays and len(self.arrays["imu_quat_wxyz"]):
                q = self.arrays["imu_quat_wxyz"]
                gz = np.clip(1.0 - 2.0 * (q[:, 1] ** 2 + q[:, 2] ** 2), -1.0, 1.0)
                tilts = np.degrees(np.arccos(gz))
                finite = tilts[np.isfinite(tilts)]
                if len(finite):
                    metrics["tilt_deg_mean"] = round(float(np.mean(finite)), 3)
                    metrics["tilt_deg_p95"] = round(float(np.percentile(finite, 95)), 3)
                    metrics["tilt_deg_max"] = round(float(np.max(finite)), 3)
            if "motor_current_a" in self.arrays:
                c = np.abs(self.arrays["motor_current_a"])
                if np.isfinite(c).any():
                    metrics["peak_motor_current_a"] = round(float(np.nanmax(c)), 3)
                    metrics["rms_motor_current_a"] = round(float(np.sqrt(np.nanmean(c ** 2))), 3)
            if "motor_rpm" in self.arrays:
                r = np.abs(self.arrays["motor_rpm"])
                if np.isfinite(r).any():
                    metrics["peak_motor_rpm"] = round(float(np.nanmax(r)), 2)
            if "motor_mos_temp_c" in self.arrays:
                mos = self.arrays["motor_mos_temp_c"]
                if np.isfinite(mos).any():
                    metrics["peak_mos_temp_c"] = round(float(np.nanmax(mos)), 2)
            if "battery_master_v" in self.arrays and "battery_master_i" in self.arrays and n >= 2:
                v = self.arrays["battery_master_v"]
                cur = np.abs(self.arrays["battery_master_i"])
                ok = np.isfinite(v) & np.isfinite(cur) & np.isfinite(t)
                if ok.sum() >= 2:
                    p_w = v[ok] * cur[ok]
                    _trapz = getattr(np, "trapezoid", np.trapz)
                    metrics["mean_bus_power_w"] = round(float(np.mean(p_w)), 2)
                    metrics["energy_wh"] = round(float(_trapz(p_w, t[ok]) / 3600.0), 4)
            if "cmd_q_d_s" in self.arrays and "motor_pos_rad" in self.arrays:
                q_des = self.arrays["cmd_q_d_s"]
                q_obs = self.arrays["motor_pos_rad"][:, : q_des.shape[1]]
                err = q_des - q_obs
                finite_err = err[np.isfinite(err)]
                if len(finite_err):
                    metrics["joint_tracking_rmse_rad"] = round(float(np.sqrt(np.mean(finite_err ** 2))), 5)
            if "policy_infer_ms" in self.arrays:
                ms = self.arrays["policy_infer_ms"]
                ms = ms[np.isfinite(ms) & (ms > 0)]
                if len(ms):
                    metrics["policy_infer_ms_p50"] = round(float(np.percentile(ms, 50)), 3)
                    metrics["policy_infer_ms_p99"] = round(float(np.percentile(ms, 99)), 3)
        else:
            if "tilt_deg" in self.arrays and len(self.arrays["tilt_deg"]):
                tilts = np.asarray(self.arrays["tilt_deg"], dtype=np.float64)
                finite = tilts[np.isfinite(tilts)]
                if len(finite):
                    metrics["tilt_deg_mean"] = round(float(np.mean(finite)), 3)
                    metrics["tilt_deg_p95"] = round(float(np.percentile(finite, 95)), 3)
                    metrics["tilt_deg_max"] = round(float(np.max(finite)), 3)
            if "q_obs_29" in self.arrays and "q_des_29" in self.arrays:
                err = np.asarray(self.arrays["q_des_29"], dtype=np.float64) - np.asarray(self.arrays["q_obs_29"], dtype=np.float64)
                finite_err = err[np.isfinite(err)]
                if len(finite_err):
                    metrics["joint_tracking_rmse_rad"] = round(float(np.sqrt(np.mean(finite_err ** 2))), 5)
                    metrics["joint_tracking_max_err_rad"] = round(float(np.max(np.abs(finite_err))), 5)
            if "tau_cmd_29" in self.arrays:
                tau = np.abs(np.asarray(self.arrays["tau_cmd_29"], dtype=np.float64))
                finite_tau = tau[np.isfinite(tau)]
                if len(finite_tau):
                    metrics["peak_torque_nm"] = round(float(np.max(finite_tau)), 2)
                    metrics["rms_torque_nm"] = round(float(np.sqrt(np.mean(finite_tau ** 2))), 2)
            if "policy_step_ms" in self.arrays and len(self.arrays["policy_step_ms"]):
                ms = np.asarray(self.arrays["policy_step_ms"], dtype=np.float64)
                finite_ms = ms[np.isfinite(ms)]
                if len(finite_ms):
                    metrics["policy_step_ms_p50"] = round(float(np.percentile(finite_ms, 50)), 3)
                    metrics["policy_step_ms_p99"] = round(float(np.percentile(finite_ms, 99)), 3)
            if "ankle_us" in self.arrays and len(self.arrays["ankle_us"]):
                us = np.asarray(self.arrays["ankle_us"], dtype=np.float64)
                finite_us = us[np.isfinite(us)]
                if len(finite_us):
                    metrics["ankle_us_p50"] = round(float(np.percentile(finite_us, 50)), 2)
                    metrics["ankle_us_p99"] = round(float(np.percentile(finite_us, 99)), 2)

        return metrics

    def to_tui_state(self, max_points: int = 240) -> Tuple[Dict[str, Any], List[Dict[str, Any]], Dict[str, Any]]:
        """Convert this offline numerical dataset into `(snapshot, history, meta)` for TUI inspection."""
        t = self.time_s
        n = len(t)
        if n == 0:
            raise ValueError(f"Empty telemetry dataset in {self.run_dir}")

        step = max(1, n // max(1, max_points))
        idxs = list(range(0, n, step))
        if idxs[-1] != n - 1:
            idxs.append(n - 1)

        history: List[Dict[str, Any]] = []
        if self.kind == "synced_robot":
            pos_a = self.arrays.get("motor_pos_rad")
            rpm_a = self.arrays.get("motor_rpm")
            cur_a = self.arrays.get("motor_current_a")
            tmp_a = self.arrays.get("motor_temp_c")
            mos_a = self.arrays.get("motor_mos_temp_c")
            err_a = self.arrays.get("motor_error")
            eul_a = self.arrays.get("imu_euler_rad")
            q_a = self.arrays.get("imu_quat_wxyz")
            gyr_a = self.arrays.get("imu_ang_vel_rad_s")
            ank_a = self.arrays.get("parallel_ankle_serial_rad")
            odo_a = self.arrays.get("odom_pos_xyz")
            fsm_a = self.arrays.get("fsm_state_name")

            for seq_i, idx in enumerate(idxs, start=1):
                roll = _finite_round(math.degrees(float(eul_a[idx, 0])), 2) if (eul_a is not None and math.isfinite(float(eul_a[idx, 0]))) else None
                pitch = _finite_round(math.degrees(float(eul_a[idx, 1])), 2) if (eul_a is not None and math.isfinite(float(eul_a[idx, 1]))) else None
                yaw = _finite_round(math.degrees(float(eul_a[idx, 2])), 2) if (eul_a is not None and math.isfinite(float(eul_a[idx, 2]))) else None
                if q_a is not None and np.isfinite(q_a[idx]).all():
                    gz = max(-1.0, min(1.0, float(1.0 - 2.0 * (q_a[idx, 1] ** 2 + q_a[idx, 2] ** 2))))
                    tilt = _finite_round(math.degrees(math.acos(gz)), 2)
                elif roll is not None and pitch is not None:
                    tilt = _finite_round(math.hypot(roll, pitch), 2)
                else:
                    tilt = None
                history.append({
                    "seq": seq_i,
                    "t": _finite_round(t[idx], 3),
                    "fsm": str(fsm_a[idx]) if fsm_a is not None else "LOG",
                    "roll": roll,
                    "pitch": pitch,
                    "yaw": yaw,
                    "tilt": tilt,
                    "wx": _finite_round(gyr_a[idx, 0], 3) if gyr_a is not None else None,
                    "wy": _finite_round(gyr_a[idx, 1], 3) if gyr_a is not None else None,
                    "wz": _finite_round(gyr_a[idx, 2], 3) if gyr_a is not None else None,
                    "l_ap": _finite_round(math.degrees(float(ank_a[idx, 0])), 2) if (ank_a is not None and math.isfinite(float(ank_a[idx, 0]))) else None,
                    "l_ar": _finite_round(math.degrees(float(ank_a[idx, 1])), 2) if (ank_a is not None and math.isfinite(float(ank_a[idx, 1]))) else None,
                    "r_ap": _finite_round(math.degrees(float(ank_a[idx, 2])), 2) if (ank_a is not None and math.isfinite(float(ank_a[idx, 2]))) else None,
                    "r_ar": _finite_round(math.degrees(float(ank_a[idx, 3])), 2) if (ank_a is not None and math.isfinite(float(ank_a[idx, 3]))) else None,
                    "max_rpm": round(float(np.nanmax(np.abs(rpm_a[idx]))), 2) if rpm_a is not None and np.isfinite(rpm_a[idx]).any() else 0.0,
                    "max_curr": round(float(np.nanmax(np.abs(cur_a[idx]))), 2) if cur_a is not None and np.isfinite(cur_a[idx]).any() else 0.0,
                    "max_temp": round(float(np.nanmax(tmp_a[idx])), 1) if tmp_a is not None and np.isfinite(tmp_a[idx]).any() else 0.0,
                    "max_mos": round(float(np.nanmax(mos_a[idx])), 1) if mos_a is not None and np.isfinite(mos_a[idx]).any() else 0.0,
                    "odom": [_finite_round(x, 4) for x in odo_a[idx]] if (odo_a is not None and np.isfinite(odo_a[idx]).all()) else None,
                    "pos": [_finite_round(x, 4) for x in pos_a[idx]] if pos_a is not None else None,
                    "rpm": [_finite_round(x, 2) for x in rpm_a[idx]] if rpm_a is not None else None,
                    "curr": [_finite_round(x, 2) for x in cur_a[idx]] if cur_a is not None else None,
                })
            snap = dict(self.meta) if isinstance(self.meta, dict) else {}
            if not snap.get("motors") and pos_a is not None:
                last_i = idxs[-1]
                cat = self.meta.get("motor_catalog") or []
                motors = []
                for slot in range(pos_a.shape[1]):
                    cid = int(cat[slot]["id"]) if slot < len(cat) else slot
                    nm = str(cat[slot]["name"]) if slot < len(cat) else self.motor_names[slot]
                    grp = str(cat[slot]["group"]) if slot < len(cat) else ""
                    p_r = float(pos_a[last_i, slot])
                    motors.append({
                        "id": cid, "name": nm, "group": grp,
                        "pos_rad": p_r, "pos_deg": math.degrees(p_r) if math.isfinite(p_r) else None,
                        "vel_rad_s": float(self.arrays["motor_vel_rad_s"][last_i, slot]) if "motor_vel_rad_s" in self.arrays else 0.0,
                        "rpm": float(rpm_a[last_i, slot]) if rpm_a is not None else 0.0,
                        "current_a": float(cur_a[last_i, slot]) if cur_a is not None else 0.0,
                        "temp_c": float(tmp_a[last_i, slot]) if tmp_a is not None else 0.0,
                        "mos_temp_c": float(mos_a[last_i, slot]) if mos_a is not None else 0.0,
                        "error": int(err_a[last_i, slot]) if err_a is not None else 0,
                    })
                snap["motors"] = motors
                snap["motor_count"] = len(motors)
            snap.setdefault("mode", "offline_replay")
            snap.setdefault("recorded_ticks", n)
        else:
            q_obs = self.arrays["q_obs_29"]
            qd_obs = self.arrays.get("qd_obs_29")
            tau = self.arrays.get("tau_cmd_29")
            tilts = self.arrays.get("tilt_deg")
            quats = self.arrays.get("pelvis_quat_wxyz")
            for seq_i, idx in enumerate(idxs, start=1):
                roll, pitch, yaw = _quat_wxyz_to_euler_deg(quats[idx]) if quats is not None else (0.0, float(tilts[idx]) if tilts is not None else 0.0, 0.0)
                rpm_vec = [round(float(x * 60.0 / (2.0 * math.pi)), 2) for x in qd_obs[idx]] if qd_obs is not None else [0.0] * q_obs.shape[1]
                tau_vec = [round(float(x), 2) for x in tau[idx]] if tau is not None else [0.0] * q_obs.shape[1]
                history.append({
                    "seq": seq_i,
                    "t": round(float(t[idx]), 3),
                    "fsm": self.meta.get("control_mode", "SCALEBFM"),
                    "roll": round(roll, 2),
                    "pitch": round(pitch, 2),
                    "yaw": round(yaw, 2),
                    "tilt": round(float(tilts[idx]), 2) if tilts is not None else round(math.hypot(roll, pitch), 2),
                    "max_rpm": round(max(abs(x) for x in rpm_vec), 2),
                    "max_curr": round(max(abs(x) for x in tau_vec), 2),
                    "max_temp": 35.0,
                    "max_mos": 38.0,
                    "pos": [round(float(x), 4) for x in q_obs[idx]],
                    "rpm": rpm_vec,
                    "curr": tau_vec,
                })
            last_i = idxs[-1]
            names = self.motor_names
            motors = []
            for slot in range(q_obs.shape[1]):
                p_r = float(q_obs[last_i, slot])
                v_r = float(qd_obs[last_i, slot]) if qd_obs is not None else 0.0
                motors.append({
                    "id": slot + 1, "name": names[slot] if slot < len(names) else f"j{slot}", "group": "leg" if slot < 12 else ("waist" if slot < 15 else "arm"),
                    "pos_rad": p_r, "pos_deg": math.degrees(p_r),
                    "vel_rad_s": v_r, "rpm": v_r * 60.0 / (2.0 * math.pi),
                    "current_a": float(tau[last_i, slot]) if tau is not None else 0.0,
                    "temp_c": 35.0, "mos_temp_c": 38.0, "error": 0,
                })
            last_h = history[-1]
            snap = {
                "mode": f"hil_replay:{self.meta.get('hil_active_mode', 'sim')}",
                "elapsed_s": float(t[-1]),
                "recorded_ticks": n,
                "motor_count": len(motors),
                "motors_with_errors": [],
                "motors": motors,
                "imu_status": {"euler_deg": [last_h["roll"], last_h["pitch"], last_h["yaw"]], "tilt_deg": last_h["tilt"]},
                "power_keys": {"is_power_on": True, "is_estop": bool(self.meta.get("estop_triggered")), "is_remote_estop": False},
                "battery": {"master_power_pct": self.meta.get("hardware_battery_pct")},
                "active_topics": {},
            }

        meta_link = {
            "connected": True,
            "source": f"replay:{self.run_dir.name}",
            "hz": 50.0,
            "kbps": 0.0,
            "err": "",
        }
        return snap, history, meta_link


def load_telemetry_run(path: Union[str, Path]) -> TelemetryRunDataset:
    """Load any recorded Xmimic_sdk3 telemetry run directory or `.npz` file for research analysis."""
    p = Path(path).expanduser().resolve()
    if p.is_file() and p.suffix == ".npz":
        run_dir = p.parent
        npz_path = p
    elif p.is_dir():
        run_dir = p
        if (p / "synced_telemetry.npz").is_file():
            npz_path = p / "synced_telemetry.npz"
        elif (p / "hil_telemetry.npz").is_file():
            npz_path = p / "hil_telemetry.npz"
        else:
            raise FileNotFoundError(f"No synced_telemetry.npz or hil_telemetry.npz found in {p}")
    else:
        raise FileNotFoundError(f"Telemetry run path not found: {p}")

    kind = "synced_robot" if npz_path.name == "synced_telemetry.npz" else "scalebfm_hil"
    with np.load(npz_path, allow_pickle=True) as z:
        arrays = {k: z[k] for k in z.files}

    meta: Dict[str, Any] = {}
    for mf in ("meta.json", "hil_summary.json"):
        mp = run_dir / mf
        if mp.is_file():
            try:
                meta = json.loads(mp.read_text(encoding="utf-8"))
                break
            except Exception:
                pass
    return TelemetryRunDataset(run_dir=run_dir, kind=kind, arrays=arrays, meta=meta)
