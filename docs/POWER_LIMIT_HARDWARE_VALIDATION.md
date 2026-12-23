# Whole-Body Electrical Power Limiter & Black-Box Telemetry — Hardware Calibration & Validation (Tiangong 3)

**Date:** 2026-12-22  
**Platform:** Tiangong 3 (29-DoF controlled, 31-motor telemetry, `body_control` 1 kHz + `rl_control_node` 50 Hz)  
**Test Scenario:** Supine ground-recovery stand-up (`SDK-A` policy, initial torso tilt `92°–99°`) followed by continuous steady standing.

---

## 1. Motivation & Root Cause

During high-effort dynamic recovery from supine poses, unthrottled 50 Hz PD torque commands generate short (`0.2–0.6 s`) DC-bus power spikes exceeding `3 kW`, tripping the main battery BMS discharge overcurrent protection.

Initial testing with the PR #25 baseline preset (`winding_resistance_ohm: 0.04`, reusing legacy observation `ct_scale`, `peak_power_w: 2000 W`) still reached **`3,209.2 W`** (`-62.29 A @ 51.52 V`) on the 20 Hz hardware `power_board` log and triggered a whole-battery BMS cutout (**Run 1**):

1. **Legacy observation `ct_scale` vs. physical motor phase-current scaling:** Several joints in `sdk_a_hardware.yaml` use observation-space `ct_scale` values that differ substantially from physical $\tau / I_{\text{phase}}$ constants. Reusing observation `ct_scale` inside copper-loss estimation underestimated $I^2 R$ loss.
2. **Effective resistance under transient load:** Combining stator winding resistance, MOSFET/driver conduction, and bus/harness losses yields an effective copper-loss coefficient of `R = 0.12 Ω` (for conservative ~13.5% safety headroom) when paired with calibrated per-joint `power_ct_scale`.
3. **Black-box survival across sudden cutouts:** Prior `synced_summary.csv` flushed every `2.0 s` and omitted per-branch currents, battery current, top-current motors, and power-limiter state (`alpha`, `p_before_w`, `p_after_w`), hiding the final ticks before a BMS cutout.

---

## 2. Power Estimator & Decoupled Calibration

In `sdk/common/torque_limiter.py` (`clamp_pd_target_by_total_power`) and `sdk/common/robot_interface.py`:

$$P_{\text{total}}(\tau) = P_{\text{idle}} + \frac{1}{\eta} \sum_{i=1}^{29} \max\!\left(0,\, \tau_i \dot{q}_{a,i}\right) + \sum_{i=1}^{29} \left(\frac{\tau_i}{c_{t,\text{pow},i}}\right)^2 R_i$$

When $P_{\text{total}}(\tau) > P_{\text{peak}}$, all 29 joint torques are scaled by one shared scalar $\alpha \in (0, 1]$ solved analytically from the positive quadratic root $a_{\text{cu}}\alpha^2 + b_{\text{mech}}\alpha = P_{\text{peak}} - P_{\text{idle}}$, preserving inter-joint torque direction and ratios while mapping back to motor PD targets `(q_d, tau_d)`.

### Strictly Decoupled `power_ct_scale`

- `robot_interface.power_limit.power_ct_scale` (optional 29-float list) is used **exclusively** for copper-loss estimation inside `clamp_pd_target_by_total_power`.
- Policy observation `robot_interface.ct_scale` is **never modified**, guaranteeing zero impact on trained policy observations or closed-loop behavior when `power_limit` is off or unclipped.

| Joint Group | Indices (0-based) | Calibrated `power_ct_scale` (`Nm/A`) |
| :--- | :---: | :--- |
| Left Leg (`hip_p, hip_r, hip_y, knee, ankle_p, ankle_r`) | `0..5` | `2.1, 2.1, 2.2, 3.5, 2.6, 2.6` |
| Right Leg (`hip_p, hip_r, hip_y, knee, ankle_p, ankle_r`) | `6..11` | `2.1, 2.1, 2.2, 3.5, 2.6, 2.6` |
| Waist (`yaw, roll, pitch` = CAN `33, 32, 31`) | `12..14` | `3.207, 2.38, 2.38` |
| Left Arm (`sh_p, sh_r, sh_y, elbow, wr_y, wr_p, wr_r`) | `15..21` | `3.207, 2.28, 2.4, 2.4, 3.35, 2.3, 2.3` |
| Right Arm (`sh_p, sh_r, sh_y, elbow, wr_y, wr_p, wr_r`) | `22..28` | `3.207, 2.28, 2.4, 2.4, 3.35, 2.3, 2.3` |

> **Hardware verification (`libdevices_manager.so` `MotorParamLimit::GetMotorCur2TorRatio` on Tiangong 3 EVT2, 2026-12-23):**
> On the physical robot (`config_tg3.0_evt2_newgateway.yaml`), `CAN 33` (`waist_yaw`, idx `12`) uses motor type `51` (factory `3.20 Nm/A`), whereas `CAN 32` (`waist_roll`, idx `13`) and `CAN 31` (`waist_pitch`, idx `14`) use motor type `34` (factory `2.44 Nm/A`, same actuator family as `hip_yaw`). Thus `[3.207, 2.38, 2.38]` matches the SDK joint index order `(yaw, roll, pitch)` directly (within `0.2%–2.5%` of factory `cur2tor`).

Additional calibrated scalar parameters (shared across `sdk_a_hardware.yaml`, `sdk_a_sim.yaml`, and all four `scalebfm_*.yaml` configs, with `enabled: false` by default and `SCALEBFM` included in default `power_limit.states`):
- `idle_power_w: 168.0` (measured hardware `STOP` idle: `168.2 W`)
- `efficiency: 0.85`
- `winding_resistance_ohm: 0.12`
- `peak_power_w: 3000.0` (opt-in preset; yields `~2,584 W` actual 50 ms DC-bus peak)

---

## 3. Real-Hardware 4-Run Validation Matrix (2026-12-22)

All 50 ms peak measurements below are parsed directly from the onboard 20 Hz high-frequency `power_board` logs (`I_total = I_l_arm + I_r_arm + I_l_leg + I_r_leg + I_waist`, `P_50ms = |I_total × V_bus|`), cross-checked with `synced_summary.csv`:

| Run | Limiter Config | `torque_limit_scale` | Software Cap | 50 ms `power_board` Peak (`I_tot @ V_bus`) | Peak / Cap Ratio | Max L-Leg Branch | Clipped Ticks (`min α`, `max P_before`) | Hardware Outcome |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **1** | Uncalibrated (`R=0.04`, YAML `ct_scale`) | `1.0` | `2,000 W` | **`3,209.2 W`** (`-62.29 A @ 51.52 V`) | `1.605×` | `45.15 A` | *(39-col legacy CSV)* | **BMS overcurrent cutout ❌** *(left-leg switch stayed ON -> total battery BMS trip)* |
| **2** | Uncalibrated (`R=0.04`, YAML `ct_scale`) | `0.9` | `1,500 W` | **`2,106.9 W`** (`-41.63 A @ 50.61 V`) | `1.405×` | `20.10 A` | `65 / 3,266` (`0.296`, `5,794 W`) | No trip; insufficient torque to complete stand-up (min tilt `17.3°`) |
| **3** | **Calibrated** (`R=0.12`, `power_ct_scale`) | `0.9` | `2,700 W` | **`2,344.1 W`** (`-47.25 A @ 49.61 V`) | **`0.868×`** | `30.15 A` | `254 / 476` (`0.364`, `10,517 W`) | No trip; conservative headroom (`-356 W`), stopped short at min tilt `17.1°` |
| **4** | **Calibrated** (`R=0.12`, `power_ct_scale`) | `0.9` | **`3,000 W`** | **`2,583.8 W`** (`-52.86 A @ 48.88 V`) | **`0.861×`** | `42.70 A` | `58 / 10,118` (`0.570`, `6,962 W`) | **Full ground stand-up in `3.17 s` + `203.5 s` steady standing ✅** |

### Run 4 Steady-Standing Verification (`t >= 20 s`, `9,123` ticks @ 50 Hz)

- **Duration:** `203.50 s` total in `SDK_A` (`10,118` ticks), smooth transition to `PASSIVE` stow afterwards.
- **Attitude stability:** mean torso tilt **`2.72°`** (initial supine tilt `99.1°`, reached `< 10°` in `3.17 s`).
- **Power agreement:** measured battery mean **`218.0 W`** vs. calibrated model estimate **`204.5 W`** (`0` clipped frames during steady standing).
- **Calibration repeatability:** Peak-to-cap ratio remained tightly locked at **`0.868×`** (Run 3, `2,700 W`) and **`0.861×`** (Run 4, `3,000 W`), confirming `R = 0.12 Ω` provides a repeatable ~13.5% safety buffer below the software cap.

---

## 4. Launch-Time CLI Override & Black-Box Telemetry

### CLI Override (`--power-limit`)

Power limiting stays **`enabled: false`** in committed YAML defaults (`sdk_a_hardware.yaml`, `sdk_a_sim.yaml`, and `scalebfm_{thor_onboard,thor_companion,orin,sim}.yaml`) and `torque_limit_scale` stays **`1.0`**. Operators can activate or override the cap per run without editing YAML files:

```bash
# Onboard SSH control with calibrated 3000 W cap
./xrobot3 run --host ubuntu@192.168.41.1 --power-limit 3000
./xrobot3 remote --host ubuntu@192.168.41.1 --power-limit 3000

# Explicitly disable power limiting even if enabled in local YAML
./xrobot3 run --host ubuntu@192.168.41.1 --power-limit off

# Local simulation parity check
./xrobot3 run --interface lo --power-limit 3000
```

At startup, `RobotInterfaceImpl` prints an unambiguous diagnostic line:
```text
[power_limit] ON (peak=3000.0 W, idle=168.0 W, eff=0.85, R=0.12 ohm, ct=custom, source=cli)
```

### Expanded 58-Column `synced_summary.csv` (`0.2 s` Flush)

`sdk/common/telemetry_recorder.py` now records **58 columns** (`+19` black-box columns over the previous 39-column format) and flushes to disk every **`0.2 s`** (previously `2.0 s`) so post-mortem diagnostics survive sudden battery cutouts:

- **Battery & 6-branch currents (7 cols):** `battery_a`, `branch_leg_a_a`, `branch_leg_b_a`, `branch_arm_a_a`, `branch_arm_b_a`, `branch_waist_a`, `branch_head_a`
- **Top-2 peak-current motors per tick (6 cols):** `top1_curr_id`, `top1_curr_a`, `top1_curr_rpm`, `top2_curr_id`, `top2_curr_a`, `top2_curr_rpm`
- **Power-limiter state per tick (6 cols):** `pl_active`, `pl_clipped`, `pl_alpha`, `pl_p_before_w`, `pl_p_after_w`, `pl_peak_w`

> **Sampling-rate note (`synced_summary.csv` vs. 20 Hz `power_board` glog):**
> On Tiangong 3 (`FW 00.25 / HW 10.00`), the ROS 2 topics `/power/board/status` and `/power/battery/status` publish at **`~1 Hz`** (and `leg_a_volt` / `leg_b_volt` report `NaN`), whereas `/home/ubuntu/logs/glogs/power_board/power_board_*.log` logs event-driven branch currents at **`20 Hz` (`50 ms`)**. Consequently, `synced_summary.csv` is accurate for steady-state power, motor-level currents, and 50 Hz `pl_*` diagnostics, but can alias short `< 0.5 s` transient bus spikes (e.g., `1,449 W` CSV vs. `2,344 W` 20 Hz glog in Run 3). Always use the 20 Hz `power_board` glog as ground truth for peak DC-bus current validation.
