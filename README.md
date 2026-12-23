<div align="center">

# Xrobot3 (`Xmimic SDK3`)

**Production-Grade Humanoid Control, Sim-to-Real Validation, Native Thor Acceleration & Research Telemetry Runtime for Tiangong 3**

[![Platform](https://img.shields.io/badge/Platform-Tiangong%203%20(29%2F31--DoF)-141413?style=flat-square)](#architecture)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy-1b5cd6?style=flat-square)](#quick-start)
[![Arch](https://img.shields.io/badge/Arch-x86__64%20%7C%20Jetson%20Thor%20aarch64-128258?style=flat-square)](#parallel-ankle-solver-x86_64--jetson-agx-thor-aarch64)
[![Sim](https://img.shields.io/badge/Sim-MuJoCo%204.0%20%7C%20RaiSim-e5481f?style=flat-square)](#quick-start)

[English](README.md) · [简体中文](README_zh.md)

[Quick Start](#quick-start) · [Telemetry & Visualizers](#research-telemetry--visualizers) · [Parallel Ankle (Thor)](#parallel-ankle-solver-x86_64--jetson-agx-thor-aarch64) · [ScaleBFM & Auto-HIL](#scalebfm-teleop--auto-hil-simulation) · [CLI Reference](#cli--terminal-reference) · [Verification](#verification--hardware-safety)

</div>

---

**Xrobot3 (`Xmimic SDK3`)** unifies **1 kHz physics simulation** (MuJoCo 4.0 default / optional RaiSim), **hardware-in-the-loop (HIL) validation**, **multi-platform onboard deployment** (`x86_64` & NVIDIA Jetson AGX Thor `aarch64`), and a **data-first 50 Hz research telemetry blackbox** into one safety-enforced codebase for the Tiangong 3 humanoid robot.

<table>
  <tr>
    <td width="52%" align="center">
      <img src="docs/assets/web_cockpit_swiss.png" alt="Swiss High-Design Web Cockpit" />
      <br /><sub><b>Swiss High-Design Web Cockpit</b> — 14-hub 31-DoF capsule CAD twin, Braun horizon dial &amp; 8-trace X-timestamp/Y-value plots</sub>
    </td>
    <td width="48%" align="center">
      <img src="docs/assets/terminal_tui_claude.png" alt="Claude-Code Dark Terminal TUI" />
      <br /><sub><b>Claude-Code Dark Terminal TUI</b> — 14-node connected skeleton &amp; 2×4 Braille multi-trace oscilloscope over SSH / Wi-Fi</sub>
    </td>
  </tr>
</table>

---

## Core Capabilities

| Subsystem | Highlights | Key Entry / Module |
| :--- | :--- | :--- |
| **Unified 6-State Control FSM** | `STOP` / `ZERO` / `PASSIVE` (2-stage cosine stow+fade) / `FIX` (`2.5 s` cosine neutral stand) / `SDK-A` (`v3 54k`, `7,074` frames) / `WALK` (`MULTIAMP` `v17_40700`, split `0.30 s / 0.80 s` cosine handoff) at `50 Hz` policy + `1 kHz` PD, with `--torque-limit-scale` & calibrated `--power-limit` | `sdk/FSM/`, `sdk/common/torque_limiter.py` |
| **Native Parallel Ankle Solver** | Cross-arch C++17 closed-loop parallel ankle FK/IK (`5.30 µs` on Jetson AGX Thor `aarch64`, `29.6×` faster than NumPy) with `±50 Nm` pair clamp & automatic NumPy fallback | `sdk/common/parallel_ankle.py`, `sdk/common/sptlib_cpp/` |
| **Data-First Research Telemetry** | Every run auto-records 50 Hz monotonic-clock-synced `.npz` + `.csv` + `meta.json` by default; zero-dep Python loader (`load_telemetry_run`) + decoupled Web & Terminal viewers | `sdk/common/telemetry_recorder.py`, `telemetry_dataset.py` |
| **Parallel ScaleBFM & Auto-HIL** | Zero-impact parallel module (`--profile scalebfm`), XRoboToolkit PICO + dual-ankle teleop, L1/L2/L3 safety, TensorRT FP16 (`1.003 ms` / `941 Hz` on Thor), wired/Wi-Fi read-only HIL | `sdk/policy/scalebfm/`, `scripts/scalebfm_hil_sim.py` |
| **Pluggable 1 kHz Simulators** | Default **MuJoCo 4.0** (`.venv-mj4`, fallback `3.3.7`) + optional decoupled **RaiSim + Rayrai**, virtual elastic torso suspension, and fatal resonance HUD alerts | `xmujoco/`, `sdk/policy/sdk_a_to/raisim_*` |
| **Fleet Ops & Dual ROS 2** | One-command `deploy`, `upload`, `body`, `sync`, `check`, `diagnose`; auto-detects ROS 2 **Humble** (22.04) and **Jazzy** (24.04) | `cli.py`, `install.sh`, `env.sh` |

---

## Architecture

```text
  Terminal CLI / WebSocket Console (:12888)        Swiss Web Cockpit (:8766) · Claude-Code TUI
                     │                                           ▲  (Strictly Read-Only GET / Delta SSE)
                     ▼                                           │
   ┌──────────────────────────────────────────┐     ┌────────────┴─────────────────────────────┐
   │  50 Hz SDK Controller & Safety FSM       │────▶│  Default 50 Hz Research Telemetry Logger │
   │  • SDK-A / DEXAMP / ScaleBFM (parallel)  │     │  • synced_telemetry.npz / hil_*.npz      │
   │  • PD Torque Limiter & JitterMonitor v3  │     │  • synced_summary.csv + meta.json        │
   │  • Native C++17 Parallel Ankle FK/IK     │     │  • Post-processing: telemetry_dataset.py │
   └────────────────────┬─────────────────────┘     └──────────────────────────────────────────┘
                        │  ROS 2 / FastRTPS DDS (29-DoF CmdMotorCtrl & MotorStatusMsg)
          ┌─────────────┴──────────────┐
          ▼                            ▼
  1 kHz Local / HIL Sim         Real Tiangong 3 Hardware
  • MuJoCo 4.0 / 3.3.7          • Onboard x86_64 or Jetson AGX Thor (aarch64)
  • Optional RaiSim + Rayrai    • Wired Offboard or Wi-Fi Read-Only HIL Bridge
```

---

## Quick Start

### 1. Install (`x86_64` or Jetson `aarch64`, Ubuntu 22.04 Humble / 24.04 Jazzy)

```bash
git clone https://github.com/BenHuHuan/Xmimic_sdk3.git Xrobot3
cd Xrobot3
bash install.sh                      # Installs ROS 2 deps + native arch sptlib_python wheel
bash scripts/setup_mujoco4_dev.sh    # Optional: builds default MuJoCo 4.0 (.venv-mj4)
./xrobot3 check                      # Verify 29-DoF ONNX, deploy.json, torque limiter & URDF contracts
./xrobot3 diagnose                   # Inspect ROS 2, GPU power, DDS NICs, MuJoCo & optional RaiSim
```

### 2. Launch Local / Real-Telemetry HIL Simulation (`--interface lo`)

By default, `./xrobot3 run --interface lo` verifies live read-only `body_control` telemetry (`:8766`, `/leg/status` & `/imu/status` fresh `< 2 s`), seeds MuJoCo 4.0 directly from the real robot's pose, and runs the **real `FuncSPTrans` parallel-ankle solver** end-to-end on localhost DDS (`ROS_LOCALHOST_ONLY=1`, zero commands sent to hardware):

```bash
./xrobot3 run --interface lo --power-limit 3000 --torque-limit-scale 0.95  # Live body_control seed + real parallel-ankle MuJoCo 4.0 (default)
./xrobot3 run --interface lo --hil off                                     # Pure offline MuJoCo 4.0 simulation (no robot connected)
./xrobot3 run --interface lo --hil off --headless --seconds 5              # Fast 5s offline headless smoke test
./xrobot3 run --interface lo --mujoco-version 3.3.7                        # Fallback without .venv-mj4
```

### 3. Real Robot Deployment & Control

```bash
./xrobot3 interfaces                         # List IPv4 NICs for DDS
./xrobot3 run --interface <NIC>              # Option A: wired offboard control (DDS domain 0)

./xrobot3 deploy --host USER@ROBOT           # Option B: rsync + install.sh on robot
./xrobot3 body --host USER@ROBOT             # Start onboard body_control (1 kHz PD driver)
./xrobot3 remote --host USER@ROBOT --power-limit 3000 --torque-limit-scale 0.95  # Onboard SDK with 3 kW cap & 0.95x torque
./xrobot3 body --host USER@ROBOT --stop      # Stop body_control cleanly when done
```

> **Network Defaults**: Local simulation uses DDS domain `174` (`lo`); real robot uses domain `0` (default peer `192.168.41.1`, override with `--robot-ip` / `--domain`). Add `--dry-run` to preview any command before running.

---

## Parallel Ankle Solver (`x86_64` & Jetson AGX Thor `aarch64`)

Tiangong 3's left and right ankles are **closed-chain 2-DoF parallel mechanisms** (motor pairs `#55/#56` and `#65/#66`). Xmimic SDK3 provides a unified cross-architecture wrapper (`sdk/common/parallel_ankle.py`) that seamlessly resolves the fastest backend without modifying downstream control code:

1. **Native C++17 `sptlib_python`** (`x86_64` vendor wheel on Ubuntu 22.04/24.04, or our open-source **native `aarch64` C++17 wheel** `sdk/lib/24/sptlib_python-0.1.0-cp312-cp312-linux_aarch64.whl` on Jetson AGX Thor / Orin).
2. **Pure NumPy Fallback** (`sdk/common/func_sp_trans_evt_opt.py`) — guaranteed portability on any platform.

### Measured Performance & Numerical Parity (1,000 Random Poses + 5,000 Cycles)

| Backend / Target | Mean Latency | P99 Latency | Speedup vs NumPy | Max `|Δq_S|` vs x86 Vendor |
| :--- | :---: | :---: | :---: | :---: |
| **Jetson AGX Thor (`aarch64` C++17 `sptlib_python`)** | **`5.30 µs`** | **`5.29 µs`** | **`29.6×`** | **`8.89e-07 rad`** |
| x86_64 Vendor `sptlib_python` | `22.85 µs` | `25.10 µs` | `6.9×` | baseline (`0.0`) |
| Pure Python / NumPy Fallback | `156.76 µs` | `172.40 µs` | `1.0×` | `1.55e-15 rad` (vs C++17) |

- **Hardware-Aligned Safety**: Enforces non-finite / out-of-workspace rejection and `±50 Nm` parallel motor pair clamping (`clamp_parallel_ankle_torque` in `sdk/common/torque_limiter.py`).
- **Rebuild from source on any `aarch64` board** (Jetson Thor / Orin, Python 3.10–3.12):
  ```bash
  bash scripts/build_sptlib_aarch64.sh
  ```

---

## Research Telemetry & Visualizers

Xmimic SDK3 follows a **Data-First Architecture**: every run of `rl_control_node.py` (hardware/sim), `scripts/robot_telemetry_probe.py`, and `scripts/scalebfm_hil_sim.py` **automatically saves 50 Hz monotonic-clock-synchronized numerical logs to `output/<run>/` by default** — independent of whether any UI is open.

### 1. Default Saved Datasets (Ready for Papers & Secondary Analysis)

| Run Type | Default Files Saved (`output/<run>/`) | Key Signals Included |
| :--- | :--- | :--- |
| **Control / Hardware / Probe** | `synced_telemetry.npz`<br>`synced_summary.csv` *(58 cols, `0.2 s` flush)*<br>`meta.json` | 31 motors (`pos`, `vel`, `rpm`, `curr`, `temp`, `mos`, `err`), IMU (`quat`, `euler`, `gyro`, `acc`), parallel ankles, SLAM pose, 6-branch power board (`branch_*_a`, `battery_a`), per-tick `top1`/`top2` peak-current motors, power-limiter state (`pl_active`, `pl_clipped`, `pl_alpha`, `pl_p_before_w`, `pl_p_after_w`, `pl_peak_w`), SBUS, per-topic `age_ms` & raw `ros_stamp_ns`, SDK commands (`fsm_state_name`, `cmd_q_d_s`, `cmd_tau_d_p`, `policy_infer_ms`) |
| **ScaleBFM HIL Simulation** | `hil_telemetry.npz`<br>`hil_summary.csv`<br>`hil_summary.json` | `t_s`, `q_obs_29`, `qd_obs_29`, `q_des_29`, `tau_cmd_29`, `ankle_parallel_cmd_4`, `pelvis_quat_wxyz`, `tilt_deg`, `policy_step_ms`, `ankle_us`, `joint_names_29` |

```python
# Secondary research post-processing — zero ROS 2 required
import sys; sys.path.insert(0, "sdk")
from common.telemetry_dataset import load_telemetry_run

run = load_telemetry_run("output/20261211_181100_scalebfm_hil")
print(run.research_metrics())      # effective_hz, dt_jitter_ms, tilt_deg_p95, joint_tracking_rmse_rad, energy_wh, ...
knee = run.motor_series("l_knee")  # synchronized 1D NumPy arrays: t_s, pos_rad, rpm, current_a, mos_temp_c, cmd_q_d_s
```

### 2. Launching the Decoupled Read-Only Visualizers

```bash
# Start read-only onboard telemetry probe + Swiss Web Cockpit (:8766)
python3 scripts/robot_telemetry_probe.py --web --port 8766

# Launch Claude-Code Dark Terminal TUI over Ethernet or Wi-Fi (no ROS 2 needed on laptop)
python3 scripts/telemetry_tui.py --url http://192.168.41.1:8766 --hz 5

# Inspect any saved .npz log offline in TUI or dump JSON research metrics
python3 scripts/telemetry_tui.py --replay output/<run_dir>
python3 scripts/telemetry_tui.py --metrics output/<run_dir>
```

- **Web Cockpit (`sdk/common/telemetry_dashboard.py`)**: Warm Braun/Swiss studio theme (1-click `SWISS / DARK`), sculpted 31-DoF capsule CAD twin mapped to all 14 mechanical joint sockets, Braun watch-dial attitude & ankles, 8-trace X-timestamp/Y-value oscilloscope with hover crosshair, 4-mode multi-channel plot, wireless `.npz/.csv` backhaul, and 5 lossless views (`1-5`).
- **Terminal TUI (`sdk/common/telemetry_tui.py`)**: Claude-Code high-contrast dark theme, clean 14-node connected skeleton (aggregates all 31 motors by worst fault/heat/load), 2×4 Unicode Braille coordinate-axis multi-trace plotter (`[c]` trace presets, `[n]` norm/raw, `[b]` dot fallback, `[j/k]` joint cycle), zero external pip dependencies.

---

## ScaleBFM Teleop & Auto-HIL Simulation

ScaleBFM is integrated as a **fully decoupled parallel profile (`--profile scalebfm`)** — default `SDK-A` / `DEXAMP` runs never import ScaleBFM or teleop packages (`scripts/check_scalebfm_decoupling.py`).

- **Multi-Platform Inference (`sdk/policy/scalebfm/backend.py`)**: Automatic priority `TensorRT .engine` → `ORT TensorRT` → `ORT CUDA` → `ORT CPU` (measured **`1.003 ms` median / `941.1 Hz`** for ScaleBFM `v7_29000` FP16 on Jetson AGX Thor).
- **XRoboToolkit PICO + Dual-Ankle Tracking**: Supports all 8 sparse-to-dense modes (`Pelvis-1` … `WholeBody-14`) with zero-quaternion/disconnected-controller guards and **L1/L2/L3 safety** (L1 ankle drop `7 → 2 → 7` hot-switch, L2 stale target freeze, L3 disconnect → `FIX` / excess tilt → `STOP`).
- **Auto-Detecting Wired/Wi-Fi Read-Only HIL**: Probes `192.168.41.1:8766` → `192.168.41.2:8766` → `172.20.10.14:8766` → `127.0.0.1:8766`, seeds the simulator from live hardware telemetry with real hardware E-STOP interlock, runs unmodified `FSMStateScaleBFM` + 500 Hz motor-firmware PD + real parallel-ankle FK/IK, and **never transmits commands to real hardware**.

```bash
# Auto-detect connected real robot board -> interactive 3D MuJoCo HIL sim
./xrobot3 run --profile scalebfm --hil auto

# Fixed-action HIL verification without PICO VR (using bundled demo motions)
python3 scripts/scalebfm_hil_sim.py --hil auto --teleop file \
  --motion-npz sdk/policy/scalebfm/fixed_kneel_roundtrip.npz \
  --max-run-tilt 85 --viewer

# Build FP16 TensorRT engine on Jetson AGX Thor / desktop GPU
python3 scripts/build_scalebfm_engine.py --onnx sdk/policy/scalebfm/policy.onnx --fp16
```

<div align="center">
  <img src="docs/assets/scalebfm_hil_showcase.png" alt="ScaleBFM v7_29000 Real-Telemetry HIL Showcase" />
  <br /><sub><b>ScaleBFM v7_29000 Real-Hardware-Telemetry HIL</b> — Left: Walk &amp; Arm-Spread (<code>max_tilt=14.6°</code>) · Right: Stand → Double-Knee Kneel → Stand-Up (<code>max_tilt=66.8°</code>, 0 fallbacks)</sub>
</div>

---

## Whole-Body Power Limiter & Hardware Validation

Xmimic SDK3 provides an **opt-in direction-preserving whole-body electrical power limiter** (`sdk/common/torque_limiter.py`, `sdk/common/robot_interface.py`) calibrated on physical Tiangong 3 hardware to prevent BMS overcurrent trips during high-effort ground recovery while leaving policy observations (`ct_scale`) untouched (`power_limit.enabled: false` and `torque_limit_scale: 1.0` by default in YAML).

- **Launch-Time CLI Override**: Pass `--power-limit <watts|off>` and `--torque-limit-scale <0..1.0>` (`--torque-scale`) to `./xrobot3 run` or `./xrobot3 remote` (automatically forwarded over SSH via `XMIGCS_POWER_LIMIT` and `XMIGCS_TORQUE_LIMIT_SCALE`).
- **Decoupled `power_ct_scale` Calibration**: Optional 29-joint `power_limit.power_ct_scale` (`R = 0.12 Ω`, `idle = 168 W`, `eff = 0.85`) is used **only** for copper-loss estimation and never alters observation `ct_scale`.
- **Crash-Resilient 58-Column Blackbox (`0.2 s` Flush)**: `synced_summary.csv` logs `battery_a`, all 6 power-board branch currents, per-tick `top1`/`top2` highest-current motors, and `pl_*` limiter telemetry (`alpha`, `p_before_w`, `p_after_w`, `peak_w`) flushed every `0.2 s`.

### Tiangong 3 Supine Stand-Up Hardware Evidence (`20 Hz` / `50 ms` `power_board` Logs)

| Run | Limiter Model | Software Cap | Measured 50 ms Peak | Peak / Cap | Max L-Leg | Hardware Outcome |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **1** | Uncalibrated (`R=0.04`, YAML `ct_scale`) | `2,000 W` | **`3,209.2 W`** (`-62.29 A @ 51.52 V`) | `1.605×` | `45.15 A` | Whole-battery BMS overcurrent cutout ❌ |
| **2** | Uncalibrated (`R=0.04`, YAML `ct_scale`) | `1,500 W` | **`2,106.9 W`** (`-41.63 A @ 50.61 V`) | `1.405×` | `20.10 A` | No trip; insufficient torque to stand up |
| **3** | **Calibrated** (`R=0.12`, `power_ct_scale`) | `2,700 W` | **`2,344.1 W`** (`-47.25 A @ 49.61 V`) | `0.868×` | `30.15 A` | No trip; conservative (`-356 W`), stopped at `17.1°` tilt |
| **4** | **Calibrated** (`R=0.12`, `power_ct_scale`) | **`3,000 W`** | **`2,583.8 W`** (`-52.86 A @ 48.88 V`) | **`0.861×`** | `42.70 A` | **Full stand-up (`3.17 s`) + `203.5 s` steady standing (`2.72°` tilt, `218 W` mean, `0` clips) ✅** |
| **5 (`v3 54k`)** | **Hardware-Aligned Policy** + **Calibrated** (`0.95× τ`) | **`3,000 W`** | **`P_est = 2,545 W`** (~`2,200 W` bus; BMS `1,020 W`) | **`0.848×` (`0` clips)** | `12.2 A` | **Full stand-up + `92.0 s` steady standing (`238 W` BMS / `206.6 W` est, `0.04°` tilt std, `0/6,470` clips) ✅** |

See [docs/POWER_LIMIT_HARDWARE_VALIDATION.md](docs/POWER_LIMIT_HARDWARE_VALIDATION.md) for the full 29-joint `power_ct_scale` table, power estimator math, and black-box CSV schema.

---

## CLI & Terminal Reference

### Unified CLI (`./xrobot3`)

| Command | Purpose |
| :--- | :--- |
| `./xrobot3 run` | Launch sim (`--interface lo`), ScaleBFM HIL (`--profile scalebfm --hil auto`), wired offboard (`--interface NIC`), or SSH onboard (`--host USER@ROBOT`); supports `--power-limit <W\|off>` |
| `./xrobot3 check` | Verify Python env, ROS 2 msgs, torque limiter, and 29-DoF ONNX / `deploy.json` / URDF contracts |
| `./xrobot3 diagnose` | Inspect ROS 2, GPU power/thermals, DDS NICs, MuJoCo, and optional RaiSim (`--json`, `--strict-raisim`) |
| `./xrobot3 interfaces` | List local IPv4 interfaces for FastRTPS DDS |
| `./xrobot3 sync` | Update SDK from `main` with progress bar (`--reinstall`, `--tarball`, `--dry-run`) |
| `./xrobot3 deploy` / `upload` | Sync workspace to robot via `rsync` (`deploy` also runs `install.sh`) |
| `./xrobot3 body` / `remote` | Start/stop onboard `body_control` (`--stop`) or attach SSH control session (`remote` supports `--power-limit <W\|off>`) |

### Interactive FSM Terminal Commands

| Command | Action |
| :--- | :--- |
| `STOP` / `ZERO` / `PASSIVE` | Hold current posture (`STOP`, startup default), smooth cosine `ZERO`, or 2-stage raised-cosine `PASSIVE` (`2.5 s` neutral stow + `1.2 s` gain fade) |
| `FIX` (`STAND`) | `2.5 s` raised-cosine pose + `kp/kd` ramp to symmetric natural arms-down standing (`±17.2°`, aligned with `PASSIVE` stow) |
| `SDK-A` / `FILTER` / `REF` | Run pure `SDK-A` (`v3 54k`, `7,074` frames; default `STAND` frame `184`, `DANCE` `750..930`, `FULL` `0..7073`); configure EMA smoothing or reference slice |
| `WALK` / `VEL vx vy [wz]` | Run `MULTIAMP` (`composed_mlp_v17_hh_40700.onnx`, `50 Hz`) with split raised-cosine handoff (`0.30 s` legs / `0.80 s` waist & arms) and `sdk_a_only` prone-toggle lock |
| `SCALEBFM` | Enter parallel ScaleBFM teleop state (when launched with `--profile scalebfm`) |
| `HANG ON\|OFF\|UP\|DOWN\|STRONGER\|WEAKER` | *(Sim only)* Virtual elastic torso suspension |

<details>
<summary><b>Simulation Suspension Hotkeys (MuJoCo &amp; Rayrai)</b></summary>

> Click inside the 3D viewer window first so keyboard focus is active.

| Action | 3D Viewer Hotkeys | Notes |
| :--- | :--- | :--- |
| Enable / Release | `F9` / `9` / `Insert` · `F10` / `0` / `Delete` | `H` / `KP0` / `KP5` toggles enabled/released |
| Lift / Lower (`±0.05 m`) | `↑` / `↓` (`PageUp`/`PageDown`, `7`/`8`) | Adjusts target sling height |
| Stiffness (`N/m`) | `.` / `KP+` and `,` / `KP-` | Dropping below `65 N/m` auto-releases |

</details>

<details>
<summary><b>Optional: Installing RaiSim + Rayrai (<code>--physics raisim</code>)</b></summary>

RaiSim is strictly optional; omitting it never affects MuJoCo or real-hardware runs.

```bash
sudo apt-get update && sudo apt-get install -y cmake g++ libeigen3-dev libsdl2-dev python3-venv
git clone https://github.com/BenHuHuan/raisim2Lib.git ../raisim2Lib
cd ../raisim2Lib && python3 -m venv .venv && source .venv/bin/activate && pip install numpy
source ./raisim_env.sh
cmake -S . -B build-py -DCMAKE_BUILD_TYPE=Release -DRAISIM_EXAMPLE=ON -DRAISIM_PY=ON
cmake --build build-py --parallel
```
Save your free Academic/Trial `activation.raisim` key ([request form](https://forms.gle/4bcS2GByKYdeKxmn7)) to `~/.raisim/activation.raisim` (or set `RAISIM_ACTIVATION_KEY`), then run `./xrobot3 run --interface lo --physics raisim`.

</details>

<details>
<summary><b>Repository Structure</b></summary>

```text
Xrobot3/
├── xrobot3 / cli.py / network.py            # Unified CLI wrapper, FastRTPS DDS NIC discovery
├── env.sh / install.sh                      # ROS 2 Humble/Jazzy & x86_64/aarch64 installer
├── scripts/
│   ├── build_sptlib_aarch64.sh              # Native C++17 aarch64 parallel ankle wheel builder
│   ├── build_scalebfm_engine.py             # TensorRT FP16/FP32 engine builder (Thor / Orin / GPU)
│   ├── scalebfm_hil_sim.py                  # Auto-detecting wired/Wi-Fi read-only HIL simulator
│   ├── robot_telemetry_probe.py             # Read-only ROS 2 telemetry blackbox + Web/TUI server
│   ├── telemetry_tui.py                     # Standalone live + offline (--replay / --metrics) TUI
│   ├── setup_mujoco4_dev.sh                 # MuJoCo 4.0 (.venv-mj4) builder
│   └── check_*.py                           # Decoupling, FSM, suspension & RaiSim test suites
├── sdk/
│   ├── rl_control_node*.py                  # 50 Hz SDK control nodes (auto-records 50 Hz telemetry)
│   ├── FSM/                                 # 5-state FSM + parallel ScaleBFM state
│   ├── common/
│   │   ├── parallel_ankle.py                # Cross-arch ankle wrapper (C++17 -> NumPy fallback)
│   │   ├── sptlib_cpp/                      # Open-source C++17 parallel ankle solver source
│   │   ├── torque_limiter.py                # 29-joint + ±50 Nm parallel ankle pair torque limiter
│   │   ├── telemetry_recorder.py            # 50 Hz monotonic-clock research blackbox recorder
│   │   ├── telemetry_dataset.py             # Zero-dep secondary post-processing & replay loader
│   │   ├── telemetry_dashboard.py           # Swiss High-Design Web Cockpit (HTTP + Delta SSE)
│   │   ├── telemetry_tui.py                 # Claude-Code Dark Braille Terminal TUI
│   │   └── hil_telemetry_bridge.py          # Auto-detecting wired/Wi-Fi read-only HIL bridge
│   ├── lib/24/                              # Prebuilt x86_64 & aarch64 wheels (bodyctrl_msgs, sptlib)
│   ├── config/                              # Hardware, sim, Thor onboard/companion & Orin YAMLs
│   ├── teleop/                              # XRoboToolkit PICO + dual-ankle + Direct-SE3 / Mink-IK
│   └── policy/
│       ├── scalebfm/                        # Parallel ScaleBFM FSM, TRT/ORT backend, HIL sim & demo npz
│       ├── sdk_a_to/                        # SDK-A v3 54k ONNX (7,074 frames), deploy.json, JitterMonitor & RaiSim bridge
│       ├── multi_amp/                       # MULTIAMP (v17_40700) default WALK policy with split cosine warm-start
│       ├── passive/                         # 2-stage raised-cosine stow + gain-fade PASSIVE state
│       └── fix/                             # Symmetric neutral arms-down standing PD targets (2.5 s cosine ramp)
├── xmujoco/ & assets/                       # Tiangong 3 MuJoCo viewer, DDS bridge & MJCF/STL assets
└── docs/assets/                             # README visual showcase screenshots
```

</details>

---

## Verification & Hardware Safety

Run the full pre-merge verification suite before deploying changes:

```bash
./xrobot3 check
./xrobot3 diagnose
python3 scripts/check_scalebfm_decoupling.py      # 6/6 decoupling, ankle parity, PICO & FSM L1/L2/L3 tests
source env.sh && python3 scripts/check_onboard_terminal.py
source env.sh && python3 scripts/check_power_limit_cli.py
.venv-mj4/bin/python scripts/check_sim_suspension.py
.venv-mj4/bin/python scripts/check_raisim_backend.py
./xrobot3 run --interface lo --headless --seconds 5
```

> **Safety Notice**: Passing simulation does **not** guarantee physical hardware safety. Before enabling motor torque on Tiangong 3, always verify joint feedback signs/offsets, DDS domain (`0` hardware vs `174` sim), physical/remote E-STOP readiness, battery state, and effort bounds in [deploy.json](sdk/policy/sdk_a_to/deploy.json). Upstream dependencies and pinned commits are documented in [UPSTREAM.json](UPSTREAM.json).
