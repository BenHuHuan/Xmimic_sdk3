<div align="center">

# Xrobot3 (`Xmimic SDK3`)

**面向天工 3（Tiangong 3）的产品级人形控制、Sim-to-Real 验证、Jetson Thor 原生加速与科研遥测运行时**

[![Platform](https://img.shields.io/badge/Platform-Tiangong%203%20(29%2F31--DoF)-141413?style=flat-square)](#系统架构)
[![ROS 2](https://img.shields.io/badge/ROS%202-Humble%20%7C%20Jazzy-1b5cd6?style=flat-square)](#快速开始)
[![Arch](https://img.shields.io/badge/Arch-x86__64%20%7C%20Jetson%20Thor%20aarch64-128258?style=flat-square)](#并联踝解算器x86_64--jetson-agx-thor-原生-aarch64)
[![Sim](https://img.shields.io/badge/Sim-MuJoCo%204.0%20%7C%20RaiSim-e5481f?style=flat-square)](#快速开始)

[English](README.md) · [简体中文](README_zh.md)

[快速开始](#快速开始) · [科研遥测与可视化](#科研级遥测日志与双端可视化) · [并联踝解算 (Thor)](#并联踝解算器x86_64--jetson-agx-thor-原生-aarch64) · [ScaleBFM 与自动 HIL](#scalebfm-遥操作与自动-hil-仿真) · [CLI 与控制参考](#cli-与交互指令参考) · [验证与安全](#验证与硬件安全清单)

</div>

---

**Xrobot3 (`Xmimic SDK3`)** 将 **1 kHz 物理仿真**（默认 MuJoCo 4.0 / 可选 RaiSim）、**真机底层回传 HIL 仿真**、**跨架构机载部署**（`x86_64` 与 NVIDIA Jetson AGX Thor `aarch64`）以及 **数据优先的 50 Hz 科研遥测黑匣子** 统一到同一套安全受控的代码库中，面向天工 3 人形机器人长期维护演进。

<table>
  <tr>
    <td width="52%" align="center">
      <img src="docs/assets/web_cockpit_swiss.png" alt="瑞士高设计风格 Web 驾驶舱" />
      <br /><sub><b>瑞士高设计风格 Web 驾驶舱</b> — 14 关节座 31-DoF 胶囊体 CAD 人形、Braun 姿态仪与 8 通道时间戳示波器</sub>
    </td>
    <td width="48%" align="center">
      <img src="docs/assets/terminal_tui_claude.png" alt="Claude Code 暗黑高对比终端 TUI" />
      <br /><sub><b>Claude Code 暗黑高对比终端 TUI</b> — 14 节点连线骨架与 2×4 Braille 多线示波器，支持 SSH / Wi-Fi 零依赖直连</sub>
    </td>
  </tr>
</table>

---

## 本次更新亮点（2026-12）：零干扰真机黑匣子、PICO 全量时间对齐与 WandB/TB 曲线平滑

| 更新模块 | 核心改动说明 | 关键代码入口 |
| :--- | :--- | :--- |
| **真机零延迟/零抢占进程外黑匣子** | 真机运行默认启用 `--telemetry outproc`（独立 OS 进程与独立 GIL，绑至空闲核如 Thor CPU 4）：50 Hz 控制进程内**彻底关闭**高频率 ROS 遥测订阅与 Web 服务，仅在每帧末尾发送 1 个 `~15 µs`、`<= 1,280 B`（小于 MTU 不分片）的非阻塞二进制 UDP 旁路快照（`:9770`）。 | `sdk/common/telemetry_sidecar.py`、`sdk/rl_control_node.py`、`scripts/run_thor_scalebfm.sh` |
| **严格多时钟对齐 + PICO 14-Link 全量落盘** | 独立录包进程由 50 Hz `:9770` 控制快照 **tick-lock 唤醒**（控制-传感器对齐偏差 `ctrl_skew_ms < 0.5 ms`），同步记录 `t_mono_ns`、`ctrl_t_mono_ns`、`pico_t_mono_ns`（`pico_age_ms`）与 11 路底层 ROS `ros_stamp_ns`，并完整落盘 31 电机、29-DoF 控制指令、功率/支路限流与 **ScaleBFM + PICO 14-link 原始/重定向位姿**（67 列 CSV + 每 5 秒防掉电 NPZ 分片）。 | `sdk/common/telemetry_recorder.py`、`scripts/robot_telemetry_probe.py`、`sdk/teleop/xrobotoolkit_pico.py` |
| **真机交互页默认关闭 · CLI 按需开关与离线回放** | 真机运行默认**静默无头模式**（关闭 Web UI 并跳过每帧 120 字段 UI 绘图 dict 构造）；如需实时看图，可传 `--dashboard`（运行在独立录包进程内，绝不碰控制进程 GIL）；或事后用 `./xrobot3 replay <run_dir>` 零 ROS 2 离线复盘。 | `cli.py`、`scripts/robot_telemetry_probe.py` |
| **WandB / TensorBoard 风格去毛刺平滑叠加** | Web 驾驶舱示波器新增交互式 **EMA 平滑滑块（`0.00–0.98`）**、**Hampel MAD 去毛刺开关**与 **原始毛刺底图开关**（半透明淡色保留全部原始毛刺，实线前景展示去毛刺平滑曲线，鼠标悬停同步对照平滑值与原始值），并新增 `PICO/功率` 副图视图。 | `sdk/common/telemetry_dashboard.py` |

<div align="center">
  <img src="docs/assets/onboard_telemetry_architecture.png" alt="零干扰机载遥操作与时间对齐黑匣子架构示意图" />
  <br /><sub><b>零干扰机载控制、PICO 遥操与时间对齐黑匣子架构图</b> — <code>node1</code>（<code>1-4</code> PICO / <code>6-9</code> RT-99 <code>body_control</code>）与 Jetson AGX Thor（<code>6-8,10-12</code> 50 Hz 主控 + <code>15 µs</code> UDP <code>:9770</code> 旁路 → 独立 <code>CPU 4</code> 锁帧黑匣子与按需/离线 Web UI）严格硬隔离。</sub>
</div>

---

## 核心能力一览

| 模块 | 核心特性 | 主要代码入口 |
| :--- | :--- | :--- |
| **统一六态安全 FSM** | `STOP / ZERO / PASSIVE`（两段式余弦慢收臂 + 卸刚度）/ `FIX`（`2.5 s` 余弦自然垂臂站立）/ `SDK-A`（`v3 54k` `7,074` 帧）/ `WALK`（`MULTIAMP v17_40700`，分体 `0.30 s / 0.80 s` 余弦平滑交接），`50 Hz` 策略 + `1 kHz` 底层 PD，支持 `--torque-limit-scale` 与标定 `--power-limit` | `sdk/FSM/`、`sdk/common/torque_limiter.py` |
| **原生并联踝解算器** | 跨架构 C++17 闭链并联踝正逆解（Jetson AGX Thor `aarch64` 实测 **`5.30 µs`**，较 NumPy 快 `29.6×`），含 `±50 Nm` 电机对限幅与自动 NumPy 兜底 | `sdk/common/parallel_ankle.py`、`sdk/common/sptlib_cpp/` |
| **数据优先科研遥测** | 每次任务**默认自动落盘** 50 Hz 单调时钟同步的 `.npz + .csv + meta.json`，内置零依赖二次加工库（`load_telemetry_run`）及解耦 Web / 终端前端 | `sdk/common/telemetry_recorder.py`、`telemetry_dataset.py` |
| **并行 ScaleBFM 与自动 HIL** | 零侵入并行配置（`--profile scalebfm`），PICO + 双脚环遥操作，L1/L2/L3 安全降级，Thor TensorRT FP16（`1.003 ms / 941 Hz`），有线/Wi-Fi 只读自动 HIL | `sdk/policy/scalebfm/`、`scripts/scalebfm_hil_sim.py` |
| **可插拔 1 kHz 仿真引擎** | 默认 **MuJoCo 4.0**（`.venv-mj4`，兼容 `3.3.7`）+ 可选解耦 **RaiSim + Rayrai**，支持虚拟弹性吊绳与 3D 实时告警 HUD | `xmujoco/`、`sdk/policy/sdk_a_to/raisim_*` |
| **一键运维与双 ROS 2** | 内置 `deploy / upload / body / sync / check / diagnose`，自动适配 ROS 2 **Humble**（22.04）与 **Jazzy**（24.04） | `cli.py`、`install.sh`、`env.sh` |

---

## 系统架构

```text
     终端 CLI / WebSocket 控制台 (:12888)           瑞士 Web 驾驶舱 (:8766) · Claude-Code TUI
                     │                                           ▲  （严格只读 GET / 增量 Delta SSE）
                     ▼                                           │
   ┌──────────────────────────────────────────┐     ┌────────────┴─────────────────────────────┐
   │  50 Hz SDK 控制器与安全状态机 (FSM)       │────▶│  默认 50 Hz 科研级遥测黑匣子               │
   │  • SDK-A / DEXAMP / ScaleBFM (并行模块)   │     │  • synced_telemetry.npz / hil_*.npz      │
   │  • PD 力矩限幅器 & JitterMonitor v3       │     │  • synced_summary.csv + meta.json        │
   │  • 原生 C++17 并联踝 FK/IK 解算           │     │  • 二次科研加工：telemetry_dataset.py     │
   └────────────────────┬─────────────────────┘     └──────────────────────────────────────────┘
                        │  ROS 2 / FastRTPS DDS（29 关节 CmdMotorCtrl & MotorStatusMsg）
          ┌─────────────┴──────────────┐
          ▼                            ▼
    1 kHz 本地 / HIL 仿真         天工 3 真机硬件
    • MuJoCo 4.0 / 3.3.7         • 机载 x86_64 或 Jetson AGX Thor (aarch64)
    • 可选 RaiSim + Rayrai       • 有线 Offboard 或 Wi-Fi 只读 HIL 遥测桥
```

---

## 快速开始

### 1. 安装（支持 `x86_64` 与 Jetson `aarch64`，Ubuntu 22.04 Humble / 24.04 Jazzy）

```bash
git clone https://github.com/BenHuHuan/Xmimic_sdk3.git Xrobot3
cd Xrobot3
bash install.sh                      # 自动安装 ROS 2 依赖及对应架构的 sptlib_python
bash scripts/setup_mujoco4_dev.sh    # 可选：构建默认 MuJoCo 4.0 (.venv-mj4)
./xrobot3 check                      # 校验 29 关节 ONNX、deploy.json、力矩限幅与 URDF 契约
./xrobot3 diagnose                   # 全面检查 ROS 2、GPU 功耗、DDS 网卡、MuJoCo 与 RaiSim
```

### 2. 启动本地 / 真机回传仿真（`--interface lo`）

`./xrobot3 run --interface lo` **默认强制校验真机 `body_control` 实时回传**（`:8766` 的 `/leg/status` 与 `/imu/status` 必须 `health=ok` 且 `< 2 s`），直接用真机当前姿态初始化 MuJoCo 4.0，并**全程运行真机同款 `FuncSPTrans` 并联踝解算器**（`ROS_LOCALHOST_ONLY=1`，不向真机发任何电机指令）：

```bash
./xrobot3 run --interface lo --power-limit 3000 --torque-limit-scale 0.95  # 真机 body_control 回传 + 真机并联踝 MuJoCo 4.0（默认）
./xrobot3 run --interface lo --hil off                                     # 纯离线 MuJoCo 4.0 仿真（不连真机时显式指定）
./xrobot3 run --interface lo --hil off --headless --seconds 5              # 5 秒纯离线无头冒烟测试
./xrobot3 run --interface lo --mujoco-version 3.3.7                        # 无 .venv-mj4 时切回 3.3.7
```

### 3. 真机部署与控制

```bash
./xrobot3 interfaces                         # 查看本机可用 DDS 网卡
./xrobot3 run --interface <网卡名>            # 方式 A：网线直连 Offboard 控制（DDS Domain 0）

./xrobot3 deploy --host USER@ROBOT           # 方式 B：rsync 同步代码并在机载端执行 install.sh
./xrobot3 body --host USER@ROBOT             # 启动机载 body_control（1 kHz 底层驱动）
./xrobot3 remote --host USER@ROBOT --power-limit 3000 --torque-limit-scale 0.95  # 机载 SDK（3 kW 功率上限 + 0.95 倍力矩）
./xrobot3 body --host USER@ROBOT --stop      # 任务结束后安全停止 body_control
```

> **默认网络配置**：本地仿真默认 DDS Domain `174`（`lo`）；真机默认 Domain `0`（默认主机 `192.168.41.1`，可用 `--robot-ip` / `--domain` 覆盖）。任意命令附加 `--dry-run` 可仅预览实际执行命令。

---

## 并联踝解算器（`x86_64` & Jetson AGX Thor 原生 `aarch64`）

天工 3 左右踝关节采用**闭链二自由度并联机构**（电机对 `#55/#56` 与 `#65/#66`）。Xmimic SDK3 在 `sdk/common/parallel_ankle.py` 中提供跨架构统一封装，按以下优先级自动加载，上层控制代码零修改：

1. **原生 C++17 `sptlib_python`**：`x86_64` 使用预置厂商轮子；**Jetson AGX Thor / Orin (`aarch64`)** 使用仓内自研并预编译的原生 C++17 轮子（`sdk/lib/24/sptlib_python-0.1.0-cp312-cp312-linux_aarch64.whl`）。
2. **纯 NumPy 兜底**（`sdk/common/func_sp_trans_evt_opt.py`）：在任意平台保证 100% 可用。

### 实测性能与数值精度对标（1,000 组随机位姿 + 5,000 次循环）

| 后端 / 运行平台 | 平均耗时 | P99 耗时 | 相对 NumPy 加速 | 与 x86 厂商库最大偏差 `|Δq_S|` |
| :--- | :---: | :---: | :---: | :---: |
| **Jetson AGX Thor (`aarch64` C++17 `sptlib_python`)** | **`5.30 µs`** | **`5.29 µs`** | **`29.6×`** | **`8.89e-07 rad`** |
| x86_64 厂商预编译 `sptlib_python` | `22.85 µs` | `25.10 µs` | `6.9×` | 基准 (`0.0`) |
| 纯 Python / NumPy 兜底 | `156.76 µs` | `172.40 µs` | `1.0×` | `1.55e-15 rad`（对比 C++17） |

- **硬件级安全边界**：内置 NaN/超工作空间拦截与并联电机对 `±50 Nm` 力矩限幅（`sdk/common/torque_limiter.py` 中的 `clamp_parallel_ankle_torque`）。
- **任意 `aarch64` 开发板源码重编**（Jetson Thor / Orin，Python 3.10–3.12）：
  ```bash
  bash scripts/build_sptlib_aarch64.sh
  ```

---

## 科研级遥测日志与双端可视化

Xmimic SDK3 坚持 **零干扰、数据优先（Zero-Interference, Data-First）设计**：真机运行时，50 Hz 控制进程（`rl_control_node.py`）默认采用 **`--telemetry outproc`** 模式——进程内**零额外 ROS 遥测订阅、零 Web UI、零磁盘 I/O**，仅在每帧末尾发送 1 个 `~15 µs` 的非阻塞二进制 UDP 旁路快照（`<= 1,280 B`，不触发 IP 分片）至 `127.0.0.1:9770`。独立只读黑匣子进程（`scripts/robot_telemetry_probe.py`，Thor 默认绑核空闲 `CPU 4`）按控制快照 **tick-lock 唤醒**（`ctrl_skew_ms < 0.5 ms`），严格对齐底层传感器、控制指令与 PICO 遥操位姿，并以恒定 `O(1)` 内存增量写盘（每 5 s 落盘防掉电 NPZ 分片 + 0.2 s 刷盘 67 列 CSV）。

### 1. 默认落盘数据格式（多时钟严格对齐 + PICO 全量数据）

| 任务类型 | 默认落盘文件（`output/<run>/`） | 记录的核心同步字段与时间戳 |
| :--- | :--- | :--- |
| **真机 / 进程外独立黑匣子** | `synced_telemetry.npz` *（退出自动合并 5 s 防掉电 `chunks/`）*<br>`synced_summary.csv` *（67 列，`0.2 s` 实时刷盘）*<br>`meta.json` | **严格对齐时间戳**：`t_mono_ns`、`t_wall_ns`、`ctrl_t_mono_ns`、`ctrl_skew_ms`、`pico_t_mono_ns`、`pico_age_ms`、11 路底层 ROS 原始 `channel_ros_stamp_ns` 与 `channel_age_ms`<br>**底层传感器**：31 电机（`pos/vel/rpm/curr/temp/mos/err`）、多 IMU、并联踝串联态、SLAM、6 支路电源板、电池、SBUS、告警<br>**控制与功率限流**：`fsm_state_name`、`fsm_ms`、`policy_infer_ms`、`cmd_q_d_s/p[29]`、`cmd_tau_d_p[29]`、`pl_alpha`、`pl_branch_alpha`、`pl_p_before_w/after_w`、`pl_branch_curr_a[5]`<br>**ScaleBFM + PICO**：`pico_connected`、`pico_teleop_paused`、`pico_retarget_ms`、`pico_ref_pelvis_z`、`pico_right_a_seq`、全套 `14`-link `pico_raw_pos/quat` 与 `pico_ret_pos_w/quat` |
| **ScaleBFM HIL 仿真** | `hil_telemetry.npz`<br>`hil_summary.csv`<br>`hil_summary.json` | `t_s`、`q_obs_29`、`qd_obs_29`、`q_des_29`、`tau_cmd_29`、`ankle_parallel_cmd_4`、`pelvis_quat_wxyz`、`tilt_deg`、`policy_step_ms`、`ankle_us`、`joint_names_29` |

```python
# 零 ROS 2 依赖的科研二次加工示例
import sys; sys.path.insert(0, "sdk")
from common.telemetry_dataset import load_telemetry_run

run = load_telemetry_run("output/telemetry/20261224_174615_thor_hw")
print(run.research_metrics())      # 有效频率、同步抖动、倾角 P95、跟踪 RMSE、峰值力矩/电流、总耗电 Wh 等
knee = run.motor_series("l_knee")  # 按关节名直接提取对齐的 1D NumPy 序列：t_s, pos_rad, rpm, current_a, mos_temp_c, cmd_q_d_s
```

### 2. 真机默认无头 + CLI 按需开启交互页与 WandB/TB 风格平滑复盘

真机运行时交互页面**默认关闭**（零前端 CPU/内存开销），可通过 CLI 按需开启，或在笔记本上随时零 ROS 2 离线交互回放：

```bash
# 真机默认：独立空闲核静默录全量黑匣子（交互页面默认关闭）
./xrobot3 run --interface <网卡名> --profile scalebfm_thor --telemetry-cpu 4

# 真机按需开启实时 Web UI（运行在独立黑匣子进程内，绝不抢占 50 Hz 控制进程 GIL）
./xrobot3 run --interface <网卡名> --profile scalebfm_thor --telemetry-cpu 4 --dashboard --dashboard-port 8766
ssh -t nvidia@192.168.41.2 '~/start_scalebfm.sh --dashboard'

# 将控制旁路流直推有线笔记本（让 Thor 端录包 CPU 占用彻底归零）
./xrobot3 run --interface <网卡名> --profile scalebfm_thor --telemetry-target 192.168.41.4:9770

# 笔记本零 ROS 2 离线交互复盘（支持异常断电 chunks/ 自动恢复 + WandB/TB 平滑去毛刺）
./xrobot3 replay output/telemetry/<run_dir> --port 8766

# Claude Code 暗黑终端 TUI（实时或离线）
python3 scripts/telemetry_tui.py --url http://192.168.41.2:8766 --hz 5
python3 scripts/telemetry_tui.py --replay output/telemetry/<run_dir>
```

<div align="center">
  <img src="docs/assets/wandb_smoothing_preview.png" alt="WandB / TensorBoard 双层原始毛刺叠加与 Hampel 去毛刺平滑曲线示意图" />
  <br /><sub><b>WandB / TensorBoard 风格双层曲线平滑与去毛刺</b> — 支持交互拖动 <code>EMA</code> 平滑系数（<code>0.00–0.98</code>）、一键开关 <code>去毛刺 (Hampel)</code> 与 <code>叠加原始毛刺</code>：底层半透明完整保留原始毛刺，顶层实线清晰呈现平滑趋势，悬停实时并排对比 <code>平滑值 vs 原始值</code>。</sub>
</div>

- **Web 驾驶舱（`sdk/common/telemetry_dashboard.py`）**：瑞士/Braun 暖白纸基美学（`SWISS / DARK`）、14 关节座 31-DoF 胶囊体 CAD 人形、Braun 姿态与并联踝表盘、**WandB/TensorBoard 双层原始+去毛刺 EMA 示波器**、5 模式副图（含 `PICO/功率` 同步偏差/延迟/功耗/骨盆高度）、无线 `.npz/.csv` 下载与零 ROS 2 离线回放（`./xrobot3 replay`）。
- **终端 TUI（`sdk/common/telemetry_tui.py`）**：Claude Code 暗黑高对比配色，14 节点连线骨架与 2×4 Braille 坐标示波器，零第三方 pip 依赖。

---

## ScaleBFM 遥操作与自动 HIL 仿真

ScaleBFM 以**完全解耦的并行配置（`--profile scalebfm`）**集成，默认 `SDK-A / DEXAMP` 链路零交叉导入（由 `scripts/check_scalebfm_decoupling.py` 自动化守卫）。

- **多平台推理后端（`sdk/policy/scalebfm/backend.py`）**：自动按 `TensorRT .engine` → `ORT TensorRT` → `ORT CUDA` → `ORT CPU` 降级；ScaleBFM `v7_29000` 在 **Jetson AGX Thor 上 TensorRT FP16 实测中位耗时 `1.003 ms`（`941.1 Hz`）**。
- **XRoboToolkit PICO + 双脚环遥操作**：支持全部 8 种稀疏到全身控制模式（`Pelvis-1` … `WholeBody-14`），内置全零/断连四元数防护与 **L1/L2/L3 三级安全降级**（L1 脚环掉线 `7 → 2 → 7` 无缝热切、L2 断流安全冻结、L3 长断连回退 `FIX` / 倾倒触发 `STOP`）。
- **自动探测有线/Wi-Fi 只读 HIL 仿真**：自动探测 `192.168.41.1:8766` → `192.168.41.2:8766` → `172.20.10.14:8766` → `127.0.0.1:8766`，以真机实时底层遥测初始化并联动硬件急停，运行未修改的 `FSMStateScaleBFM` + 500 Hz 电机级 PD + 真实并联踝正逆解，**对真机严格零写入**，并默认保存 `hil_telemetry.npz`。

```bash
# 自动探测已连接真机主板 / Wi-Fi 端侧板 -> 交互式 3D MuJoCo HIL 仿真
./xrobot3 run --profile scalebfm --hil auto

# 无 PICO 固定动作 HIL 验证（仓内已附带行走展臂与双膝跪地起身测试轨迹）
python3 scripts/scalebfm_hil_sim.py --hil auto --teleop file \
  --motion-npz sdk/policy/scalebfm/fixed_kneel_roundtrip.npz \
  --max-run-tilt 85 --viewer

# 在 Jetson AGX Thor 或桌面 GPU 一键构建 FP16 TensorRT 引擎
python3 scripts/build_scalebfm_engine.py --onnx sdk/policy/scalebfm/policy.onnx --fp16
```

<div align="center">
  <img src="docs/assets/scalebfm_hil_showcase.png" alt="ScaleBFM v7_29000 真机底层回传 HIL 仿真演示" />
  <br /><sub><b>ScaleBFM v7_29000 真机回传 HIL 闭环仿真</b> — 左：行走展臂（<code>max_tilt=14.6°</code>） · 右：站立 → 双膝跪地 → 起身（<code>max_tilt=66.8°</code>，0 回退）</sub>
</div>

---

## 整机功率限幅与真机标定验证

Xmimic SDK3 内置**可选（opt-in）方向保持型整机功率限幅器**（`sdk/common/torque_limiter.py`、`sdk/common/robot_interface.py`），已完成天工 3 真机实测标定，可在高动态起身阶段防止电池 BMS 过流保护断电；YAML 默认严格保持 `power_limit.enabled: false` 与 `torque_limit_scale: 1.0`，且策略观测使用的 `ct_scale` 零改动。

- **CLI 启动级覆盖**：在 `./xrobot3 run` 或 `./xrobot3 remote` 传入 `--power-limit <瓦数|off>` 与 `--torque-limit-scale <0..1.0>`（`--torque-scale`），自动通过 SSH 透传并设置 `XMIGCS_POWER_LIMIT` 与 `XMIGCS_TORQUE_LIMIT_SCALE`，无需改写配置文件。
- **解耦标定 `power_ct_scale`**：可选 29 关节 `power_limit.power_ct_scale`（配 `R = 0.12 Ω`、`idle = 168 W`、`eff = 0.85`）**仅用于铜损功率估算**，绝不污染策略观测 `ct_scale`。
- **防断电 58 列黑匣子（`0.2 s` 刷盘）**：`synced_summary.csv` 新增 `battery_a`、6 路电源板支路电流、每帧电流 Top-2 电机 ID/电流/转速及 `pl_*` 功率限幅状态，刷盘周期由 `2.0 s` 缩短至 `0.2 s`。

### 天工 3 仰卧起身真机实测对照（`20 Hz` / `50 ms` 电源板底层日志）

| 实验 | 功率估算模型 | 软件限幅 | 实测 50 ms 峰值功率 | 实测 / 限幅 | 左腿单路峰 | 真机结果 |
| :---: | :--- | :---: | :---: | :---: | :---: | :--- |
| **Run 1** | 未标定（`R=0.04` + YAML `ct_scale`） | `2,000 W` | **`3,209.2 W`**（`-62.29 A @ 51.52 V`） | `1.605×` | `45.15 A` | 主电池 BMS 过流保护断电 ❌ |
| **Run 2** | 未标定（`R=0.04` + YAML `ct_scale`） | `1,500 W` | **`2,106.9 W`**（`-41.63 A @ 50.61 V`） | `1.405×` | `20.10 A` | 未断电；力矩被砍过深未站起 |
| **Run 3** | **标定模型**（`R=0.12` + `power_ct_scale`） | `2,700 W` | **`2,344.1 W`**（`-47.25 A @ 49.61 V`） | `0.868×` | `30.15 A` | 未断电；保守余量 `-356 W`，停在倾角 `17.1°` |
| **Run 4** | **标定模型**（`R=0.12` + `power_ct_scale`） | **`3,000 W`** | **`2,583.8 W`**（`-52.86 A @ 48.88 V`） | **`0.861×`** | `42.70 A` | **完整起身（`3.17 s`）+ 稳态连续站立 `203.5 s`（倾角 `2.72°`、均功 `218 W`、`0` 限幅）✅** |
| **Run 5 (`v3 54k`)** | **硬件对齐新模型** + **标定模型**（`0.95× τ`） | **`3,000 W`** | **`P_est = 2,545 W`**（折算母线 ~`2,200 W`；BMS `1,020 W`） | **`0.848×`（`0` 截断）** | `12.2 A` | **完整起身 + 稳态连续站立 `92.0 s`（BMS `238 W` / 估算 `206.6 W`、倾角抖动 `0.04°`、`0/6,470` 限幅）✅** |

完整 29 关节 `power_ct_scale` 参数、公式与 58 列黑匣子字段说明见 [docs/POWER_LIMIT_HARDWARE_VALIDATION.md](docs/POWER_LIMIT_HARDWARE_VALIDATION.md)。

---

## CLI 与交互指令参考

### 统一入口 CLI（`./xrobot3`）

| 命令 | 用途 |
| :--- | :--- |
| `./xrobot3 run` | 启动本地仿真（`--interface lo`）、ScaleBFM 自动 HIL（`--profile scalebfm --hil auto`）、有线 Offboard（`--interface NIC`）或机载 SSH（`--host USER@ROBOT`）；支持 `--power-limit`、`--torque-limit-scale`、`--telemetry {auto,outproc,inproc,off}`、`--dashboard` *（真机默认关闭）*、`--telemetry-target`、`--telemetry-cpu` |
| `./xrobot3 replay <dir>` | 零 ROS 2 启动离线交互式 Web 驾驶舱（`--host`、`--port`），内置 WandB/TB 双层平滑叠加与断电 `chunks/` 自动恢复 |
| `./xrobot3 check` | 校验 Python 环境、ROS 2 消息、力矩限幅器及 29 关节 ONNX / `deploy.json` / URDF 契约 |
| `./xrobot3 diagnose` | 检查 ROS 2、GPU 功耗温度、DDS 网卡、默认 MuJoCo 与可选 RaiSim 就绪态（`--json`、`--strict-raisim`） |
| `./xrobot3 interfaces` | 列出本机可用 IPv4 DDS 网卡 |
| `./xrobot3 sync` | 从 `main` 带进度条拉取最新 SDK（`--reinstall`、`--tarball`、`--dry-run`） |
| `./xrobot3 deploy` / `upload` | 通过 `rsync` 同步代码到机器人（`deploy` 会同步执行 `install.sh`） |
| `./xrobot3 body` / `remote` | 远程启停机载 `body_control`（`--stop`）或连接机载交互控制台（`remote` 支持 `--power-limit <W\|off>`） |

### 交互式状态机终端指令

| 指令 | 说明 |
| :--- | :--- |
| `STOP` / `ZERO` / `PASSIVE` | 当前姿态 PD 保持（启动默认 `STOP`）、余弦平滑归零（`ZERO`）、两段式余弦缓放（`PASSIVE`：`2.5 s` 自然收拢 + `1.2 s` 卸刚度） |
| `FIX`（`STAND`） | `2.5 s` 余弦位置 + `kp/kd` 同步插帧到对称自然垂臂站姿（`±17.2°`，与 `PASSIVE` 收拢目标一致） |
| `SDK-A` / `FILTER` / `REF` | 启动纯 `SDK-A` 策略（`v3 54k`，`7,074` 帧；默认 `STAND 184`，`DANCE 750..930`，`FULL 0..7073`）；调节 EMA 滤波或参考切片 |
| `WALK` / `VEL vx vy [wz]` | 启动 `MULTIAMP`（`composed_mlp_v17_hh_40700.onnx`，`50 Hz`）速度行走策略，含分体余弦交接（腿 `0.30 s` / 腰臂 `0.80 s`）与防误切匍匐保护 |
| `SCALEBFM` | 切入并行 ScaleBFM 遥操作状态（需使用 `--profile scalebfm` 启动） |
| `HANG ON\|OFF\|UP\|DOWN\|STRONGER\|WEAKER` | *（仅仿真）* 控制虚拟弹性躯干吊绳 |

<details>
<summary><b>仿真吊绳快捷键（MuJoCo &amp; Rayrai 3D 窗口）</b></summary>

> 请先点击 3D 渲染窗口使其获得键盘焦点。

| 操作 | 快捷键 | 说明 |
| :--- | :--- | :--- |
| 挂起 / 一键释放 | `F9` / `9` / `Insert` · `F10` / `0` / `Delete` | `H` / `KP0` / `KP5` 切换挂起与释放 |
| 升降高度（`±0.05 m`） | `↑` / `↓`（`PageUp`/`PageDown`、`7`/`8`） | 调整吊绳目标高度 |
| 调整刚度（`N/m`） | `.` / `KP+` 与 `,` / `KP-` | 低于 `65 N/m` 自动释放 |

</details>

<details>
<summary><b>可选：安装 RaiSim + Rayrai 物理后端（<code>--physics raisim</code>）</b></summary>

RaiSim 为完全解耦的可选组件，未安装不影响默认 MuJoCo 与真机使用。

```bash
sudo apt-get update && sudo apt-get install -y cmake g++ libeigen3-dev libsdl2-dev python3-venv
git clone https://github.com/BenHuHuan/raisim2Lib.git ../raisim2Lib
cd ../raisim2Lib && python3 -m venv .venv && source .venv/bin/activate && pip install numpy
source ./raisim_env.sh
cmake -S . -B build-py -DCMAKE_BUILD_TYPE=Release -DRAISIM_EXAMPLE=ON -DRAISIM_PY=ON
cmake --build build-py --parallel
```
在 [RaiSim 免费学术/试用授权表单](https://forms.gle/4bcS2GByKYdeKxmn7) 获取 `activation.raisim` 并保存至 `~/.raisim/activation.raisim`（或设置 `RAISIM_ACTIVATION_KEY`），随后执行 `./xrobot3 run --interface lo --physics raisim`。

</details>

<details>
<summary><b>仓库目录结构</b></summary>

```text
Xrobot3/
├── xrobot3 / cli.py / network.py            # 统一 CLI 入口与 FastRTPS DDS 网卡自动发现
├── env.sh / install.sh                      # ROS 2 Humble/Jazzy 及 x86_64/aarch64 一键安装脚本
├── scripts/
│   ├── build_sptlib_aarch64.sh              # Jetson Thor/Orin 原生 C++17 并联踝轮子构建脚本
│   ├── build_scalebfm_engine.py             # TensorRT FP16/FP32 引擎构建工具
│   ├── scalebfm_hil_sim.py                  # 自动探测有线/Wi-Fi 真机回传 HIL 仿真器
│   ├── robot_telemetry_probe.py             # 真机只读 ROS 2 遥测黑匣子 + Web/TUI 服务
│   ├── telemetry_tui.py                     # 独立终端 TUI（支持在线流、--replay 回放、--metrics 指标）
│   ├── setup_mujoco4_dev.sh                 # MuJoCo 4.0 (.venv-mj4) 构建脚本
│   └── check_*.py                           # 解耦、状态机、吊绳与 RaiSim 自动化回归套件
├── sdk/
│   ├── rl_control_node*.py                  # 50 Hz 主控节点（默认自动落盘 50 Hz 同步遥测）
│   ├── FSM/                                 # 五态状态机 + 并行 ScaleBFM 状态
│   ├── common/
│   │   ├── parallel_ankle.py                # 跨架构并联踝统一封装（C++17 -> NumPy 自动降级）
│   │   ├── sptlib_cpp/                      # 开源 C++17 并联踝解算源码
│   │   ├── torque_limiter.py                # 29 关节 + ±50 Nm 并联踝电机对力矩限幅器
│   │   ├── telemetry_recorder.py            # 50 Hz 单调时钟科研级遥测黑匣子
│   │   ├── telemetry_dataset.py             # 零依赖科研二次加工与离线回放加载库
│   │   ├── telemetry_dashboard.py           # 瑞士高设计风格 Web 驾驶舱（HTTP + 增量 SSE）
│   │   ├── telemetry_tui.py                 # Claude Code 暗黑高对比终端 Braille TUI
│   │   └── hil_telemetry_bridge.py          # 有线/Wi-Fi 自动探测只读 HIL 遥测桥
│   ├── lib/24/                              # x86_64 与 aarch64 预编译轮子（bodyctrl_msgs, sptlib）
│   ├── config/                              # 真机、仿真、Thor 机载/伴随盒与 Orin YAML 配置
│   ├── teleop/                              # XRoboToolkit PICO + 双脚环 + Direct-SE3 / Mink-IK
│   └── policy/
│       ├── scalebfm/                        # ScaleBFM 并行状态机、TRT/ORT 后端、HIL 与示例轨迹
│       ├── sdk_a_to/                        # SDK-A v3 54k 策略（7,074 帧）、deploy.json、JitterMonitor 与 RaiSim 桥
│       ├── multi_amp/                       # MULTIAMP（v17_40700）默认 WALK 行走策略（分体余弦预热）
│       ├── passive/                         # 两段式余弦慢收臂 + 卸刚度 PASSIVE 状态
│       └── fix/                             # 对称自然垂臂站立 PD 目标（2.5 s 余弦插帧）
├── xmujoco/ & assets/                       # 天工 3 MuJoCo 渲染视图、DDS 桥与 MJCF/STL 模型
└── docs/assets/                             # README 实拍示例图
```

</details>

---

## 验证与硬件安全清单

每次改动提交或真机部署前，建议运行以下完整验证套件：

```bash
./xrobot3 check
./xrobot3 diagnose
python3 scripts/check_scalebfm_decoupling.py      # 6/6 解耦、并联踝精度、PICO 与 FSM L1/L2/L3 回归
source env.sh && python3 scripts/check_onboard_terminal.py
source env.sh && python3 scripts/check_power_limit_cli.py
.venv-mj4/bin/python scripts/check_sim_suspension.py
.venv-mj4/bin/python scripts/check_raisim_backend.py
./xrobot3 run --interface lo --headless --seconds 5
```

> **真机安全提醒**：仿真通过**不代表**真机可直接上电运行。上真机前务必核对关节反馈符号与零偏、DDS Domain（真机 `0` vs 仿真 `174`）、物理与遥控急停就绪状态、电池电量以及 [deploy.json](sdk/policy/sdk_a_to/deploy.json) 中的力矩限幅。上游依赖与锁定 Commit 见 [UPSTREAM.json](UPSTREAM.json)。
