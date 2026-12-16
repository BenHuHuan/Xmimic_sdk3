"""Hardware-in-the-Loop (HIL) Real-Telemetry-Backed ScaleBFM Teleop Simulator for Tiangong 3.

SAFETY GUARANTEE:
  100% STRICTLY READ-ONLY ON REAL HARDWARE!
  Connects to the robot motherboard (wired 192.168.41.1 / Thor 192.168.41.2) or
  wireless Wi-Fi edge board (e.g. 172.20.10.14) ONLY via read-only HTTP GET / SSE.
  ZERO motor commands are ever published to the real robot.

Modes:
  - `auto` (default): Probes wired motherboard -> wired Thor -> Wi-Fi edge board.
      If a real board is reachable, automatically activates real-hardware-backed
      HIL simulation (`hil_hybrid` by default, or `hil_shadow` if requested).
      Otherwise seamlessly falls back to pure offline MuJoCo simulation.
  - `hybrid`: Initializes MuJoCo posture & pelvis attitude from live real-board
      telemetry (when motors report), runs 500 Hz closed-loop MuJoCo physics stepped
      by the UNMODIFIED real-robot `FSMStateScaleBFM` teleop controller at 50 Hz,
      with real `parallel_ankle` FK/IK + ±50 Nm motor torque clamp on every tick,
      plus live real-hardware E-STOP / battery / SBUS / IMU telemetry supervision.
  - `shadow`: Feeds live real-robot IMU + 31-motor encoders (via parallel-ankle FK)
      directly into `FSMStateScaleBFM` + parallel-ankle IK to compute exact outgoing
      commands & torque limits without actuating the robot, mirroring the live robot
      posture into the MuJoCo 3D twin (gracefully fuses MuJoCo physics if real motors
      are powered off in standby while keeping live real IMU/E-STOP/Battery active).
  - `off`: Pure offline MuJoCo 500 Hz closed-loop simulation with parallel-ankle loop.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from common.control_timing import LinearTargetInterpolator
from common.hil_telemetry_bridge import (
    HilEndpoint,
    HilHardwareStatus,
    RealHardwareTelemetryBridge,
    detect_real_hardware_endpoint,
)
from common.parallel_ankle import (
    ACTIVE_ANKLE_BACKEND,
    create_parallel_ankle_solver,
    guard_ankle_diamond,
    project_parallel_ankle_torque,
)
from common.robot_data import RobotData
from common.torque_limiter import clamp_parallel_ankle_torque
from FSM.fsm_base import FSMStateName
from teleop.file_replay_source import FileReplayTeleopSource
from teleop.protocol import (
    BFM_MODE_NAMES,
    ReferencePoseFrame,
    TIANGONG3_14_BODY_NAMES,
    TeleopHealth,
    TeleopSource,
)
from teleop.xrobotoolkit_pico import XRoboToolkitPicoSource

from .backend import ScaleBfmInferenceBackend
from .fsm_scalebfm import FSMStateScaleBFM


class MuJoCoStandingTeleopSource(TeleopSource):
    """Built-in upright 14-link standing reference generated from MuJoCo FK."""

    def __init__(self, mj_model: Any, default_dof_pos: np.ndarray) -> None:
        import mujoco

        data = mujoco.MjData(mj_model)
        data.qpos[0:3] = [0.0, 0.0, 0.98]
        data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[7 : 7 + len(default_dof_pos)] = default_dof_pos
        mujoco.mj_forward(mj_model, data)

        pos = np.zeros((14, 3), dtype=np.float32)
        quat = np.zeros((14, 4), dtype=np.float32)
        quat[:, 0] = 1.0
        for i, bname in enumerate(TIANGONG3_14_BODY_NAMES):
            bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, bname)
            if bid >= 0:
                pos[i] = data.xpos[bid].astype(np.float32)
                quat[i] = data.xquat[bid].astype(np.float32)
        # Shift so feet sit cleanly at z >= 0 while pelvis retains nominal height
        min_foot_z = float(min(pos[3, 2], pos[6, 2]))
        if min_foot_z > 0.02:
            pos[:, 2] -= (min_foot_z - 0.05)

        self._pos = pos
        self._quat = quat
        self._valid = np.ones(14, dtype=bool)
        self._frames = 0

    def start(self) -> None:
        return

    def stop(self) -> None:
        return

    def latest_frame(self) -> Optional[ReferencePoseFrame]:
        self._frames += 1
        return ReferencePoseFrame(
            t_mono=time.monotonic(),
            body_pos_w=self._pos.copy(),
            body_quat_wxyz=self._quat.copy(),
            valid_mask=self._valid.copy(),
            source_name="mujoco_standing_ref",
        )

    def query_causal_future(
        self,
        future_idx: Sequence[int],
        policy_dt: float,
        now_mono: Optional[float] = None,
    ) -> Optional[Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]]:
        k = len(future_idx)
        pos_k = np.repeat(self._pos[None, :, :], k, axis=0)
        quat_k = np.repeat(self._quat[None, :, :], k, axis=0)
        toff = np.asarray([idx * float(policy_dt) for idx in future_idx], dtype=np.float32).reshape(k, 1)
        self._frames += 1
        return pos_k, quat_k, toff, self._valid.copy(), 0.0

    def health(self, now_mono: Optional[float] = None) -> TeleopHealth:
        return TeleopHealth(
            connected=True,
            frame_age_s=0.0,
            buffer_span_s=1.0,
            pelvis_valid=True,
            hands_valid=True,
            ankles_valid=True,
            total_frames=self._frames,
            source_name="mujoco_standing_ref",
        )


class DiagnosticHoldBackend:
    """Safe zero-action hold backend used ONLY when no ONNX/TensorRT policy file is supplied."""

    def __init__(self, default_dof_pos: np.ndarray) -> None:
        self._default = np.asarray(default_dof_pos, dtype=np.float32).reshape(29)
        self.backend_name = "diagnostic_standing_hold"
        self.active_backend = "diagnostic_standing_hold"
        self.device_label = "cpu (no policy.onnx supplied)"
        self.last_infer_ms = 0.0

    def run(self, inputs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        return self._default[None, :].copy(), np.zeros((1, 29), dtype=np.float32)

    def infer(self, inputs: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        return self.run(inputs)

    def close(self) -> None:
        return


@dataclass
class HilRunSummary:
    hil_requested: str
    hil_active_mode: str
    hardware_detected: bool
    hardware_url: Optional[str]
    hardware_transport: Optional[str]
    hardware_rtt_ms: Optional[float]
    hardware_motors_live: bool
    hardware_imu_live: bool
    hardware_battery_pct: Optional[float]
    policy_backend: str
    ankle_backend: str
    teleop_source: str
    control_mode: str
    steps_50hz: int
    sim_time_s: float
    estop_triggered: bool
    fallback_state: Optional[str]
    avg_policy_step_ms: float
    avg_ankle_roundtrip_us: float
    max_tilt_deg: float
    max_torque_nm: float
    out_dir: Optional[str]
    interp_500hz: bool = False
    ankle_50nm_clamp_steps: int = 0
    max_ankle_motor_nm: float = 0.0


class ScaleBfmHilSimulator:
    """Runs the real-robot `FSMStateScaleBFM` teleop stack in auto-HIL or offline MuJoCo."""

    ANKLE_SLOTS = (4, 5, 10, 11)

    def __init__(
        self,
        *,
        sdk_root: Optional[Path] = None,
        config_path: Optional[Path] = None,
        hil_mode: str = "auto",
        hil_url: Optional[str] = None,
        teleop_kind: str = "auto",
        motion_npz: Optional[Path] = None,
        onnx_path: Optional[Path] = None,
        engine_path: Optional[Path] = None,
        control_mode: Optional[int] = None,
        max_run_tilt_deg: Optional[float] = None,
        ankle_backend: str = "auto",
        allow_mock_policy: bool = True,
        interp_500hz: bool = False,
        out_dir: Optional[Path] = None,
    ) -> None:
        self.sdk_root = Path(sdk_root) if sdk_root else Path(__file__).resolve().parents[2]
        self.config_path = Path(config_path) if config_path else (self.sdk_root / "config/scalebfm_sim.yaml")
        self.hil_requested = str(hil_mode).strip().lower()
        if self.hil_requested not in ("auto", "hybrid", "shadow", "off"):
            raise ValueError(f"Unsupported hil_mode={hil_mode!r}; expected auto|hybrid|shadow|off")

        self.hil_url = hil_url
        self.teleop_kind = str(teleop_kind).strip().lower()
        self.motion_npz = Path(motion_npz) if motion_npz else None
        self.onnx_path = Path(onnx_path) if onnx_path else None
        self.engine_path = Path(engine_path) if engine_path else None
        self.control_mode_override = control_mode
        self.allow_mock_policy = bool(allow_mock_policy)
        self.interp_500hz = bool(interp_500hz)
        self.out_dir = Path(out_dir) if out_dir else None

        self.ankle_solver = create_parallel_ankle_solver(ankle_backend)
        self.ankle_backend_name = getattr(self.ankle_solver, "backend_name", ACTIVE_ANKLE_BACKEND)

        # 1. Auto-detect real robot motherboard (wired) or Wi-Fi edge board
        self.endpoint: Optional[HilEndpoint] = None
        self.bridge: Optional[RealHardwareTelemetryBridge] = None
        if self.hil_requested != "off":
            self.endpoint = detect_real_hardware_endpoint(explicit_url=self.hil_url, timeout=0.65)
            if self.endpoint is not None:
                self.bridge = RealHardwareTelemetryBridge(
                    self.endpoint,
                    stream_hz=10.0,
                    ankle_solver=self.ankle_solver,
                )

        if self.endpoint is None:
            self.hil_active_mode = "offline_mujoco"
        elif self.hil_requested == "shadow":
            self.hil_active_mode = "hil_shadow"
        else:
            # `auto` or `hybrid` when real board detected -> closed-loop MuJoCo + real telemetry supervision
            self.hil_active_mode = "hil_hybrid"

        # 2. Load Tiangong 3 MuJoCo scene
        import mujoco

        self._mujoco = mujoco
        scene_xml = self.sdk_root / "policy/sdk_a_to/scene_unitree_visual.xml"
        if not scene_xml.is_file():
            raise FileNotFoundError(f"Tiangong 3 MuJoCo XML not found: {scene_xml}")
        self.mj_model = mujoco.MjModel.from_xml_path(str(scene_xml))
        self.mj_model.opt.timestep = 0.002  # 500 Hz physics, 10 substeps per 50 Hz policy tick
        self.mj_data = mujoco.MjData(self.mj_model)

        # 3. Build RobotData matching onboard contract
        self.robot_data = RobotData(motor_num=29, whole_joint_num=35)
        self.robot_data.control_dt_ = 0.02
        self.robot_data.config_file_ = str(self.config_path)

        deploy_json = self.sdk_root / "policy/scalebfm/deploy.json"
        self.contract = json.loads(deploy_json.read_text(encoding="utf-8"))
        self.default_dof_pos = np.asarray(self.contract["default_dof_pos"], dtype=np.float64)
        self.effort_limits = np.asarray(self.contract["effort"], dtype=np.float64)

        # 4. Build Inference Backend (Real TRT/ONNX if present, else safe diagnostic hold)
        self.backend = self._init_backend()

        # 5. Build Teleop Source (PICO -> File -> MuJoCo upright standing ref)
        self.teleop_source = self._init_teleop_source()

        # 6. Instantiate UNMODIFIED real-robot `FSMStateScaleBFM`
        self.fsm = FSMStateScaleBFM(
            self.robot_data,
            teleop_source=self.teleop_source,
            backend=self.backend,
            deploy_json_path=deploy_json,
        )
        if self.control_mode_override is not None:
            self.fsm.set_requested_mode(self.control_mode_override)
        if max_run_tilt_deg is not None:
            self.fsm.max_run_tilt_deg = float(max_run_tilt_deg)

    def _init_backend(self) -> Any:
        policy_dir = self.sdk_root / "policy/scalebfm"
        onnx_p = self.onnx_path or (policy_dir / "policy.onnx")
        eng_p = self.engine_path or (policy_dir / "policy_fp16.engine")
        if (onnx_p and onnx_p.is_file()) or (eng_p and eng_p.is_file()):
            be = ScaleBfmInferenceBackend(
                onnx_path=onnx_p if onnx_p.is_file() else None,
                engine_path=eng_p if eng_p.is_file() else None,
                preference="auto",
                ort_intra_threads=4,
            )
            be.warmup(self.default_dof_pos)
            return be
        if not self.allow_mock_policy:
            raise FileNotFoundError(
                f"ScaleBFM ONNX/TensorRT policy not found at {onnx_p} or {eng_p}. "
                "Pass --onnx <path> or allow diagnostic hold mode."
            )
        return DiagnosticHoldBackend(self.default_dof_pos)

    def _init_teleop_source(self) -> TeleopSource:
        if self.teleop_kind == "pico":
            return XRoboToolkitPicoSource()
        if self.teleop_kind == "file":
            if not self.motion_npz or not self.motion_npz.is_file():
                raise FileNotFoundError(f"Motion file not found: {self.motion_npz}")
            return FileReplayTeleopSource(self.motion_npz, loop=True)
        if self.teleop_kind == "standing":
            return MuJoCoStandingTeleopSource(self.mj_model, self.default_dof_pos)
        # auto: prefer explicit motion_npz -> live PICO SDK if PC service running -> standing ref
        if self.motion_npz and self.motion_npz.is_file():
            return FileReplayTeleopSource(self.motion_npz, loop=True)
        default_npz = self.sdk_root / "policy/scalebfm/sample_motion.npz"
        if default_npz.is_file():
            return FileReplayTeleopSource(default_npz, loop=True)
        return MuJoCoStandingTeleopSource(self.mj_model, self.default_dof_pos)

    def _sync_mujoco_to_robot_data(self) -> None:
        """Write MuJoCo 500 Hz state into `robot_data` (with real parallel-ankle roundtrip)."""
        q_s = self.mj_data.qpos[7:36].astype(np.float64).copy()
        qd_s = self.mj_data.qvel[6:35].astype(np.float64).copy()
        tau_s = self.mj_data.ctrl[:29].astype(np.float64).copy()

        # Roundtrip ankle state through real parallel-ankle IK -> FK to capture real linkage kinematics
        ank_q = guard_ankle_diamond([q_s[i] for i in self.ANKLE_SLOTS])
        ank_qd = np.array([qd_s[i] for i in self.ANKLE_SLOTS], dtype=np.float64)
        ank_tau = np.array([tau_s[i] for i in self.ANKLE_SLOTS], dtype=np.float64)
        if self.ankle_solver.set_s_des(ank_q, ank_qd, ank_tau) and self.ankle_solver.calc_joint_pos_ref():
            self.ankle_solver.calc_joint_tor_des()
            ok_p, q_p, qd_p, tau_p = self.ankle_solver.get_p_des()
            if ok_p:
                if self.ankle_solver.set_p_est(q_p, qd_p, tau_p) and self.ankle_solver.calcFK() and self.ankle_solver.calcIK():
                    ok_s, q_s_rt, qd_s_rt, tau_s_rt = self.ankle_solver.get_s_state()
                    if ok_s:
                        for k, idx in enumerate(self.ANKLE_SLOTS):
                            q_s[idx] = float(q_s_rt[k])
                            qd_s[idx] = float(qd_s_rt[k])
                            tau_s[idx] = float(tau_s_rt[k])

        self.robot_data.q_a_s_[6:35] = q_s
        self.robot_data.q_dot_a_s_[6:35] = qd_s
        self.robot_data.tau_a_s_[6:35] = tau_s

        quat_wxyz = self.mj_data.qpos[3:7].astype(np.float64).copy()
        qn = float(np.linalg.norm(quat_wxyz))
        if qn > 1e-6:
            quat_wxyz /= qn
        gyro_body = self.mj_data.qvel[3:6].astype(np.float64).copy()
        self.robot_data.sdk_a_pelvis_quat = quat_wxyz.astype(np.float32)
        self.robot_data.sdk_a_gyro = gyro_body.astype(np.float32)

        # Also fill euler imu_data_ [yaw, pitch, roll, gx, gy, gz, ax, ay, az]
        from scipy.spatial.transform import Rotation

        r_xyzw = np.array([quat_wxyz[1], quat_wxyz[2], quat_wxyz[3], quat_wxyz[0]], dtype=np.float64)
        roll, pitch, yaw = Rotation.from_quat(r_xyzw).as_euler("xyz")
        self.robot_data.imu_data_[0:3] = [yaw, pitch, roll]
        self.robot_data.imu_data_[3:6] = gyro_body
        self.robot_data.imu_data_[6:9] = [0.0, 0.0, 9.81]

    def _compute_pd_and_parallel_ankle_cmd(self) -> Tuple[np.ndarray, np.ndarray, float]:
        """Compute 29-DOF PD torque + real parallel-ankle IK & ±50 Nm hardware clamp."""
        q_s = self.robot_data.q_a_s_[6:35]
        qd_s = self.robot_data.q_dot_a_s_[6:35]
        q_des = self.robot_data.q_d_s_[6:35]
        qd_des = self.robot_data.q_dot_d_s_[6:35]
        kp = self.robot_data.joint_kp_s_[:29]
        kd = self.robot_data.joint_kd_s_[:29]

        tau_s = kp * (q_des - q_s) + kd * (qd_des - qd_s)
        tau_s = np.clip(tau_s, -self.effort_limits, self.effort_limits)

        # Real hardware parallel-ankle IK + direction-preserving Jacobian-projected ±50 Nm clamp
        t0 = time.perf_counter_ns()
        ank_q_des = guard_ankle_diamond([q_des[i] for i in self.ANKLE_SLOTS])
        ank_qd_des = np.array([qd_des[i] for i in self.ANKLE_SLOTS], dtype=np.float64)
        ank_tau_des = np.array([tau_s[i] for i in self.ANKLE_SLOTS], dtype=np.float64)
        ank_q_cur = np.array([q_s[i] for i in self.ANKLE_SLOTS], dtype=np.float64)

        ank_tau_safe, _tau_p_uncl, _tau_p_safe, _ = project_parallel_ankle_torque(
            ank_q_cur, ank_tau_des, motor_limit_nm=50.0
        )
        for k, idx in enumerate(self.ANKLE_SLOTS):
            tau_s[idx] = float(np.clip(ank_tau_safe[k], -self.effort_limits[idx], self.effort_limits[idx]))

        q_p_cmd = ank_q_des.copy()
        if self.ankle_solver.set_s_des(ank_q_des, ank_qd_des, ank_tau_safe) and self.ankle_solver.calc_joint_pos_ref():
            self.ankle_solver.calc_joint_tor_des()
            ok_p, q_p_des, _qd_p_des, _tau_p_des = self.ankle_solver.get_p_des()
            if ok_p:
                q_p_cmd = q_p_des
        ankle_us = (time.perf_counter_ns() - t0) * 1e-3
        return tau_s, q_p_cmd, ankle_us

    def run(
        self,
        *,
        seconds: float = 5.0,
        viewer: bool = False,
        realtime: bool = False,
        render_mp4: Optional[Path] = None,
        verbose: bool = True,
    ) -> HilRunSummary:
        hw_status: Optional[HilHardwareStatus] = None
        if self.bridge is not None:
            self.bridge.start()
            hw_status = self.bridge.populate_robot_data(self.robot_data)

        # If using FileReplayTeleopSource, pre-warm 12 frames (240ms) into the causal ring buffer
        # and run wall-clock paced (50 Hz) so `FSMStateScaleBFM`'s monotonic clock aligns 1:1.
        is_file_replay = isinstance(self.teleop_source, FileReplayTeleopSource)
        if is_file_replay:
            now0 = time.monotonic()
            for k in range(12):
                self.teleop_source.push_next_frame(t_mono=now0 - (11 - k) * 0.02)
            self.teleop_source.start()
            realtime = True

        # Initialize MuJoCo posture (from real robot if motors live, else motion clip frame 0 or neutral pose)
        self.mj_data.qpos[:] = 0.0
        self.mj_data.qvel[:] = 0.0
        init_z = 0.92
        init_quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        init_dof = self.default_dof_pos.copy()

        if is_file_replay and self.motion_npz and self.motion_npz.is_file():
            try:
                mdat = np.load(self.motion_npz)
                if "body_pos_w" in mdat:
                    init_z = float(mdat["body_pos_w"][0, 0, 2])
                if "body_quat_wxyz" in mdat:
                    init_quat = np.asarray(mdat["body_quat_wxyz"][0, 0], dtype=np.float64)
                if "joint_pos" in mdat and mdat["joint_pos"].shape[1] == 29:
                    init_dof = np.asarray(mdat["joint_pos"][0], dtype=np.float64)
            except Exception:
                pass

        self.mj_data.qpos[0:3] = [0.0, 0.0, init_z]
        if hw_status and hw_status.imu_live and hasattr(self.robot_data, "sdk_a_pelvis_quat"):
            self.mj_data.qpos[3:7] = self.robot_data.sdk_a_pelvis_quat.astype(np.float64)
        else:
            self.mj_data.qpos[3:7] = init_quat

        if hw_status and hw_status.motors_live:
            self.mj_data.qpos[7:36] = self.robot_data.q_a_s_[6:35].copy()
        else:
            self.mj_data.qpos[7:36] = init_dof
        self._mujoco.mj_forward(self.mj_model, self.mj_data)

        if self.hil_active_mode != "hil_shadow" or not (hw_status and hw_status.motors_live):
            self._sync_mujoco_to_robot_data()

        self.fsm.on_enter()

        renderer = None
        render_cam = None
        rendered_frames: List[np.ndarray] = []
        if render_mp4 is not None:
            renderer = self._mujoco.Renderer(self.mj_model, height=480, width=640)
            render_cam = self._mujoco.MjvCamera()
            render_cam.type = self._mujoco.mjtCamera.mjCAMERA_TRACKING
            pelvis_id = self._mujoco.mj_name2id(self.mj_model, self._mujoco.mjtObj.mjOBJ_BODY, "pelvis")
            render_cam.trackbodyid = pelvis_id if pelvis_id >= 0 else 1
            render_cam.distance = 2.65
            render_cam.azimuth = 135.0
            render_cam.elevation = -14.0

        if verbose:
            if self.endpoint is not None:
                print(
                    f"[ScaleBFM-HIL] Auto-detected REAL hardware ({self.endpoint.transport}) @ {self.endpoint.url} "
                    f"(RTT={self.endpoint.latency_ms:.1f}ms, motors={self.endpoint.motor_count}, "
                    f"topics={self.endpoint.active_topic_count}, bat={self.endpoint.battery_pct}%, estop={self.endpoint.estop})"
                )
                print(
                    f"[ScaleBFM-HIL] Active mode={self.hil_active_mode} | READ-ONLY on real robot (ZERO motor commands sent) | "
                    f"policy={getattr(self.backend, 'backend_name', type(self.backend).__name__)} | "
                    f"ankle={self.ankle_backend_name} | teleop={self.teleop_source.health().source_name}"
                )
            else:
                print(
                    f"[ScaleBFM-HIL] No real board reachable -> offline MuJoCo sim | "
                    f"policy={getattr(self.backend, 'backend_name', type(self.backend).__name__)} | "
                    f"ankle={self.ankle_backend_name} | teleop={self.teleop_source.health().source_name}"
                )

        n_steps = max(1, int(round(float(seconds) / 0.02)))
        log_t: List[float] = []
        log_q_obs: List[np.ndarray] = []
        log_qd_obs: List[np.ndarray] = []
        log_q_des: List[np.ndarray] = []
        log_tau: List[np.ndarray] = []
        log_ank_p: List[np.ndarray] = []
        log_quat: List[np.ndarray] = []
        log_tilt: List[float] = []
        step_ms_list: List[float] = []
        ankle_us_list: List[float] = []

        estop_tripped = False
        fallback_state: Optional[str] = None
        max_tilt = 0.0
        max_tau = 0.0
        ankle_50nm_clamp_steps = 0
        max_ankle_motor_nm = 0.0
        target_interp = LinearTargetInterpolator(n_substeps=10, enabled=self.interp_500hz)
        target_interp.reset(self.mj_data.qpos[7:36])

        mj_viewer_ctx = None
        mj_viewer = None
        if viewer:
            import mujoco.viewer

            mj_viewer_ctx = mujoco.viewer.launch_passive(self.mj_model, self.mj_data)
            mj_viewer = mj_viewer_ctx.__enter__()

        try:
            for step in range(n_steps):
                t_loop = time.perf_counter()
                self.robot_data.time_now_ = step * 0.02

                # 1. Poll live real-board telemetry (always strictly READ-ONLY)
                if self.bridge is not None:
                    hw_status = self.bridge.populate_robot_data(self.robot_data)
                    if hw_status.estop:
                        estop_tripped = True
                        fallback_state = "STOP (real hardware E-STOP)"
                        if verbose:
                            print(f"[ScaleBFM-HIL] t={step*0.02:.2f}s REAL HARDWARE E-STOP DETECTED -> halting sim!")
                        break

                use_live_shadow = bool(
                    self.hil_active_mode == "hil_shadow"
                    and hw_status is not None
                    and hw_status.motors_live
                )

                if not use_live_shadow:
                    self._sync_mujoco_to_robot_data()
                    # When real board is in standby (motors off) but IMU is live, report real IMU tilt alongside sim
                    if hw_status and hw_status.imu_live and self.hil_active_mode == "hil_shadow":
                        self.mj_data.qpos[3:7] = self.robot_data.sdk_a_pelvis_quat.astype(np.float64)

                # 2. Run UNMODIFIED real-robot ScaleBFM teleop FSM
                t_pol = time.perf_counter()
                self.fsm.run(self.robot_data.control_flag)
                step_ms_list.append((time.perf_counter() - t_pol) * 1000.0)

                # 3. Compute 50 Hz parallel-ankle target IK + 500 Hz motor-level PD control
                #    (matching real Tiangong 3 onboard motor-driver PD loop + ±50 Nm ankle motor clamp)
                q_des = self.robot_data.q_d_s_[6:35].copy()
                qd_des = self.robot_data.q_dot_d_s_[6:35].copy()
                kp = self.robot_data.joint_kp_s_[:29].copy()
                kd = self.robot_data.joint_kd_s_[:29].copy()

                tau_s, q_p_cmd, ankle_us = self._compute_pd_and_parallel_ankle_cmd()
                ankle_us_list.append(ankle_us)

                # 4. Advance MuJoCo twin
                if use_live_shadow:
                    # Pure kinematic shadow mirror of real robot encoders + real IMU
                    self.mj_data.qpos[7:36] = self.robot_data.q_a_s_[6:35].copy()
                    if hw_status and hw_status.imu_live:
                        self.mj_data.qpos[3:7] = self.robot_data.sdk_a_pelvis_quat.astype(np.float64)
                    self._mujoco.mj_forward(self.mj_model, self.mj_data)
                else:
                    # Closed-loop 500 Hz MuJoCo physics:
                    #   - Linear target ramp across 10 substeps (when interp_500hz=True) eliminates 50 Hz ZOH torque kicks
                    #   - Direction-preserving Jacobian-projected ±50 Nm parallel-ankle clamp on EVERY 500 Hz substep
                    target_interp.set_target(q_des)
                    step_ank_clipped = False
                    for sub in range(10):
                        q_sub = self.mj_data.qpos[7:36]
                        qd_sub = self.mj_data.qvel[6:35]
                        q_des_sub = target_interp.at(sub)
                        tau_sub = np.clip(kp * (q_des_sub - q_sub) + kd * (qd_des - qd_sub), -self.effort_limits, self.effort_limits)
                        ank_q_sub = np.array([q_sub[i] for i in self.ANKLE_SLOTS], dtype=np.float64)
                        ank_tau_sub = np.array([tau_sub[i] for i in self.ANKLE_SLOTS], dtype=np.float64)
                        ank_tau_safe, tau_p_uncl, _tau_p_safe, ank_clipped = project_parallel_ankle_torque(
                            ank_q_sub, ank_tau_sub, motor_limit_nm=50.0
                        )
                        max_ankle_motor_nm = max(max_ankle_motor_nm, float(np.max(np.abs(tau_p_uncl))))
                        if ank_clipped:
                            step_ank_clipped = True
                            for k, idx in enumerate(self.ANKLE_SLOTS):
                                tau_sub[idx] = float(np.clip(ank_tau_safe[k], -self.effort_limits[idx], self.effort_limits[idx]))
                        self.mj_data.ctrl[:29] = tau_sub
                        self._mujoco.mj_step(self.mj_model, self.mj_data)
                    if step_ank_clipped:
                        ankle_50nm_clamp_steps += 1
                    tau_s = tau_sub

                if mj_viewer is not None:
                    if not mj_viewer.is_running():
                        break
                    mj_viewer.sync()
                if renderer is not None:
                    renderer.update_scene(self.mj_data, camera=render_cam)
                    rendered_frames.append(renderer.render().copy())

                # Check FSM safety fallback
                fb = getattr(self.fsm, "_force_fallback_state", None)
                if fb is not None:
                    fallback_state = fb.name if isinstance(fb, FSMStateName) else str(fb)

                # Record telemetry
                q_wxyz = getattr(self.robot_data, "sdk_a_pelvis_quat", np.array([1, 0, 0, 0], dtype=np.float32))
                # Tilt angle from vertical
                w, x, y, z = float(q_wxyz[0]), float(q_wxyz[1]), float(q_wxyz[2]), float(q_wxyz[3])
                gz = 1.0 - 2.0 * (x * x + y * y)
                tilt = math.degrees(math.acos(max(-1.0, min(1.0, gz))))
                max_tilt = max(max_tilt, tilt)
                max_tau = max(max_tau, float(np.max(np.abs(tau_s))))

                log_t.append(step * 0.02)
                log_q_obs.append(self.robot_data.q_a_s_[6:35].copy())
                log_qd_obs.append(self.robot_data.q_dot_a_s_[6:35].copy())
                log_q_des.append(self.robot_data.q_d_s_[6:35].copy())
                log_tau.append(tau_s.copy())
                log_ank_p.append(q_p_cmd.copy())
                log_quat.append(np.asarray(q_wxyz, dtype=np.float32).copy())
                log_tilt.append(tilt)

                if realtime or viewer:
                    rem = 0.02 - (time.perf_counter() - t_loop)
                    if rem > 0.0:
                        time.sleep(rem)
        finally:
            if mj_viewer_ctx is not None:
                try:
                    mj_viewer_ctx.__exit__(None, None, None)
                except Exception:
                    pass
            try:
                self.teleop_source.stop()
            except Exception:
                pass
            if renderer is not None:
                try:
                    renderer.close()
                except Exception:
                    pass
            if render_mp4 is not None and rendered_frames:
                import subprocess

                mp4_p = Path(render_mp4)
                mp4_p.parent.mkdir(parents=True, exist_ok=True)
                fh, fw = rendered_frames[0].shape[:2]
                cmd = [
                    "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
                    "-s", f"{fw}x{fh}", "-pix_fmt", "rgb24", "-r", "50",
                    "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                    "-crf", "20", "-movflags", "+faststart", str(mp4_p),
                ]
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                assert proc.stdin is not None
                for fr in rendered_frames:
                    proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
                proc.stdin.close()
                proc.wait(timeout=30)
            if self.bridge is not None:
                self.bridge.stop()

        saved_dir: Optional[str] = None
        if self.out_dir is not None and log_t:
            import csv

            self.out_dir.mkdir(parents=True, exist_ok=True)
            jnames = np.asarray(self.fsm.contract.get("joint_names", [f"j{i}" for i in range(29)]), dtype=object)
            q_obs_arr = np.asarray(log_q_obs, dtype=np.float32)
            qd_obs_arr = np.asarray(log_qd_obs, dtype=np.float32)
            q_des_arr = np.asarray(log_q_des, dtype=np.float32)
            tau_arr = np.asarray(log_tau, dtype=np.float32)
            np.savez_compressed(
                self.out_dir / "hil_telemetry.npz",
                schema_version=np.asarray("xmimic_hil_v1", dtype=object),
                joint_names_29=jnames,
                t_s=np.asarray(log_t, dtype=np.float64),
                q_obs_29=q_obs_arr,
                qd_obs_29=qd_obs_arr,
                q_des_29=q_des_arr,
                tau_cmd_29=tau_arr,
                ankle_parallel_cmd_4=np.asarray(log_ank_p, dtype=np.float32),
                pelvis_quat_wxyz=np.asarray(log_quat, dtype=np.float32),
                tilt_deg=np.asarray(log_tilt, dtype=np.float32),
                policy_step_ms=np.asarray(step_ms_list, dtype=np.float32),
                ankle_us=np.asarray(ankle_us_list, dtype=np.float32),
            )
            with (self.out_dir / "hil_summary.csv").open("w", newline="", encoding="utf-8") as cf:
                cw = csv.writer(cf)
                cw.writerow(["t_s", "tilt_deg", "max_abs_tau_nm", "rms_track_err_rad", "policy_step_ms", "ankle_us"])
                for idx_r in range(len(log_t)):
                    trk = float(np.sqrt(np.mean((q_des_arr[idx_r] - q_obs_arr[idx_r]) ** 2)))
                    cw.writerow([
                        f"{log_t[idx_r]:.4f}",
                        f"{log_tilt[idx_r]:.3f}",
                        f"{float(np.max(np.abs(tau_arr[idx_r]))):.3f}",
                        f"{trk:.5f}",
                        f"{step_ms_list[idx_r]:.3f}" if idx_r < len(step_ms_list) else "",
                        f"{ankle_us_list[idx_r]:.2f}" if idx_r < len(ankle_us_list) else "",
                    ])
            saved_dir = str(self.out_dir)

        summary = HilRunSummary(
            hil_requested=self.hil_requested,
            hil_active_mode=self.hil_active_mode,
            hardware_detected=self.endpoint is not None,
            hardware_url=self.endpoint.url if self.endpoint else None,
            hardware_transport=self.endpoint.transport if self.endpoint else None,
            hardware_rtt_ms=self.endpoint.latency_ms if self.endpoint else None,
            hardware_motors_live=bool(hw_status and hw_status.motors_live),
            hardware_imu_live=bool(hw_status and hw_status.imu_live),
            hardware_battery_pct=hw_status.battery_pct if hw_status else None,
            policy_backend=getattr(self.backend, "active_backend", getattr(self.backend, "backend_name", type(self.backend).__name__)),
            ankle_backend=self.ankle_backend_name,
            teleop_source=self.teleop_source.health().source_name,
            control_mode=BFM_MODE_NAMES[self.fsm.active_mode],
            steps_50hz=len(log_t),
            sim_time_s=round(len(log_t) * 0.02, 2),
            estop_triggered=estop_tripped,
            fallback_state=fallback_state,
            avg_policy_step_ms=round(float(np.mean(step_ms_list)) if step_ms_list else 0.0, 3),
            avg_ankle_roundtrip_us=round(float(np.mean(ankle_us_list)) if ankle_us_list else 0.0, 2),
            max_tilt_deg=round(max_tilt, 2),
            max_torque_nm=round(max_tau, 2),
            out_dir=saved_dir,
            interp_500hz=self.interp_500hz,
            ankle_50nm_clamp_steps=int(ankle_50nm_clamp_steps),
            max_ankle_motor_nm=round(max_ankle_motor_nm, 2),
        )
        if saved_dir:
            (Path(saved_dir) / "hil_summary.json").write_text(
                json.dumps(asdict(summary), indent=2, ensure_ascii=False), encoding="utf-8"
            )
        return summary
