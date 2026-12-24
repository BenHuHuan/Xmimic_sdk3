#!/usr/bin/env python3
"""Strictly READ-ONLY ROS 2 telemetry inspector & timestamp-synchronized recorder for Tiangong 3.

SAFETY GUARANTEE:
  Creates ONLY ROS 2 subscribers (ZERO publishers, ZERO service clients, ZERO motor commands).
  Automatically records timestamp-synchronized telemetry on every run into:
    `output/telemetry/<YYYYMMDD_HHMMSS>_readonly_probe_<pid>/{synced_telemetry.npz,synced_summary.csv,meta.json}`

Usage:
  # 3-second read-only snapshot + auto-save 50 Hz synchronized flight log:
  python3 scripts/robot_telemetry_probe.py --duration 3.0

  # Continuous live dashboard + auto-save until Ctrl+C:
  python3 scripts/robot_telemetry_probe.py --watch --interval 0.5

  # Read-only print without saving files:
  python3 scripts/robot_telemetry_probe.py --duration 2.0 --no-record
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "sdk"
if SDK.is_dir() and str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from common.telemetry_recorder import RobotTelemetryRecorder  # noqa: E402


def format_report(snap: Dict[str, Any]) -> str:
    lines: List[str] = []
    lines.append(
        f"=== Tiangong 3 READ-ONLY Synchronized Telemetry "
        f"(distro={snap['ros_distro']}, domain={snap['ros_domain_id']}, "
        f"window={snap['elapsed_s']}s, synced_frames={snap['recorded_ticks']}, "
        f"discovered={snap['total_discovered_topics']} topics) ==="
    )

    lines.append("\n[1] Active Low-Level Topics, Rates & Hardware Timestamps:")
    if not snap["active_topics"]:
        lines.append("  (No active low-level messages received during window)")
    else:
        for tp, st in sorted(snap["active_topics"].items()):
            stamp_s = st["ros_stamp_ns"] * 1e-9 if st["ros_stamp_ns"] > 0 else 0.0
            lines.append(
                f"  {tp:30s} | {st['hz']:7.1f} Hz | n={st['count']:5d} | "
                f"age={st['age_ms']:6.1f} ms | ros_t={stamp_s:14.3f} | {st['qos']}"
            )

    if snap["node_states"]:
        lines.append("\n[2] Controller Node States:")
        for tp, st_val in sorted(snap["node_states"].items()):
            lines.append(f"  {tp}: state={st_val}")

    lines.append(
        f"\n[3] Motor States ({snap['motor_count']} motors reporting, errors={len(snap['motors_with_errors'])}):"
    )
    if snap["motors"]:
        lines.append(
            f"  {'ID':>3s}  {'Joint':17s} {'Group':10s} {'Pos(rad)':>9s} {'Pos(deg)':>8s} "
            f"{'Vel(r/s)':>9s} {'RPM':>8s} {'Curr(A)':>8s} {'Temp(C)':>7s} {'MOS(C)':>7s} {'Err':>4s}"
        )
        for m in snap["motors"]:
            mos_str = f"{m['mos_temp_c']:7.1f}" if math.isfinite(m["mos_temp_c"]) else "      -"
            lines.append(
                f"  {m['id']:3d}  {m['name']:17s} {m['group']:10s} "
                f"{m['pos_rad']:9.4f} {m['pos_deg']:8.2f} "
                f"{m['vel_rad_s']:9.4f} {m['rpm']:8.2f} "
                f"{m['current_a']:8.2f} {m['temp_c']:7.1f} {mos_str} {m['error']:4d}"
            )
    else:
        lines.append("  (No motor status messages received)")

    pa = snap.get("parallel_ankle")
    if pa:
        sp = pa["serial_pos_rad"]
        sd = pa["serial_pos_deg"]
        sv = pa["serial_vel_rad_s"]
        lines.append("\n[4] Parallel Ankle Kinematics (Raw Parallel -> Serial Pitch/Roll):")
        lines.append(
            f"  backend={pa['backend']} | raw_p(55,56,65,66)={pa['raw_parallel_rad']}\n"
            f"  Left  serial: pitch={sp[0]:+.4f} rad ({sd[0]:+.2f} deg, {sv[0]:+.3f} r/s), "
            f"roll={sp[1]:+.4f} rad ({sd[1]:+.2f} deg, {sv[1]:+.3f} r/s)\n"
            f"  Right serial: pitch={sp[2]:+.4f} rad ({sd[2]:+.2f} deg, {sv[2]:+.3f} r/s), "
            f"roll={sp[3]:+.4f} rad ({sd[3]:+.2f} deg, {sv[3]:+.3f} r/s)"
        )

    lines.append("\n[5] Multi-IMU & Global SLAM Odometry:")
    if snap["imu_status"]:
        im = snap["imu_status"]
        lines.append(
            f"  /imu/status (frame={im['frame_id']!r}, err={im['error']}): "
            f"quat(wxyz)={im['quat_wxyz']} (norm={im['quat_norm']}) | tilt={im['tilt_deg']} deg\n"
            f"    euler={im['euler_deg']} deg | gyro={im['ang_vel_rad_s']} rad/s | "
            f"acc={im['lin_acc_m_s2']} (|a|={im['acc_norm_m_s2']} m/s^2)"
        )
    if snap["livox_imu"]:
        lv = snap["livox_imu"]
        lines.append(
            f"  /livox/imu: gyro={lv['ang_vel_rad_s']} rad/s | acc={lv['lin_acc_g']} g (|a|={lv['acc_norm_g']})"
        )
    if snap["odometry"]:
        od = snap["odometry"]
        lines.append(
            f"  SLAM Odometry ({od['source']}): pos={od['pos_xyz']} m | "
            f"euler={od['euler_deg']} deg | vel={od['lin_vel_xyz']} m/s"
        )

    lines.append("\n[6] Power / E-Stop / Battery / Remote / System:")
    if snap["power_keys"]:
        pk = snap["power_keys"]
        lines.append(
            f"  PowerKeys: power_on={pk['is_power_on']} | estop={pk['is_estop']} | "
            f"remote_estop={pk['is_remote_estop']} | battery_unlock={pk['is_battery_unlock']} | "
            f"shutting_down={pk['is_shutting_down']} | work_time={pk['work_time']}s"
        )
    if snap["battery"]:
        b = snap["battery"]
        lines.append(
            f"  Battery: master={b['master_voltage_v']}V / {b['master_current_a']}A / "
            f"{b['master_power_pct']}% (PCB {b['master_pcb_temp_c']}C) | "
            f"little={b['little_voltage_v']}V ({b['little_power_pct']}%)"
        )
    if snap["power_board"]:
        pb = snap["power_board"]
        lines.append(
            f"  PowerBoard: bus={pb['bus_volt_v']}V | branch_v={pb['branch_volts_v']} | "
            f"branch_i={pb['branch_currs_a']} | MOS_temps={pb['mos_temps_c']} | sw={pb['sw_version']}"
        )
    if snap["sbus"]:
        lines.append(f"  SBUS: sticks={snap['sbus']['sticks']} | buttons={snap['sbus']['buttons']}")
    if snap["x86_temp_c"] is not None:
        lines.append(f"  x86 CPU temp: {snap['x86_temp_c']} C")
    if snap["alarms"]:
        lines.append(f"  Alarms ({len(snap['alarms'])}): {snap['alarms'][-3:]}")
    if snap["out_dir"]:
        lines.append(f"\n[Recorded Output] {snap['out_dir']} (synced_telemetry.npz + synced_summary.csv + meta.json)")

    return "\n".join(lines)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Strictly READ-ONLY ROS 2 telemetry inspector + timestamp-synchronized recorder + optional web UI."
    )
    parser.add_argument("--duration", type=float, default=None, help="Capture duration (s) in one-shot mode (default 3.0s; unlimited with --dashboard/--watch unless specified)")
    parser.add_argument("--rate-hz", type=float, default=50.0, help="Synchronized recording grid frequency (Hz)")
    parser.add_argument("--watch", action="store_true", help="Live refreshing plain-text terminal report until Ctrl+C")
    parser.add_argument("--tui", action="store_true", help="Launch interactive ANSI TrueColor Terminal TUI cockpit (local ROS 2)")
    parser.add_argument("--interval", type=float, default=0.5, help="Refresh interval (s) in --watch mode")
    parser.add_argument("--dashboard", action="store_true", help="Launch optional read-only web frontend (HTTP + SSE live charts)")
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Web dashboard bind host (default 0.0.0.0)")
    parser.add_argument("--port", type=int, default=8766, help="Web dashboard TCP port (default 8766)")
    parser.add_argument("--out-dir", type=Path, default=None, help="Output directory for synchronized telemetry")
    parser.add_argument("--no-record", action="store_true", help="Disable saving synced npz/csv/meta files")
    parser.add_argument("--chunk-frames", type=int, default=250, help="Flush crash-safe NPZ chunk every N ticks (default 250 = 5s @ 50Hz; 0 disables chunking)")
    parser.add_argument("--sidecar-port", type=int, default=9770, help="UDP port for zero-overhead control+PICO sidecar frames (default 9770; 0 disables)")
    parser.add_argument("--sidecar-host", type=str, default="0.0.0.0", help="UDP bind host for control+PICO sidecar (default 0.0.0.0)")
    parser.add_argument("--replay", type=Path, default=None, help="Offline replay mode: serve a saved telemetry run dir in the Web UI (zero ROS 2 required)")
    parser.add_argument("--json", action="store_true", help="Print JSON summary instead of formatted table")
    args = parser.parse_args()

    # Offline Web Replay mode (zero ROS 2 required; auto-recovers crashed chunks/)
    if args.replay is not None:
        from common.telemetry_dashboard import OfflineReplayRecorder, TelemetryDashboardServer
        replay_rec = OfflineReplayRecorder(args.replay)
        dash = TelemetryDashboardServer(replay_rec, host=args.host, port=args.port, stream_hz=2.0)
        url = dash.start()
        print(
            f"[Telemetry Replay UI] Serving {replay_rec.out_dir} ({replay_rec.total_frames} frames, "
            f"{replay_rec.duration_s:.1f}s) -> {url}  (Ctrl+C to stop)",
            flush=True,
        )
        try:
            while True:
                time.sleep(0.5)
        except KeyboardInterrupt:
            pass
        finally:
            dash.stop()
        return 0

    import threading
    import rclpy
    from rclpy.executors import SingleThreadedExecutor
    from rclpy.node import Node

    rclpy.init()
    node = Node("xmimic_readonly_telemetry_probe")
    executor = SingleThreadedExecutor()
    executor.add_node(node)
    spin_stop = threading.Event()

    def _spin_worker() -> None:
        while not spin_stop.is_set() and rclpy.ok():
            try:
                executor.spin_once(timeout_sec=0.01)
            except Exception:
                break

    spin_thread = threading.Thread(target=_spin_worker, name="xmimic-ros-spin", daemon=True)
    spin_thread.start()

    recorder = None
    dashboard = None
    sidecar_rx = None
    try:
        # Wait 0.8s for full DDS endpoint discovery before attaching QoS-matched subscribers
        time.sleep(0.8)

        if int(args.sidecar_port) > 0:
            from common.telemetry_sidecar import TelemetrySidecarRX
            sidecar_rx = TelemetrySidecarRX(host=args.sidecar_host, port=int(args.sidecar_port))
            bound_port = sidecar_rx.start()
            print(f"[Telemetry] Sidecar RX listening on UDP {args.sidecar_host}:{bound_port} (tick-locked alignment)", flush=True)

        recorder = RobotTelemetryRecorder(
            node,
            out_dir=args.out_dir,
            enable_recording=not args.no_record,
            enable_dashboard=bool(args.dashboard or args.tui),
            chunk_frames=int(args.chunk_frames),
            mode="readonly_probe",
        )
        if args.dashboard:
            from common.telemetry_dashboard import TelemetryDashboardServer

            dashboard = TelemetryDashboardServer(recorder, host=args.host, port=args.port, stream_hz=12.0)
            url = dashboard.start()
            print(f"[Telemetry Web UI] Open in browser: {url}  (READ-ONLY, Ctrl+C to stop)", flush=True)

        dt = 1.0 / max(1.0, float(args.rate_hz))
        if args.tui:
            from common.telemetry_tui import run_tui_loop

            tick_stop = threading.Event()

            def _tick_worker() -> None:
                nt = time.monotonic()
                last_sc_t = -1e9
                sc_holdoff_s = max(0.15, 4.0 * dt)
                while not tick_stop.is_set() and rclpy.ok():
                    sc = sidecar_rx.wait_next(timeout_s=dt) if sidecar_rx is not None else None
                    now_t = time.monotonic()
                    if sc is not None:
                        recorder.record_sync_tick(sidecar=sc)
                        last_sc_t = now_t
                        nt = now_t + dt
                        continue
                    if (now_t - last_sc_t) >= sc_holdoff_s and now_t >= nt:
                        recorder.record_sync_tick(fsm_state_name="READ_ONLY", fsm_state_id=-1, sidecar=None)
                        nt += dt
                        if nt < now_t - dt:
                            nt = now_t + dt
                    if sidecar_rx is None:
                        time.sleep(min(0.01, max(0.001, nt - time.monotonic())))

            tick_thread = threading.Thread(target=_tick_worker, name="xmimic-tui-tick", daemon=True)
            tick_thread.start()
            try:
                def _local_provider():
                    return (
                        recorder.snapshot_summary(),
                        recorder.get_recent_history(250),
                        {"connected": True, "source": "local ROS 2", "hz": 5.0, "kbps": 0.0, "err": ""},
                    )
                run_tui_loop(_local_provider, refresh_hz=5.0, initial_tab=1, once=False)
            finally:
                tick_stop.set()
                tick_thread.join(timeout=1.0)
        else:
            next_tick = time.monotonic()
            last_sidecar_t = -1e9
            sidecar_holdoff_s = max(0.15, 4.0 * dt)
            last_print = 0.0
            continuous = bool(
                args.watch
                or (args.dashboard and args.duration is None)
                or (args.duration is not None and float(args.duration) <= 0.0)
            )
            dur = float(args.duration) if args.duration is not None else 3.0
            t_end = time.monotonic() + max(0.5, dur)

            while rclpy.ok():
                # Tick-lock to 50 Hz control sidecar when active (<0.5ms sensor/command alignment);
                # suppress standalone timer while controller sidecar is alive (prevents duplicate
                # rows on minor jitter) and fall back to 50 Hz READ_ONLY only if sidecar stops.
                sc = sidecar_rx.wait_next(timeout_s=min(0.02, max(0.002, dt))) if sidecar_rx is not None else None
                now = time.monotonic()
                if sc is not None:
                    recorder.record_sync_tick(sidecar=sc)
                    last_sidecar_t = now
                    next_tick = now + dt
                elif (now - last_sidecar_t) >= sidecar_holdoff_s and now >= next_tick:
                    recorder.record_sync_tick(
                        fsm_state_name="READ_ONLY",
                        fsm_state_id=-1,
                        sidecar=None,
                    )
                    next_tick += dt
                    if next_tick < now - dt:
                        next_tick = now + dt

                if args.watch and now - last_print >= args.interval:
                    snap = recorder.snapshot_summary()
                    if args.json:
                        print(json.dumps(snap, ensure_ascii=False), flush=True)
                    else:
                        sys.stdout.write("\033[2J\033[H" + format_report(snap) + "\n")
                        sys.stdout.flush()
                    last_print = now

                if not continuous and now >= t_end:
                    break
                if sidecar_rx is None:
                    sleep_s = min(0.01, max(0.001, next_tick - time.monotonic()))
                    time.sleep(sleep_s)
    except KeyboardInterrupt:
        pass
    finally:
        # Ignore follow-up SIGINT while flushing synced_telemetry.npz / meta.json to disk
        import signal
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        spin_stop.set()
        if sidecar_rx is not None:
            sidecar_rx.stop()
        if dashboard is not None:
            dashboard.stop()
        saved = recorder.stop() if recorder is not None else None
        if recorder is not None and not args.watch and not args.tui:
            snap = recorder.snapshot_summary()
            if saved is not None:
                snap["out_dir"] = str(saved)
            if args.json:
                print(json.dumps(snap, indent=2, ensure_ascii=False))
            else:
                print(format_report(snap))
        spin_thread.join(timeout=1.0)
        try:
            executor.shutdown(timeout_sec=0.5)
        except Exception:
            pass
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
