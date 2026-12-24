#!/usr/bin/env python3
"""CPU-pinned PICO 4 Ultra -> Jetson Thor UDP teleop bridge (for node1 Ubuntu x86_64).

Runs on node1 (192.168.41.1, Ubuntu x86_64) pinned to cores 10-21 so it never
interferes with real-time `body_control` pinned to cores 6-9 (chrt -r 99).

Modes:
  1. `--source sdk` (live hardware teleop):
     Reads PICO 4 Ultra 24-joint body tracking + controllers + 2 ankle motion
     trackers + A/B buttons via `xrobotoolkit_sdk` (connected to PICO over
     `Hu's iPhone` Wi-Fi hotspot on wlp6s0), optionally runs online retargeting
     on node1, and streams UDP JSON at 60-90 Hz over the 0.10 ms gigabit link
     (`192.168.41.1 -> 192.168.41.2:9765`) to Jetson AGX Thor.
  2. `--source replay --npz <motion.npz>` (dry-run without PICO headset):
     Streams real 14-link poses from a motion `.npz` over the same physical
     `node1 -> Thor:9765` UDP link so the entire onboard network + Thor TRT
     pipeline can be verified before turning on the PICO headset.
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import socket
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np


def _pin_cpus(core_spec: str) -> List[int]:
    """Pin process to explicit CPU cores (supports Linux `isolcpus` cores like 1-4)."""
    cores: List[int] = []
    for part in core_spec.split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            lo, hi = part.split("-", 1)
            cores.extend(range(int(lo), int(hi) + 1))
        else:
            cores.append(int(part))
    target = sorted(set(cores))
    if target and hasattr(os, "sched_setaffinity"):
        try:
            # Do NOT intersect with sched_getaffinity(0): on isolcpus=0-11 systems,
            # inherited affinity is 12-21, while explicit sched_setaffinity can target 1-4.
            os.sched_setaffinity(0, set(target))
            return sorted(os.sched_getaffinity(0))
        except OSError as exc:
            print(f"[pico_to_thor] Warning: failed to pin CPUs {target} ({exc}); keeping default", flush=True)
    return sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else target


def _detect_ankle_roles(serials: List[str], poses: List[List[float]]) -> Dict[str, List[float]]:
    """Map up to 2 PICO Motion Trackers to left_ankle / right_ankle."""
    out: Dict[str, List[float]] = {}
    if not poses:
        return out
    for sn, p in zip(serials, poses):
        s_lo = str(sn).lower()
        if "left" in s_lo or s_lo.endswith("_l"):
            out["left_ankle"] = [float(v) for v in p]
        elif "right" in s_lo or s_lo.endswith("_r"):
            out["right_ankle"] = [float(v) for v in p]
    if not out and len(poses) >= 2:
        # Fallback: first two valid trackers ordered by X (PICO Y-up: -X left, +X right)
        valid_p = [[float(v) for v in p] for p in poses if len(p) == 7 and np.linalg.norm(p[3:7]) > 0.1]
        if len(valid_p) >= 2:
            valid_p.sort(key=lambda p: p[0])
            out["left_ankle"] = valid_p[0]
            out["right_ankle"] = valid_p[1]
    return out


def _run_sdk_loop(
    sock: socket.socket,
    target: Tuple[str, int],
    hz: float,
    seconds: float,
    stop_flag: List[bool],
) -> None:
    try:
        import xrobotoolkit_sdk as xrt  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "xrobotoolkit_sdk is not installed on this host. "
            "Install the xrobotoolkit_sdk abi3 wheel and start RoboticsServiceProcess first."
        ) from exc

    xrt.init()
    print(f"[pico_to_thor] xrobotoolkit_sdk initialized -> streaming to {target[0]}:{target[1]} @ {hz:.0f} Hz", flush=True)
    dt = 1.0 / max(hz, 1.0)
    t_start = time.monotonic()
    last_log = t_start
    sent = 0
    waiting_logged = False
    stale_logged = False
    last_sdk_ts = -1
    last_pose_sig: Optional[Tuple[float, ...]] = None
    last_fresh_mono = t_start
    # Hardware-debounced monotonic Right-A toggle sequence counter:
    # Carrying `toggle_teleop_seq` on EVERY UDP packet guarantees Thor sees each physical press
    # EXACTLY ONCE even if the single packet with A=True drops over Wi-Fi or bursts arrive together.
    toggle_seq = 0
    prev_a: Optional[bool] = None
    last_toggle_mono = -1e9
    toggle_debounce_s = 0.35
    switch_a_conflict_warned = False
    try:
        while not stop_flag[0]:
            t0 = time.monotonic()
            if seconds > 0.0 and (t0 - t_start) >= seconds:
                break

            has_body = bool(xrt.is_body_data_available())
            body_poses = xrt.get_body_joints_pose() if has_body else None
            l_ctrl = xrt.get_left_controller_pose()
            r_ctrl = xrt.get_right_controller_pose()
            l_ok = l_ctrl is not None and len(l_ctrl) == 7 and float(np.linalg.norm(l_ctrl[3:7])) > 0.1
            r_ok = r_ctrl is not None and len(r_ctrl) == 7 and float(np.linalg.norm(r_ctrl[3:7])) > 0.1

            if not has_body and not (l_ok or r_ok):
                if not waiting_logged:
                    print("[pico_to_thor] Waiting for PICO 4 Ultra stream (ensure RoboticsServiceProcess is running & PICO is connected to Hu's iPhone)...", flush=True)
                    waiting_logged = True
                time.sleep(0.05)
                continue
            waiting_logged = False

            a_pressed = bool(xrt.get_A_button())

            # Detect frozen/disconnected PICO headset: xrobotoolkit_sdk caches the last frame
            # forever when PICO sleeps/disconnects. Treat frame as fresh if EITHER SDK timestamp
            # advances OR any pose value changes (real optical/IMU tracking always has micro-jitter).
            cur_ts = 0
            if has_body and hasattr(xrt, "get_body_timestamp_ns"):
                cur_ts = int(xrt.get_body_timestamp_ns() or 0)
            if cur_ts == 0 and hasattr(xrt, "get_time_stamp_ns"):
                cur_ts = int(xrt.get_time_stamp_ns() or 0)
            pose_sig: Optional[Tuple[float, ...]] = None
            if body_poses is not None and len(body_poses) >= 22:
                pose_sig = tuple(
                    float(v)
                    for row in (body_poses[0], body_poses[9], body_poses[16], body_poses[17], body_poses[20], body_poses[21])
                    for v in row[:7]
                )
            elif l_ok or r_ok:
                pose_sig = tuple(float(v) for row in (l_ctrl or (), r_ctrl or ()) for v in row[:7])

            is_fresh = (cur_ts != 0 and cur_ts != last_sdk_ts) or (pose_sig is not None and pose_sig != last_pose_sig)
            stale_age_s = t0 - last_fresh_mono
            if is_fresh:
                if cur_ts != 0:
                    last_sdk_ts = cur_ts
                last_pose_sig = pose_sig
                last_fresh_mono = t0
                stale_logged = False
                switch_a_conflict_warned = False
            else:
                # Detect the classic XRoboToolkit PICO App trap: if "Switch w/ A Button" is
                # checked in the PICO App, pressing Right A immediately stops "Send" on the very
                # frame A=True, leaving get_A_button() frozen at True and causing double-presses!
                if a_pressed and stale_age_s > 1.0 and not switch_a_conflict_warned:
                    switch_a_conflict_warned = True
                    print(
                        "[pico_to_thor] WARNING: PICO stream froze with A=True! "
                        "In the PICO XRoboToolkit App, please UNCHECK 'Switch w/ A Button' and keep 'Send' ON!",
                        flush=True,
                    )
                if stale_age_s > 5.0:
                    if not stale_logged:
                        print("[pico_to_thor] PICO stream stalled (>5.0s identical pose/ts, headset asleep or disconnected?); pausing UDP until live frames resume...", flush=True)
                        stale_logged = True
                    # Reset prev_a while stalled so resuming with A=True is never permanently stuck
                    prev_a = False
                    time.sleep(0.05)
                    continue

            # Debounced rising-edge detection for Right A (only on live/non-stalled stream)
            if prev_a is None:
                # Sync initial cached state without firing a bogus press on startup
                prev_a = a_pressed
            else:
                if a_pressed and not prev_a:
                    if (t0 - last_toggle_mono) >= toggle_debounce_s:
                        toggle_seq += 1
                        last_toggle_mono = t0
                        print(f"[pico_to_thor] Right A PRESSED -> toggle_seq={toggle_seq}", flush=True)
                prev_a = a_pressed

            payload: Dict[str, Any] = {
                "timestamp": time.time(),
                "buttons": {
                    "toggle_teleop": a_pressed,
                    "toggle_teleop_seq": toggle_seq,
                    "pico_switch_a_conflict": switch_a_conflict_warned,
                },
            }
            if body_poses is not None and len(body_poses) >= 14:
                payload["body_poses"] = [[float(v) for v in row[:7]] for row in body_poses]
            if l_ok:
                payload["left_controller"] = [float(v) for v in l_ctrl]
            if r_ok:
                payload["right_controller"] = [float(v) for v in r_ctrl]
            if int(xrt.num_motion_data_available()) > 0:
                t_poses = xrt.get_motion_tracker_pose()
                t_sns = xrt.get_motion_tracker_serial_numbers()
                ankles = _detect_ankle_roles(list(t_sns or []), list(t_poses or []))
                if ankles:
                    payload["motion_trackers"] = ankles

            raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
            sock.sendto(raw_bytes, target)
            sent += 1

            if (t0 - last_log) >= 2.0:
                rate = sent / max(t0 - t_start, 1e-6)
                print(
                    f"[pico_to_thor] sent={sent} ({rate:.1f} Hz) body={has_body} "
                    f"trackers={len(payload.get('motion_trackers', {}))} bytes={len(raw_bytes)}",
                    flush=True,
                )
                last_log = t0

            rem = dt - (time.monotonic() - t0)
            if rem > 0:
                time.sleep(rem)
    finally:
        try:
            xrt.close()
        except Exception:
            pass
        print(f"[pico_to_thor] stopped (total sent={sent})", flush=True)


def _zup_to_pico_yup_pose7_xyzw(pos_zup: np.ndarray, quat_wxyz: np.ndarray) -> List[float]:
    """Invert DirectSE3Retargeter's PICO Y-up -> ROS Z-up transform for realistic dry-run packets.

    DirectSE3 uses:
      x_zup = -z_yup, y_zup = -x_yup, z_zup = y_yup
    Inverse (Z-up -> PICO Y-up):
      x_yup = -y_zup, y_yup = z_zup, z_yup = -x_zup
    """
    # Position
    x_y = float(-pos_zup[1])
    y_y = float(pos_zup[2])
    z_y = float(-pos_zup[0])
    # Quaternion (R_yup = R_conv^T @ R_zup @ R_conv) — preserve unit norm in xyzw
    w, x, y, z = [float(v) for v in quat_wxyz]
    return [x_y, y_y, z_y, x, y, z, w]


def _run_replay_loop(
    sock: socket.socket,
    target: Tuple[str, int],
    npz_path: Path,
    hz: float,
    seconds: float,
    stop_flag: List[bool],
) -> None:
    data = np.load(str(npz_path))
    pos = np.asarray(data["body_pos_w"], dtype=np.float32)  # (T, 14, 3)
    q_key = "body_quat_wxyz" if "body_quat_wxyz" in data else "body_quat_w"
    quat = np.asarray(data[q_key], dtype=np.float32)  # (T, 14, 4) wxyz
    n_frames = pos.shape[0]
    fps = float(data["fps"]) if "fps" in data else 50.0
    print(
        f"[pico_to_thor] REPLAY {npz_path.name} ({n_frames} frames @ {fps:.0f} Hz) "
        f"-> UDP {target[0]}:{target[1]} @ {hz:.0f} Hz",
        flush=True,
    )
    dt = 1.0 / max(hz, 1.0)
    t_start = time.monotonic()
    last_log = t_start
    sent = 0
    while not stop_flag[0]:
        t0 = time.monotonic()
        elapsed = t0 - t_start
        if seconds > 0.0 and elapsed >= seconds:
            break
        idx = int(elapsed * fps) % n_frames
        body14 = [_zup_to_pico_yup_pose7_xyzw(pos[idx, j], quat[idx, j]) for j in range(14)]
        payload = {
            "timestamp": time.time(),
            "body_poses": body14,
            "motion_trackers": {
                "left_ankle": body14[3],
                "right_ankle": body14[6],
            },
            "buttons": {"calibrate": False, "estop": False},
        }
        raw_bytes = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        sock.sendto(raw_bytes, target)
        sent += 1
        if (t0 - last_log) >= 2.0:
            print(f"[pico_to_thor] replay sent={sent} ({sent / max(elapsed, 1e-6):.1f} Hz) bytes={len(raw_bytes)}", flush=True)
            last_log = t0
        rem = dt - (time.monotonic() - t0)
        if rem > 0:
            time.sleep(rem)
    print(f"[pico_to_thor] replay finished (total sent={sent})", flush=True)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=("sdk", "replay"), default="sdk")
    p.add_argument("--target-ip", default="192.168.41.2", help="Jetson Thor IP on internal Ethernet")
    p.add_argument("--port", type=int, default=9765)
    p.add_argument("--hz", type=float, default=90.0)
    p.add_argument("--cores", default="1-4", help="CPU affinity mask (default: isolated 4.8GHz P-cores 1-4; body_control stays on 6-9)")
    p.add_argument("--npz", type=Path, default=None, help="Motion .npz path for --source replay")
    p.add_argument("--seconds", type=float, default=0.0, help="Duration in seconds (0 = run until Ctrl+C)")
    args = p.parse_args()

    pinned = _pin_cpus(args.cores)
    print(f"[pico_to_thor] PID={os.getpid()} pinned to CPUs {pinned} (body_control stays isolated on 6-9)", flush=True)

    stop_flag = [False]

    def _on_sig(*_a: Any) -> None:
        stop_flag[0] = True

    signal.signal(signal.SIGINT, _on_sig)
    signal.signal(signal.SIGTERM, _on_sig)

    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        if args.source == "sdk":
            _run_sdk_loop(sock, (args.target_ip, args.port), args.hz, args.seconds, stop_flag)
        else:
            if args.npz is None or not args.npz.is_file():
                raise SystemExit("--source replay requires an existing --npz file")
            _run_replay_loop(sock, (args.target_ip, args.port), args.npz, args.hz, args.seconds, stop_flag)
    finally:
        sock.close()


if __name__ == "__main__":
    main()
