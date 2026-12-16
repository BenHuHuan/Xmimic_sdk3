#!/usr/bin/env python3
"""Auto-HIL Real-Telemetry-Backed ScaleBFM Teleop Simulator for Tiangong 3.

Automatically detects a connected real robot motherboard (wired 192.168.41.1 /
Thor 192.168.41.2) or Wi-Fi edge board (e.g. 172.20.10.14) and runs our exact
real-robot `FSMStateScaleBFM` teleop + parallel-ankle stack backed by live
read-only hardware telemetry (ZERO motor commands sent to real hardware).

Usage:
  # Auto-detect real board (wired or Wi-Fi) -> HIL sim (or offline MuJoCo fallback):
  python3 scripts/scalebfm_hil_sim.py --viewer

  # Headless 5-second HIL verification + save 50 Hz flight log:
  python3 scripts/scalebfm_hil_sim.py --hil auto --seconds 5 --out-dir output/hil_test

  # Shadow mode with live PICO teleop + real ONNX policy:
  python3 scripts/scalebfm_hil_sim.py --hil shadow --teleop pico --onnx /path/to/policy.onnx --viewer
"""

from __future__ import annotations

import argparse
import datetime
import json
import sys
from dataclasses import asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from policy.scalebfm.hil_simulator import ScaleBfmHilSimulator  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Real-Telemetry-Backed ScaleBFM Teleop HIL Simulator (100% READ-ONLY on real robot)."
    )
    parser.add_argument(
        "--hil",
        choices=("auto", "hybrid", "shadow", "off"),
        default="auto",
        help="HIL mode: auto (default: auto-detect wired/Wi-Fi robot board), hybrid (real-init + closed-loop MuJoCo), shadow (real-sensor twin), off (pure offline MuJoCo)",
    )
    parser.add_argument("--hil-url", type=str, default=None, help="Explicit telemetry URL (e.g. http://192.168.41.1:8766 or http://172.20.10.14:8766)")
    parser.add_argument("--teleop", choices=("auto", "pico", "file", "standing"), default="auto", help="Teleop reference source")
    parser.add_argument("--motion-npz", type=Path, default=None, help="Motion .npz file when --teleop file")
    parser.add_argument("--onnx", type=Path, default=None, help="ScaleBFM ONNX policy path (default sdk/policy/scalebfm/policy.onnx)")
    parser.add_argument("--engine", type=Path, default=None, help="ScaleBFM TensorRT .engine path")
    parser.add_argument("--mode", type=int, default=None, choices=range(8), help="ScaleBFM control mode 0..7 (default from config: 7=WholeBody-14)")
    parser.add_argument("--max-run-tilt", type=float, default=None, help="Override FSM max_run_tilt_deg (e.g. 75 for deep kneeling)")
    parser.add_argument("--ankle-backend", choices=("auto", "cpp", "python"), default="auto", help="Parallel ankle solver backend")
    parser.add_argument("--no-interp-500hz", action="store_true", help="Disable 500 Hz linear target interpolation (use raw 50 Hz ZOH steps)")
    parser.add_argument("--seconds", type=float, default=5.0, help="Simulation duration in seconds (default 5.0; ignored until viewer closes if --seconds 0)")
    parser.add_argument("--viewer", action="store_true", help="Open interactive 3D MuJoCo viewer")
    parser.add_argument("--render-mp4", type=Path, default=None, help="Record 50 Hz offscreen MuJoCo MP4 video")
    parser.add_argument("--realtime", action="store_true", help="Pace simulation at 1x real time")
    parser.add_argument("--out-dir", type=Path, default=None, help="Directory to save 50 Hz HIL telemetry (.npz + .csv + .json); defaults to output/<timestamp>_scalebfm_hil")
    parser.add_argument("--no-record", action="store_true", help="Disable default 50 Hz telemetry recording to output/")
    parser.add_argument("--json", action="store_true", help="Print JSON summary on exit")
    args = parser.parse_args()

    seconds = 3600.0 if (args.viewer and args.seconds <= 0) else max(0.2, float(args.seconds))
    out_dir = None if args.no_record else (args.out_dir or (ROOT / "output" / (datetime.datetime.now().strftime("%Y%m%d_%H%M%S") + "_scalebfm_hil")))

    sim = ScaleBfmHilSimulator(
        sdk_root=SDK,
        hil_mode=args.hil,
        hil_url=args.hil_url,
        teleop_kind=args.teleop,
        motion_npz=args.motion_npz,
        onnx_path=args.onnx,
        engine_path=args.engine,
        control_mode=args.mode,
        max_run_tilt_deg=args.max_run_tilt,
        ankle_backend=args.ankle_backend,
        interp_500hz=not args.no_interp_500hz,
        out_dir=out_dir,
    )
    summary = sim.run(
        seconds=seconds,
        viewer=args.viewer,
        realtime=args.realtime,
        render_mp4=args.render_mp4,
        verbose=not args.json,
    )
    if args.json:
        print(json.dumps(asdict(summary), indent=2, ensure_ascii=False))
    else:
        print("\n=== ScaleBFM HIL Simulation Summary ===")
        for k, v in asdict(summary).items():
            print(f"  {k:24s}: {v}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
