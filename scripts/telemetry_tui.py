#!/usr/bin/env python3
"""Standalone zero-dependency Terminal TUI Telemetry Viewer for Tiangong 3 (Xmimic_sdk3).

Connects wirelessly (Wi-Fi/hotspot) or over Ethernet to any running
`TelemetryDashboardServer` (HTTP + Delta SSE) — ZERO ROS 2 or third-party pip deps required!

Usage:
  # Auto-probe local/hotspot/Ethernet robot endpoints (172.20.10.14 -> 192.168.41.1 -> 127.0.0.1):
  python3 scripts/telemetry_tui.py

  # Connect directly to robot wireless IP:
  python3 scripts/telemetry_tui.py --url http://172.20.10.14:8766 --hz 5

  # Single-frame ANSI snapshot (great for quick checks / scripts):
  python3 scripts/telemetry_tui.py --url http://192.168.41.1:8766 --once --tab 1
"""

from __future__ import annotations

import argparse
import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "sdk"
if SDK.is_dir() and str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from common.telemetry_dataset import load_telemetry_run  # noqa: E402
from common.telemetry_tui import RemoteTelemetryClient, run_tui_loop  # noqa: E402

DEFAULT_CANDIDATES = (
    "http://127.0.0.1:8766",
    "http://172.20.10.14:8766",
    "http://192.168.41.1:8766",
)


def _auto_detect_url() -> str:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    for url in DEFAULT_CANDIDATES:
        try:
            with opener.open(f"{url}/api/snapshot", timeout=0.8) as r:
                if r.status == 200:
                    return url
        except Exception:
            continue
    return DEFAULT_CANDIDATES[1]


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Zero-dependency ANSI TrueColor Terminal Telemetry Cockpit for Tiangong 3 (READ-ONLY)."
    )
    parser.add_argument(
        "--url",
        type=str,
        default=None,
        help="Telemetry server URL (e.g. http://172.20.10.14:8766 or http://192.168.41.1:8766). Auto-detected if omitted.",
    )
    parser.add_argument(
        "--replay",
        type=Path,
        default=None,
        help="Offline research log directory or .npz file (`synced_telemetry.npz` / `hil_telemetry.npz`) to inspect in TUI",
    )
    parser.add_argument(
        "--metrics",
        type=Path,
        default=None,
        help="Compute and print research-grade quantitative JSON metrics from a saved telemetry run directory or .npz file",
    )
    parser.add_argument("--hz", type=float, default=5.0, help="SSE refresh rate in Hz (default 5.0)")
    parser.add_argument("--tab", type=int, default=1, choices=(1, 2, 3, 4), help="Initial view tab (1=Cockpit, 2=Motors, 3=Sync, 4=Power)")
    parser.add_argument("--once", action="store_true", help="Fetch one snapshot, print one TUI frame, and exit")
    parser.add_argument("--width", type=int, default=None, help="Override terminal width (cols)")
    parser.add_argument("--height", type=int, default=None, help="Override terminal height (rows)")
    args = parser.parse_args()

    if args.metrics is not None:
        ds = load_telemetry_run(args.metrics)
        print(json.dumps(ds.research_metrics(), indent=2, ensure_ascii=False))
        return 0

    if args.replay is not None:
        ds = load_telemetry_run(args.replay)
        state = ds.to_tui_state()
        return run_tui_loop(
            lambda: state,
            refresh_hz=args.hz,
            initial_tab=args.tab,
            once=args.once,
            width=args.width,
            height=args.height,
        )

    url = args.url or _auto_detect_url()
    client = RemoteTelemetryClient(url, stream_hz=args.hz)

    if args.once:
        try:
            client.fetch_snapshot_once(timeout=4.0)
        except Exception as exc:
            print(f"[telemetry_tui] Failed to connect to {url}: {exc}", file=sys.stderr)
            return 1
        return run_tui_loop(
            client.state,
            refresh_hz=args.hz,
            initial_tab=args.tab,
            once=True,
            width=args.width,
            height=args.height,
        )

    client.start()
    try:
        return run_tui_loop(
            client.state,
            refresh_hz=args.hz,
            initial_tab=args.tab,
            once=False,
            width=args.width,
            height=args.height,
        )
    finally:
        client.stop()


if __name__ == "__main__":
    raise SystemExit(main())
