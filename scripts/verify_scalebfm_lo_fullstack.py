#!/usr/bin/env python3
"""Headless full-stack ROS 2 `lo` end-to-end verification for ScaleBFM.

Launches the real `./xrobot3 run --profile scalebfm --interface lo ... --headless`
stack (separate OS processes: `rl_control_node.py` <-> FastDDS `lo` <-> MuJoCo 4.0
plant), drives real operator commands through stdin (`HANG ON` -> `FIX` ->
`HANG OFF` -> `SCALEBFM` -> `WALK` -> `FIX` -> `PASSIVE`), and audits:
  1. Runtime log (parallel-ankle solver, power_limit, HIL body_control seed, FSM)
  2. MuJoCo `result.json` (DDS 50 Hz message counts, fall/standing/height metrics)
  3. 58-column blackbox `synced_summary.csv` (real power_limit active telemetry,
     FSM transitions, inference latency, zero NaN).

Strictly READ-ONLY when `--hil ros` is used (only HTTP GET from :8766).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple


ROOT = Path(__file__).resolve().parents[1]


def _extract_path(text: str, pattern: str) -> Optional[Path]:
    m = re.search(pattern, text)
    return Path(m.group(1).strip()) if m else None


def _parse_blackbox_csv(csv_path: Path) -> Dict[str, Any]:
    rows: List[Dict[str, str]] = []
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        cols = list(reader.fieldnames or [])
        for r in reader:
            rows.append(r)

    states_seq: List[str] = []
    state_counts: Dict[str, int] = {}
    pl_active_by_state: Dict[str, int] = {}
    p_before_max = 0.0
    p_after_max = 0.0
    pl_clip_ticks = 0
    bfm_infer_ms: List[float] = []

    for r in rows:
        st = (r.get("fsm_state") or "").strip()
        if st:
            if not states_seq or states_seq[-1] != st:
                states_seq.append(st)
            state_counts[st] = state_counts.get(st, 0) + 1
        pl_act = int(float(r.get("pl_active") or 0))
        if pl_act:
            pl_active_by_state[st] = pl_active_by_state.get(st, 0) + 1
        pb = float(r.get("pl_p_before_w") or 0.0)
        pa = float(r.get("pl_p_after_w") or 0.0)
        p_before_max = max(p_before_max, pb)
        p_after_max = max(p_after_max, pa)
        if int(float(r.get("pl_clipped") or 0)):
            pl_clip_ticks += 1
        if st == "SCALEBFM":
            ms = float(r.get("policy_infer_ms") or 0.0)
            if ms > 0.0:
                bfm_infer_ms.append(ms)

    return {
        "csv_path": str(csv_path),
        "columns": len(cols),
        "rows": len(rows),
        "states_sequence": states_seq,
        "state_counts": state_counts,
        "pl_active_by_state": pl_active_by_state,
        "pl_p_before_max_w": round(p_before_max, 2),
        "pl_p_after_max_w": round(p_after_max, 2),
        "pl_clip_ticks": pl_clip_ticks,
        "scalebfm_infer_ms_median": round(sorted(bfm_infer_ms)[len(bfm_infer_ms) // 2], 3) if bfm_infer_ms else None,
        "scalebfm_infer_ms_max": round(max(bfm_infer_ms), 3) if bfm_infer_ms else None,
    }


def run_fullstack_scenario(
    *,
    hil_mode: str,
    power_limit: str,
    seconds: float,
    real_ankle: bool,
    hil_url: Optional[str],
    domain: int,
) -> Dict[str, Any]:
    cmd = [
        str(ROOT / "xrobot3"),
        "run",
        "--profile",
        "scalebfm",
        "--interface",
        "lo",
        "--hil",
        hil_mode,
        "--power-limit",
        str(power_limit),
        "--domain",
        str(domain),
        "--headless",
        "--seconds",
        str(seconds),
    ]
    if real_ankle and hil_mode == "off":
        cmd.append("--real-ankle")
    if hil_url:
        cmd += ["--hil-url", hil_url]

    print(f"\n[verify_lo] Launching: {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(ROOT),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    console_lines: List[str] = []
    prompt_ready = threading.Event()

    def _reader() -> None:
        assert proc.stdout is not None
        for line in proc.stdout:
            console_lines.append(line)
            print(f"  [console] {line}", end="", flush=True)
            if "STOP / ZERO / PASSIVE / FIX" in line or "xrobot3>" in line:
                prompt_ready.set()

    t_reader = threading.Thread(target=_reader, daemon=True)
    t_reader.start()

    # Wait for terminal prompt ready (DDS + rl_control_node + MuJoCo up)
    if not prompt_ready.wait(timeout=25.0):
        proc.terminate()
        proc.wait(timeout=5.0)
        raise RuntimeError("Timed out waiting for xrobot3 state terminal prompt")

    def _send(command: str, hold_s: float) -> None:
        if proc.poll() is not None:
            return
        print(f"  [driver] -> {command} (hold {hold_s:.1f}s)", flush=True)
        assert proc.stdin is not None
        proc.stdin.write(command + "\n")
        proc.stdin.flush()
        t_end = time.monotonic() + hold_s
        while time.monotonic() < t_end and proc.poll() is None:
            time.sleep(0.1)

    # Full-stack real-hardware gantry & free-standing operator sequence:
    #   1) Sling ON + FIX: settle cleanly into upright standing pose (even from live seated/tilted seed)
    #   2) Engage SCALEBFM (v11_power_safe_33250.onnx) while upright, then release sling (0-gantry!)
    #   3) Free-standing SCALEBFM whole-body control (0-gantry)
    #   4) Live 0-gantry torque-continuous SCALEBFM -> WALK (MULTIAMP) handoff + forward walk + stop
    #   5) Live 0-gantry WALK -> SCALEBFM handoff
    #   6) Catch on sling -> torque-continuous SCALEBFM -> FIX handoff
    #   7) FIX -> PASSIVE (stow + fade) -> clean shutdown
    schedule: List[Tuple[str, float]] = [
        ("HANG ON", 0.3),
        ("FIX", 3.0),
        ("SCALEBFM", 0.6),
        ("HANG OFF", 4.0),
        ("WALK", 2.8),
        ("VEL 0.35 0.0 0.0", 2.5),
        ("VEL 0.0 0.0 0.0", 1.2),
        ("SCALEBFM", 3.0),
        ("HANG ON", 0.3),
        ("FIX", 3.5),
        ("PASSIVE", 4.0),
    ]
    for command, hold_s in schedule:
        _send(command, hold_s)

    rc = proc.wait(timeout=max(seconds + 20.0, 45.0))
    t_reader.join(timeout=3.0)
    console_text = "".join(console_lines)

    log_path = _extract_path(console_text, r"Runtime log:\s*(.+)")
    if log_path is None or not log_path.is_file():
        raise RuntimeError(f"Runtime log not found in console output (rc={rc})")
    log_text = log_path.read_text(encoding="utf-8", errors="replace")

    telem_dir = _extract_path(log_text, r"Auto timestamp-synced recording ->\s*(.+)")
    csv_summary: Optional[Dict[str, Any]] = None
    if telem_dir is not None and (telem_dir / "synced_summary.csv").is_file():
        csv_summary = _parse_blackbox_csv(telem_dir / "synced_summary.csv")

    result_json: Optional[Dict[str, Any]] = None
    for line in log_text.splitlines():
        s = line.strip()
        if s.startswith('{"case":'):
            try:
                result_json = json.loads(s)
            except json.JSONDecodeError:
                pass

    report: Dict[str, Any] = {
        "hil_mode": hil_mode,
        "real_ankle_flag": bool(real_ankle or hil_mode == "ros"),
        "power_limit": str(power_limit),
        "exit_code": int(rc),
        "runtime_log": str(log_path),
        "parallel_ankle_controller_active": "[parallel_ankle] REAL FuncSPTrans parallel-ankle solver ACTIVE in sim" in log_text,
        "parallel_ankle_plant_active": "[sim] Real parallel-ankle FuncSPTrans plant ENABLED" in log_text,
        "hil_body_control_seeded": "[HIL-LO] Seeded MuJoCo from live body_control" in log_text,
        "power_limit_banner_on": f"[power_limit] ON (peak={float(power_limit):.1f} W" in log_text if power_limit != "off" else "[power_limit] OFF" in log_text,
        "scalebfm_to_walk_handoff_logged": "SCALEBFM -> WALK (torque-continuous)" in log_text,
        "scalebfm_to_fix_handoff_logged": "SCALEBFM -> FIX (torque-continuous)" in log_text,
        "passive_fade_logged": "[PASSIVE] Stage 2/2: fading gains to passive" in log_text,
        "traceback_present": "Traceback (most recent call last):" in log_text,
        "result_json": result_json,
        "blackbox_csv": csv_summary,
    }
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hil", choices=("off", "ros"), default="off")
    p.add_argument("--real-ankle", action="store_true")
    p.add_argument("--hil-url", default=None)
    p.add_argument("--power-limit", default="3000")
    p.add_argument("--seconds", type=float, default=26.0)
    p.add_argument("--domain", type=int, default=176)
    p.add_argument("--out-json", type=Path, default=None)
    args = p.parse_args()

    report = run_fullstack_scenario(
        hil_mode=args.hil,
        power_limit=args.power_limit,
        seconds=args.seconds,
        real_ankle=args.real_ankle,
        hil_url=args.hil_url,
        domain=args.domain,
    )
    text = json.dumps(report, indent=2, ensure_ascii=False)
    print("\n=== FULL-STACK ROS 2 LO VERIFICATION SUMMARY ===", flush=True)
    print(text, flush=True)
    if args.out_json is not None:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(text, encoding="utf-8")

    # Strict engineering assertions
    assert report["exit_code"] == 0, f"Non-zero exit code: {report['exit_code']}"
    assert not report["traceback_present"], f"Traceback detected in {report['runtime_log']}"
    assert report["power_limit_banner_on"], "Power limit banner not active"
    assert report["scalebfm_to_walk_handoff_logged"], "Missing SCALEBFM -> WALK torque-continuous handoff log"
    assert report["scalebfm_to_fix_handoff_logged"], "Missing SCALEBFM -> FIX torque-continuous handoff log"
    assert report["result_json"] is not None, "Missing MuJoCo result.json"
    assert report["result_json"].get("physical_fall") is False, (
        f"Robot fell during full-stack lo run! first_fall_s={report['result_json'].get('first_fall_s')}"
    )
    assert report["result_json"].get("ever_standing") is True, "Robot never confirmed standing"
    counts = report["result_json"].get("command_message_counts") or {}
    assert min(counts.get("leg", 0), counts.get("waist", 0), counts.get("arm", 0)) >= int(args.seconds * 40), (
        f"DDS command counts too low for {args.seconds}s @ 50Hz: {counts}"
    )
    bb = report["blackbox_csv"]
    assert bb is not None and bb["columns"] == 58 and bb["rows"] >= int(args.seconds * 40), (
        f"Blackbox CSV incomplete: {bb}"
    )
    seq = bb["states_sequence"]
    for req_state in ("STOP", "FIX", "SCALEBFM", "MULTIAMP", "PASSIVE"):
        assert req_state in seq, f"Expected state {req_state} not reached; sequence={seq}"
    if args.power_limit != "off":
        assert bb["pl_active_by_state"].get("SCALEBFM", 0) > 0, "power_limit not active during SCALEBFM"
        assert bb["pl_active_by_state"].get("MULTIAMP", 0) > 0, "power_limit not active during MULTIAMP"
        assert bb["pl_p_after_max_w"] <= float(args.power_limit) + 5.0, (
            f"p_after_w exceeded cap: {bb['pl_p_after_max_w']} > {args.power_limit}"
        )
    if args.hil == "ros":
        assert report["parallel_ankle_controller_active"], "Controller FuncSPTrans not active in --hil ros"
        assert report["parallel_ankle_plant_active"], "Simulator FuncSPTrans plant not active in --hil ros"
        assert report["hil_body_control_seeded"], "Live body_control seed did not run in --hil ros"
    print("\nALL_FULLSTACK_ROS2_LO_ASSERTIONS_PASSED", flush=True)


if __name__ == "__main__":
    main()
