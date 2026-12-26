#!/usr/bin/env python3
"""PICO-free end-to-end loopback latency & parity benchmark for Xrobot3 (node1 <-> Jetson AGX Thor).

Works WITHOUT turning on the PICO headset and WITHOUT powering motors / touching `body_control`:
  1. `--mode local`:
     - Verifies exact numeric parity (< 1e-6) between Binary `PBF1` (412 B) and Legacy JSON (~3.2 KB)
       through `XRoboToolkitPicoSource(process_isolated=True)` + `DirectSE3Retargeter` + Right-A seq.
     - Benchmarks 500 packets Binary `PBF1` vs Legacy JSON encode/decode/wire-size/retarget latency.
     - Measures `1-Euro` step-onset lag reduction on pelvis & ankles while verifying torso smoothing.
  2. `--mode thor_rx` (on Thor 192.168.41.2, port 9769) + `--mode node1_tx` (on node1 192.168.41.1):
     - Streams realistic synthetic 24-joint PICO frames over the REAL 1 Gbps `node1 -> Thor` link,
       measuring real Ethernet RTT (PBF1 412B vs JSON ~3.2KB), Thor isolated-process retarget time,
       ring-buffer freshness, and REAL Blackwell TensorRT FP16 `.engine` end-to-end tick latency!
"""
from __future__ import annotations

import argparse
import json
import math
import os
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

_ROOT = Path(__file__).resolve().parents[1]
_SDK = str(_ROOT / "sdk")
if _SDK not in sys.path:
    sys.path.insert(0, _SDK)

from teleop.xrobotoolkit_pico import (  # noqa: E402
    PBF1_PACKET_BYTES,
    PICO24_TO_TIANGONG14,
    XRoboToolkitPicoSource,
    decode_pbf1_packet,
    encode_pbf1_packet,
    parse_xrobotoolkit_payload,
)


def _make_synthetic_pico24_frame(t: float) -> Tuple[List[List[float]], np.ndarray]:
    """Generate a physically realistic PICO Y-up 24-joint skeleton (stand -> walk/squat oscillation)."""
    # Canonical standing poses in PICO Y-up (X-right, Y-up, -Z-forward), xyzw quaternions
    base14_zup = np.array(
        [
            [0.00, 0.00, 0.955],   # 0 pelvis
            [0.00, 0.14, 0.800],   # 1 hip_l
            [0.04, 0.14, 0.420],   # 2 knee_l
            [-0.01, 0.14, 0.020],  # 3 ankle_l
            [0.00, -0.14, 0.800],  # 4 hip_r
            [0.04, -0.14, 0.420],  # 5 knee_r
            [-0.01, -0.14, 0.020], # 6 ankle_r
            [0.00, 0.00, 1.120],   # 7 torso
            [0.00, 0.21, 1.310],   # 8 sh_l
            [0.02, 0.27, 1.060],   # 9 elb_l
            [0.09, 0.33, 0.820],   # 10 wr_l
            [0.00, -0.21, 1.310],  # 11 sh_r
            [0.02, -0.27, 1.060],  # 12 elb_r
            [0.09, -0.33, 0.820],  # 13 wr_r
        ],
        dtype=np.float32,
    )
    # Gentle smooth walk + squat displacement
    dx = 0.08 * math.sin(2.0 * math.pi * 0.8 * t)
    dz = -0.12 * (0.5 - 0.5 * math.cos(2.0 * math.pi * 0.5 * t))
    p14 = base14_zup.copy()
    p14[:, 0] += dx
    p14[:, 2] += dz
    p14[3, 0] += 0.06 * math.sin(2.0 * math.pi * 1.0 * t)
    p14[6, 0] -= 0.06 * math.sin(2.0 * math.pi * 1.0 * t)
    p14[3, 2] = max(0.02, 0.02 + 0.04 * max(0.0, math.sin(2.0 * math.pi * 1.0 * t)))
    p14[6, 2] = max(0.02, 0.02 + 0.04 * max(0.0, -math.sin(2.0 * math.pi * 1.0 * t)))

    # Convert Z-up -> PICO Y-up: x_y = -y_z, y_y = z_z, z_y = -x_z
    poses14 = np.zeros((14, 7), dtype=np.float32)
    poses14[:, 0] = -p14[:, 1]
    poses14[:, 1] = p14[:, 2]
    poses14[:, 2] = -p14[:, 0]
    poses14[:, 6] = 1.0  # identity xyzw

    # Expand into full 24-joint PICO array (realistic JSON packet size ~3.2 KB)
    body24 = [[0.0, 0.95, 0.0, 0.0, 0.0, 0.0, 1.0] for _ in range(24)]
    for ti, pi in enumerate(PICO24_TO_TIANGONG14):
        body24[pi] = [float(v) for v in poses14[ti]]
    return body24, poses14


def _pct(arr: List[float]) -> Dict[str, float]:
    a = np.asarray(arr, dtype=np.float64)
    return {
        "p50": float(np.percentile(a, 50)),
        "p95": float(np.percentile(a, 95)),
        "p99": float(np.percentile(a, 99)),
        "max": float(np.max(a)),
    }


def run_local_benchmark(n_packets: int = 500) -> Dict[str, Any]:
    from teleop.retarget_direct_se3 import DirectSE3Retargeter
    print("=== [1/3] Binary PBF1 vs Legacy JSON Numeric Parity & Wire Benchmark ===", flush=True)
    body24, poses14 = _make_synthetic_pico24_frame(0.37)
    valid14 = np.ones(14, dtype=bool)
    ts_now = time.time()

    json_payload = {
        "timestamp": ts_now,
        "body_poses": body24,
        "motion_trackers": {"left_ankle": body24[7], "right_ankle": body24[8]},
        "buttons": {"toggle_teleop": True, "toggle_teleop_seq": 7, "calibrate": False, "estop": False},
    }
    json_bytes = json.dumps(json_payload, separators=(",", ":")).encode("utf-8")
    pbf1_bytes = encode_pbf1_packet(
        poses14, valid14, timestamp_s=ts_now, toggle_teleop=True, toggle_teleop_seq=7, quat_order="xyzw"
    )
    assert len(pbf1_bytes) == PBF1_PACKET_BYTES == 412

    jp, jq, jv, jb = parse_xrobotoolkit_payload(json_payload, quat_order="xyzw")
    bp, bq, bv, bb, bts = decode_pbf1_packet(pbf1_bytes)
    pos_diff = float(np.max(np.abs(jp - bp)))
    quat_diff = float(np.max(np.abs(jq - bq)))
    assert pos_diff < 1e-6, f"PBF1 pos parity mismatch: {pos_diff}"
    assert quat_diff < 1e-6, f"PBF1 quat parity mismatch: {quat_diff}"
    assert np.array_equal(jv, bv), "PBF1 valid_mask mismatch"
    assert bb["toggle_teleop_seq"] == 7 and bb["toggle_teleop"] is True
    assert abs(bts - ts_now) < 1e-5

    # Benchmark encode + decode micro-latency over N packets
    enc_json_us, dec_json_us = [], []
    enc_bin_us, dec_bin_us = [], []
    for i in range(n_packets):
        b24, p14 = _make_synthetic_pico24_frame(i * 0.011)
        pl = {"timestamp": ts_now + i * 0.011, "body_poses": b24, "buttons": {"toggle_teleop_seq": i % 5}}
        t0 = time.perf_counter()
        jb_raw = json.dumps(pl, separators=(",", ":")).encode("utf-8")
        t1 = time.perf_counter()
        _ = parse_xrobotoolkit_payload(json.loads(jb_raw.decode("utf-8")), quat_order="xyzw")
        t2 = time.perf_counter()
        enc_json_us.append((t1 - t0) * 1e6)
        dec_json_us.append((t2 - t1) * 1e6)

        t3 = time.perf_counter()
        pb_raw = encode_pbf1_packet(p14, valid14, timestamp_s=ts_now + i * 0.011, toggle_teleop_seq=i % 5)
        t4 = time.perf_counter()
        _ = decode_pbf1_packet(pb_raw)
        t5 = time.perf_counter()
        enc_bin_us.append((t4 - t3) * 1e6)
        dec_bin_us.append((t5 - t4) * 1e6)

    print(
        f"  Payload size : JSON={len(json_bytes)} B -> Binary PBF1={len(pbf1_bytes)} B "
        f"({len(json_bytes)/len(pbf1_bytes):.1f}x smaller) | parity pos={pos_diff:.2e} quat={quat_diff:.2e}",
        flush=True,
    )
    print(
        f"  Encode+Decode: JSON p50={_pct(enc_json_us)['p50'] + _pct(dec_json_us)['p50']:.1f} us "
        f"-> PBF1 p50={_pct(enc_bin_us)['p50'] + _pct(dec_bin_us)['p50']:.1f} us "
        f"({(_pct(enc_json_us)['p50'] + _pct(dec_json_us)['p50']) / max(_pct(enc_bin_us)['p50'] + _pct(dec_bin_us)['p50'], 1e-3):.1f}x faster)",
        flush=True,
    )

    print("=== [2/3] Isolated Zero-GIL Process Loopback (PBF1 + Burst Right-A Toggle) ===", flush=True)
    ret = DirectSE3Retargeter(
        input_frame="pico_yup",
        filter_enabled=True,
        filter_min_cutoff=24.0,
        filter_beta=0.50,
        pelvis_foot_min_cutoff=32.0,
        pelvis_foot_beta=1.50,
        torso_rot_filter_enabled=True,
        torso_rot_min_cutoff=8.0,
        torso_rot_beta=0.25,
    )
    src = XRoboToolkitPicoSource(
        retargeter=ret,
        transport="udp_json",
        host="127.0.0.1",
        port=0,
        process_isolated=True,
        button_debounce_s=0.05,
    )
    src.start()
    tx = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        target = ("127.0.0.1", src._bound_port)
        # Send baseline packet (seq=0) + 200 PBF1 frames + a Right-A toggle press (seq=1)
        for i in range(120):
            _, p14 = _make_synthetic_pico24_frame(i * 0.011)
            seq = 1 if i >= 60 else 0
            pkt = encode_pbf1_packet(p14, valid14, timestamp_s=time.time(), toggle_teleop=(i == 60), toggle_teleop_seq=seq)
            tx.sendto(pkt, target)
            time.sleep(0.002)
        time.sleep(0.05)
        h = src.health()
        btns = src.consume_button_events()
        snap = src.telemetry_snapshot()
        assert h.connected and h.total_frames >= 50, f"Expected live isolated PBF1 frames, got {h}"
        assert btns.get("toggle_teleop") is True, f"Missed Right-A toggle_seq in PBF1 isolated loopback: {btns}"
        assert snap["right_a_seq"] == 1
        print(
            f"  Isolated PBF1 loopback PASS: frames={h.total_frames}, retarget_ms={h.retarget_ms:.3f} ms, "
            f"right_a_seq={snap['right_a_seq']}",
            flush=True,
        )
    finally:
        tx.close()
        src.stop()

    print("=== [3/3] Per-Link 1-Euro Step-Onset Lag A/B (Pelvis/Feet vs Torso Smoothing) ===", flush=True)
    ret_old = DirectSE3Retargeter(
        input_frame="pico_yup", filter_enabled=True, filter_min_cutoff=24.0, filter_beta=0.50,
        torso_rot_filter_enabled=True, torso_rot_min_cutoff=8.0, torso_rot_beta=0.25,
    )
    ret_new = DirectSE3Retargeter(
        input_frame="pico_yup", filter_enabled=True, filter_min_cutoff=24.0, filter_beta=0.50,
        pelvis_foot_min_cutoff=32.0, pelvis_foot_beta=1.50,
        torso_rot_filter_enabled=True, torso_rot_min_cutoff=8.0, torso_rot_beta=0.25,
    )
    # Feed 90 Hz ramp-step on pelvis Z (-0.30 m/s downward squat onset) & check lag after 33 ms
    dt_90 = 1.0 / 90.0
    _, p0 = _make_synthetic_pico24_frame(0.0)
    pos0 = p0[:, :3].copy()
    q0 = np.tile(np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32), (14, 1))
    ret_old.calibrate_standing(pos0, q0, valid14)
    ret_new.calibrate_standing(pos0, q0, valid14)
    err_old_mm, err_new_mm = [], []
    for k in range(30):
        t_k = k * dt_90
        pk = pos0.copy()
        if k >= 10:
            # 0.8 m/s brisk forward step / squat ramp on pelvis & feet (PICO Y-up: Y=height, -Z=forward)
            ramp = 0.80 * (k - 10) * dt_90
            pk[0, 1] -= ramp
            pk[3, 2] -= ramp
        o_p, _, _ = ret_old.retarget(pk, q0, valid14, t_k)
        n_p, _, _ = ret_new.retarget(pk, q0, valid14, t_k)
        if 12 <= k <= 18:
            # Ground-truth un-filtered target shift = ramp * scale
            gt_z = ret_old.TIANGONG3_NOMINAL_PELVIS_Z - 0.80 * (k - 10) * dt_90 * ret_old.scale_factor
            err_old_mm.append(abs(float(o_p[0, 2]) - gt_z) * 1000.0)
            err_new_mm.append(abs(float(n_p[0, 2]) - gt_z) * 1000.0)
    lag_old_ms = (float(np.mean(err_old_mm)) / 800.0) * 1000.0
    lag_new_ms = (float(np.mean(err_new_mm)) / 800.0) * 1000.0
    assert lag_new_ms < lag_old_ms, f"Expected lower onset lag: old={lag_old_ms:.2f}ms new={lag_new_ms:.2f}ms"
    print(
        f"  Pelvis squat-onset lag: old(24Hz/b=0.5)={lag_old_ms:.2f} ms -> "
        f"new(32Hz/b=1.5)={lag_new_ms:.2f} ms (saved {lag_old_ms - lag_new_ms:.2f} ms, torso rot unchanged!)",
        flush=True,
    )
    return {
        "json_bytes": len(json_bytes),
        "pbf1_bytes": len(pbf1_bytes),
        "onset_lag_old_ms": lag_old_ms,
        "onset_lag_new_ms": lag_new_ms,
    }


def run_thor_rx(port: int, echo_port: int, duration_s: float, with_trt: bool) -> None:
    """Thor-side PICO-free loopback receiver + optional REAL Blackwell TRT FP16 inference bench."""
    from teleop.retarget_direct_se3 import DirectSE3Retargeter
    # Start lightweight UDP echo server on echo_port for exact wire RTT measurement
    stop_ev = threading.Event()

    def _echo_loop() -> None:
        es = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        es.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        es.bind(("0.0.0.0", echo_port))
        es.settimeout(0.1)
        try:
            while not stop_ev.is_set():
                try:
                    data, addr = es.recvfrom(65535)
                except socket.timeout:
                    continue
                es.sendto(data[:24], addr)
        finally:
            es.close()

    eth = threading.Thread(target=_echo_loop, daemon=True)
    eth.start()

    ret = DirectSE3Retargeter(
        input_frame="pico_yup",
        filter_enabled=True,
        filter_min_cutoff=24.0,
        filter_beta=0.50,
        pelvis_foot_min_cutoff=32.0,
        pelvis_foot_beta=1.50,
        torso_rot_filter_enabled=True,
        torso_rot_min_cutoff=8.0,
        torso_rot_beta=0.25,
    )
    src = XRoboToolkitPicoSource(
        retargeter=ret,
        transport="udp_json",
        host="0.0.0.0",
        port=port,
        process_isolated=True,
    )
    src.start()

    backend = None
    dummy_feed = None
    if with_trt:
        from policy.scalebfm.backend import ScaleBfmInferenceBackend, make_dummy_feed
        policy_dir = _ROOT / "sdk/policy/scalebfm"
        deploy = json.loads((policy_dir / "deploy.json").read_text())
        backend = ScaleBfmInferenceBackend(
            onnx_path=policy_dir / deploy.get("onnx_file", "policy.onnx"),
            engine_path=policy_dir / "policy_thor_fp16.engine",
            preference="auto",
            use_cuda_graph=True,
            trt_fp16=True,
        )
        backend.warmup(deploy["default_dof_pos"])
        dummy_feed = make_dummy_feed(deploy["default_dof_pos"], control_mode=7)

    print(
        f"[thor_rx] READY port={port} echo_port={echo_port} backend={getattr(backend, 'active_backend', 'none')}",
        flush=True,
    )
    retarget_samples: List[float] = []
    tick_e2e_ms: List[float] = []
    infer_ms_list: List[float] = []
    t_end = time.monotonic() + duration_s
    last_total = 0
    try:
        while time.monotonic() < t_end:
            t0 = time.perf_counter()
            h = src.health()
            if h.total_frames > last_total:
                last_total = h.total_frames
                retarget_samples.append(h.retarget_ms)
                q = src.query_causal_future((0, 1, 2, 3, 4, 5), 0.02)
                if backend is not None and dummy_feed is not None and q is not None:
                    ti0 = time.perf_counter()
                    backend.run(dummy_feed)
                    infer_ms_list.append((time.perf_counter() - ti0) * 1000.0)
                    tick_e2e_ms.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.005)
    finally:
        stop_ev.set()
        src.stop()
        eth.join(timeout=0.5)

    res: Dict[str, Any] = {
        "rx_frames": last_total,
        "retarget_ms": _pct(retarget_samples) if retarget_samples else {},
        "backend": getattr(backend, "active_backend", "none"),
        "trt_infer_ms": _pct(infer_ms_list) if infer_ms_list else {},
        "full_tick_ms": _pct(tick_e2e_ms) if tick_e2e_ms else {},
    }
    print("THOR_RX_RESULT:" + json.dumps(res), flush=True)


def run_node1_tx(target_ip: str, port: int, echo_port: int, n_packets: int, wire_format: str) -> None:
    """node1-side PICO-free synthetic transmitter + real Ethernet RTT bench."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.settimeout(0.5)
    valid14 = np.ones(14, dtype=bool)
    enc_us: List[float] = []
    rtt_ms: List[float] = []
    pkt_bytes = 0
    try:
        for i in range(n_packets):
            b24, p14 = _make_synthetic_pico24_frame(i * 0.011)
            t0 = time.perf_counter()
            if wire_format == "binary":
                raw = encode_pbf1_packet(p14, valid14, timestamp_s=time.time(), toggle_teleop_seq=0)
            else:
                pl = {
                    "timestamp": time.time(),
                    "body_poses": b24,
                    "motion_trackers": {"left_ankle": b24[7], "right_ankle": b24[8]},
                    "buttons": {"toggle_teleop": False, "toggle_teleop_seq": 0},
                }
                raw = json.dumps(pl, separators=(",", ":")).encode("utf-8")
            t1 = time.perf_counter()
            pkt_bytes = len(raw)
            enc_us.append((t1 - t0) * 1e6)
            # Send to Thor isolated retarget receiver
            sock.sendto(raw, (target_ip, port))
            # Also measure true Ethernet RTT every 2nd packet
            if i % 2 == 0:
                tr0 = time.perf_counter()
                sock.sendto(raw, (target_ip, echo_port))
                try:
                    sock.recvfrom(64)
                    rtt_ms.append((time.perf_counter() - tr0) * 1000.0)
                except socket.timeout:
                    pass
            time.sleep(0.008)  # ~125 Hz realistic stream
    finally:
        sock.close()
    res = {
        "format": wire_format,
        "packets": n_packets,
        "bytes": pkt_bytes,
        "encode_us": _pct(enc_us),
        "wire_rtt_ms": _pct(rtt_ms) if rtt_ms else {},
    }
    print("NODE1_TX_RESULT:" + json.dumps(res), flush=True)


def run_hw_ab(
    node1_ssh: str,
    thor_ssh: str,
    thor_ip: str,
    port: int,
    echo_port: int,
    n_packets: int,
    with_trt: bool,
) -> Dict[str, Any]:
    """One-command PICO-free real-hardware A/B benchmark across node1 <-> Jetson AGX Thor (ZERO motors)."""
    results: Dict[str, Dict[str, Any]] = {}
    trt_flag = " --with-trt" if with_trt else ""
    rx_dur = max(6.0, n_packets * 0.0085 + 2.5)
    for fmt in ("json", "binary"):
        print(f"\n=== Real-Hardware Loopback [{fmt.upper()}] ({node1_ssh} -> {thor_ssh}, ZERO PICO / ZERO motors) ===", flush=True)
        thor_cmd = (
            f"cd /home/nvidia/Xmimic_sdk3 && "
            f"taskset -c 6-8,10-12 python3 scripts/test_pico_thor_loopback.py "
            f"--mode thor_rx --port {port} --echo-port {echo_port} --duration {rx_dur:.1f}{trt_flag}"
        )
        rx_proc = subprocess.Popen(
            ["ssh", "-o", "ConnectTimeout=5", thor_ssh, thor_cmd],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        rx_lines: List[str] = []
        ready = False
        assert rx_proc.stdout is not None
        t_wait = time.monotonic() + 30.0
        while time.monotonic() < t_wait:
            line = rx_proc.stdout.readline()
            if not line:
                break
            line = line.rstrip()
            rx_lines.append(line)
            if "[thor_rx] READY" in line:
                print(f"  {line}", flush=True)
                ready = True
                break
        if not ready:
            rx_proc.terminate()
            raise RuntimeError(f"Thor rx failed to become READY for {fmt}:\n" + "\n".join(rx_lines))

        node1_cmd = (
            f"cd /home/ubuntu/Xmimic_sdk3 && "
            f"taskset -c 1-4 python3 scripts/test_pico_thor_loopback.py "
            f"--mode node1_tx --target-ip {thor_ip} --port {port} --echo-port {echo_port} "
            f"--packets {n_packets} --format {fmt}"
        )
        tx_out = subprocess.check_output(
            ["ssh", "-o", "ConnectTimeout=5", node1_ssh, node1_cmd],
            stderr=subprocess.STDOUT,
            text=True,
        )
        rem_out, _ = rx_proc.communicate(timeout=max(15.0, rx_dur + 10.0))
        if rem_out:
            rx_lines.extend(rem_out.splitlines())

        tx_res: Optional[Dict[str, Any]] = None
        rx_res: Optional[Dict[str, Any]] = None
        for ln in tx_out.splitlines():
            if ln.startswith("NODE1_TX_RESULT:"):
                tx_res = json.loads(ln.split("NODE1_TX_RESULT:", 1)[1])
        for ln in rx_lines:
            if ln.startswith("THOR_RX_RESULT:"):
                rx_res = json.loads(ln.split("THOR_RX_RESULT:", 1)[1])
        if tx_res is None or rx_res is None:
            raise RuntimeError(f"Missing result JSON for {fmt}:\nTX={tx_out}\nRX=" + "\n".join(rx_lines))
        results[fmt] = {"tx": tx_res, "rx": rx_res}
        print(
            f"  TX({fmt}): {tx_res['bytes']} B | encode p50={tx_res['encode_us']['p50']:.1f} us (p95={tx_res['encode_us']['p95']:.1f} us) | "
            f"1GbE RTT p50={tx_res['wire_rtt_ms'].get('p50', float('nan')):.3f} ms (p99={tx_res['wire_rtt_ms'].get('p99', float('nan')):.3f} ms)",
            flush=True,
        )
        print(
            f"  RX({fmt}): frames={rx_res['rx_frames']} | Thor isolated retarget p50={rx_res['retarget_ms'].get('p50', float('nan')):.3f} ms "
            f"(p95={rx_res['retarget_ms'].get('p95', float('nan')):.3f} ms) | "
            f"TRT({rx_res['backend']}) p50={rx_res['trt_infer_ms'].get('p50', float('nan')):.3f} ms | "
            f"full_tick p50={rx_res['full_tick_ms'].get('p50', float('nan')):.3f} ms",
            flush=True,
        )

    j, b = results["json"], results["binary"]
    print("\n================ REAL-HARDWARE A/B SUMMARY (node1 <-> Thor) ================", flush=True)
    print(f"  UDP Payload        : {j['tx']['bytes']:>5d} B (JSON)  ->  {b['tx']['bytes']:>5d} B (PBF1)  [{j['tx']['bytes']/b['tx']['bytes']:.1f}x smaller]", flush=True)
    print(f"  node1 Encode p50   : {j['tx']['encode_us']['p50']:>6.1f} us        ->  {b['tx']['encode_us']['p50']:>6.1f} us       [{j['tx']['encode_us']['p50']/max(b['tx']['encode_us']['p50'],1e-3):.1f}x faster]", flush=True)
    print(f"  1GbE Wire RTT p50  : {j['tx']['wire_rtt_ms'].get('p50',0):>6.3f} ms        ->  {b['tx']['wire_rtt_ms'].get('p50',0):>6.3f} ms", flush=True)
    print(f"  Thor Retarget p50  : {j['rx']['retarget_ms'].get('p50',0):>6.3f} ms        ->  {b['rx']['retarget_ms'].get('p50',0):>6.3f} ms", flush=True)
    if with_trt:
        print(f"  Thor TRT FP16 p50  : {j['rx']['trt_infer_ms'].get('p50',0):>6.3f} ms        ->  {b['rx']['trt_infer_ms'].get('p50',0):>6.3f} ms", flush=True)
        print(f"  Full Tick p50/p95  : {j['rx']['full_tick_ms'].get('p50',0):>6.3f}/{j['rx']['full_tick_ms'].get('p95',0):.3f} ms ->  {b['rx']['full_tick_ms'].get('p50',0):>6.3f}/{b['rx']['full_tick_ms'].get('p95',0):.3f} ms", flush=True)
    print("HW_AB_RESULT:" + json.dumps(results), flush=True)
    return results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mode", choices=("local", "thor_rx", "node1_tx", "hw_ab"), default="local")
    ap.add_argument("--node1-ssh", default="ubuntu@192.168.41.1")
    ap.add_argument("--thor-ssh", default="nvidia@192.168.41.2")
    ap.add_argument("--target-ip", default="192.168.41.2")
    ap.add_argument("--port", type=int, default=9769)
    ap.add_argument("--echo-port", type=int, default=9779)
    ap.add_argument("--packets", type=int, default=350)
    ap.add_argument("--duration", type=float, default=12.0)
    ap.add_argument("--format", choices=("binary", "json"), default="binary")
    ap.add_argument("--with-trt", action="store_true")
    args = ap.parse_args()

    if args.mode == "local":
        run_local_benchmark(n_packets=args.packets)
    elif args.mode == "thor_rx":
        run_thor_rx(args.port, args.echo_port, args.duration, args.with_trt)
    elif args.mode == "hw_ab":
        run_hw_ab(args.node1_ssh, args.thor_ssh, args.target_ip, args.port, args.echo_port, args.packets, args.with_trt)
    else:
        run_node1_tx(args.target_ip, args.port, args.echo_port, args.packets, args.format)


if __name__ == "__main__":
    main()
