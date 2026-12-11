#!/usr/bin/env python3
"""Compile & verify ScaleBFM TensorRT engines and benchmark GPU/CPU backends.

Supports:
  - Jetson AGX Thor (sm_110, FP16 / BF16 / FP8 + CUDA Graph)
  - Jetson AGX Orin 64GB & 32GB (sm_87, FP16 + CUDA Graph, TRT 8.x & 10.x)
  - Discrete NVIDIA GPUs (RTX 30/40/50 / PRO 6000, TRT FP16/BF16 or ORT CUDA)
  - x86_64 / aarch64 CPU (ONNX Runtime CPU EP benchmark mode via `--benchmark-only`)

Examples:
  # Auto-detect Thor / Orin / RTX GPU, build FP16 engine, check 8-mode parity & benchmark:
  python3 scripts/build_scalebfm_engine.py --onnx sdk/policy/scalebfm/policy.onnx

  # Preview exact trtexec command for Orin 32GB (JetPack 5 / TRT 8.x) without a GPU:
  python3 scripts/build_scalebfm_engine.py --onnx policy.onnx --platform jetson_orin_32g --trt-major 8 --dry-run

  # Benchmark an ONNX model on CPU across thread counts:
  python3 scripts/build_scalebfm_engine.py --onnx policy.onnx --benchmark-only --backend ort_cpu --threads 4
"""

from __future__ import annotations

import argparse
import json
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Dict, List

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SDK = ROOT / "sdk"
if str(SDK) not in sys.path:
    sys.path.insert(0, str(SDK))

from policy.scalebfm.backend import (  # noqa: E402
    PLATFORM_PROFILES,
    ScaleBfmInferenceBackend,
    build_trt_engine_python,
    build_trtexec_command,
    detect_compute_platform,
    make_dummy_feed,
)


def _load_default_dof_pos(deploy_json: Path) -> List[float]:
    if deploy_json.is_file():
        data = json.loads(deploy_json.read_text(encoding="utf-8"))
        if "default_dof_pos" in data and len(data["default_dof_pos"]) == 29:
            return [float(x) for x in data["default_dof_pos"]]
    return [0.0] * 29


def _detect_trt_major() -> int:
    try:
        import tensorrt as trt  # type: ignore[import-not-found]

        return int(str(trt.__version__).split(".")[0])
    except Exception:
        return 10


def _verify_parity_all_modes(
    onnx_path: Path,
    engine_path: Path,
    default_dof_pos: List[float],
    *,
    device_id: int,
    use_cuda_graph: bool,
    tol: float,
) -> Dict[str, float]:
    ref = ScaleBfmInferenceBackend(onnx_path=onnx_path, preference="ort_cpu", ort_intra_threads=4)
    trt_be = ScaleBfmInferenceBackend(
        onnx_path=onnx_path,
        engine_path=engine_path,
        preference="tensorrt",
        device_id=device_id,
        use_cuda_graph=use_cuda_graph,
    )
    max_tgt_diff = 0.0
    max_raw_diff = 0.0
    for mode in range(8):
        feed = make_dummy_feed(default_dof_pos, control_mode=mode)
        ref_tgt, ref_raw = ref.run(feed)
        trt_tgt, trt_raw = trt_be.run(feed)
        max_tgt_diff = max(max_tgt_diff, float(np.max(np.abs(ref_tgt - trt_tgt))))
        max_raw_diff = max(max_raw_diff, float(np.max(np.abs(ref_raw - trt_raw))))
    if max_tgt_diff > tol:
        raise RuntimeError(
            f"TensorRT parity check FAILED: max |tgt_dof_pos diff| = {max_tgt_diff:.6f} > tol={tol}"
        )
    return {"max_tgt_diff": round(max_tgt_diff, 6), "max_raw_diff": round(max_raw_diff, 6)}


def main() -> int:
    parser = argparse.ArgumentParser(description="Build & benchmark ScaleBFM TensorRT / ONNX Runtime engines")
    parser.add_argument("--onnx", type=Path, required=True, help="Path to ScaleBFM policy.onnx")
    parser.add_argument("--engine", type=Path, default=None, help="Output TensorRT .engine path (auto-named if omitted)")
    parser.add_argument(
        "--deploy-json",
        type=Path,
        default=SDK / "policy" / "scalebfm" / "deploy.json",
        help="Path to ScaleBFM deploy.json for default_dof_pos",
    )
    parser.add_argument(
        "--platform",
        choices=["auto", *sorted(PLATFORM_PROFILES.keys())],
        default="auto",
        help="Target hardware platform profile",
    )
    parser.add_argument("--precision", choices=["fp16", "bf16", "fp8", "fp32"], default=None)
    parser.add_argument("--workspace-mb", type=int, default=None, help="TensorRT builder workspace in MiB")
    parser.add_argument("--trt-major", type=int, default=None, help="Override TensorRT major version (8 vs 10)")
    parser.add_argument("--device-id", type=int, default=0, help="CUDA device index")
    parser.add_argument("--no-cuda-graph", action="store_true", help="Disable CUDA Graph capture/replay")
    parser.add_argument("--use-python-builder", action="store_true", help="Force Python tensorrt.Builder instead of trtexec")
    parser.add_argument("--skip-parity", action="store_true", help="Skip 8-mode ONNX CPU parity check")
    parser.add_argument("--parity-tol", type=float, default=0.05, help="Max allowed |tgt_dof_pos| diff in rad (FP16 default 0.05)")
    parser.add_argument("--benchmark-only", action="store_true", help="Do not compile; benchmark existing backend")
    parser.add_argument("--backend", choices=["auto", "tensorrt", "ort_trt", "ort_cuda", "ort_cpu"], default="auto")
    parser.add_argument("--threads", type=int, default=0, help="ORT intra-op threads (0 = platform auto)")
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--iters", type=int, default=50)
    parser.add_argument("--dry-run", action="store_true", help="Print platform info and build command without executing")
    args = parser.parse_args()

    info = detect_compute_platform()
    target_key = info["platform_key"] if args.platform == "auto" else args.platform
    prof = PLATFORM_PROFILES[target_key]
    precision = args.precision or prof.default_precision
    trt_major = args.trt_major if args.trt_major is not None else _detect_trt_major()
    use_cuda_graph = (not args.no_cuda_graph) and prof.use_cuda_graph

    engine_path = args.engine
    if engine_path is None:
        default_name = prof.engine_filename or f"policy_{target_key}_{precision}.engine"
        if args.precision and prof.engine_filename and f"_{prof.default_precision}." in default_name:
            default_name = default_name.replace(f"_{prof.default_precision}.", f"_{precision}.")
        engine_path = args.onnx.parent / default_name

    print(
        f"[ScaleBFM] Detected host: {info['platform_key']} (arch={info['arch']}, "
        f"gpu={info['gpu_name'] or 'none'}, ram={info['total_ram_gb']}GB, cores={info['cpu_cores']})"
    )
    print(f"[ScaleBFM] Target profile: {prof.key} -> {prof.label}")

    default_dof_pos = _load_default_dof_pos(args.deploy_json)

    if args.benchmark_only:
        be = ScaleBfmInferenceBackend(
            onnx_path=args.onnx,
            engine_path=engine_path if engine_path.is_file() else None,
            preference=args.backend,
            ort_intra_threads=args.threads,
            device_id=args.device_id,
            use_cuda_graph=not args.no_cuda_graph,
            trt_fp16=(precision == "fp16"),
        )
        stats = be.benchmark(default_dof_pos, warmup=args.warmup, iters=args.iters)
        print(json.dumps(stats, indent=2))
        return 0

    cmd = build_trtexec_command(
        args.onnx,
        engine_path,
        platform_key=target_key if target_key in ("jetson_thor", "jetson_orin_64g", "jetson_orin_32g", "desktop_gpu") else "desktop_gpu",
        precision=precision,
        workspace_mb=args.workspace_mb,
        use_cuda_graph=use_cuda_graph,
        trt_major=trt_major,
    )
    print(f"[ScaleBFM] TensorRT build command:\n  {shlex.join(cmd)}")

    if args.dry_run:
        return 0

    if not args.onnx.is_file():
        raise FileNotFoundError(f"ONNX model not found: {args.onnx}")

    trtexec_bin = shutil.which("trtexec")
    if trtexec_bin and not args.use_python_builder:
        subprocess.run(cmd, check=True)
    else:
        print("[ScaleBFM] `trtexec` not found (or --use-python-builder set); compiling via Python tensorrt.Builder...")
        ws_mb = args.workspace_mb if args.workspace_mb is not None else max(prof.trt_workspace_mb, 1024)
        build_trt_engine_python(args.onnx, engine_path, precision=precision, workspace_mb=ws_mb)

    print(f"[ScaleBFM] Saved TensorRT engine: {engine_path} ({engine_path.stat().st_size / (1024 * 1024):.1f} MB)")

    if not args.skip_parity:
        parity = _verify_parity_all_modes(
            args.onnx,
            engine_path,
            default_dof_pos,
            device_id=args.device_id,
            use_cuda_graph=use_cuda_graph,
            tol=args.parity_tol,
        )
        print(f"[ScaleBFM] 8-mode parity vs ORT CPU PASS: {parity}")

    be = ScaleBfmInferenceBackend(
        onnx_path=args.onnx,
        engine_path=engine_path,
        preference="tensorrt",
        device_id=args.device_id,
        use_cuda_graph=use_cuda_graph,
    )
    stats = be.benchmark(default_dof_pos, warmup=args.warmup, iters=args.iters)
    print(f"[ScaleBFM] Engine latency benchmark:\n{json.dumps(stats, indent=2)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
