"""Multi-platform GPU/CPU inference backend for ScaleBFM.

Supports every common humanoid robot deployment target with zero hard dependencies
on `tensorrt` or `torch` when running on CPU-only dev machines:
  1. Native TensorRT `.engine` (TRT 10.x `execute_async_v3` & TRT 8.x `execute_async_v2`):
     - PyTorch CUDA tensors + CUDA Graph replay (when `torch` + CUDA is present), OR
     - Zero-PyTorch `ctypes` `libcudart.so` path (lean Jetson Thor / Orin containers).
  2. ONNX Runtime TensorRT Execution Provider (`ort_trt`, FP16 + on-disk engine cache).
  3. ONNX Runtime CUDA Execution Provider (`ort_cuda`, desktop RTX / PRO 6000 / Jetson).
  4. ONNX Runtime CPU Execution Provider (`ort_cpu`, thread-pinned x86_64 / ARM64 fallback).

Includes built-in hardware detection and curated profiles for:
  - `jetson_thor`     (NVIDIA Jetson AGX Thor, Blackwell sm_110, 128 GB, 273 GB/s)
  - `jetson_orin_64g` (NVIDIA Jetson AGX Orin 64GB, Ampere sm_87, 64 GB, 204.8 GB/s)
  - `jetson_orin_32g` (NVIDIA Jetson AGX Orin 32GB, Ampere sm_87, 32 GB, 204.8 GB/s)
  - `desktop_gpu`     (Discrete NVIDIA RTX 30/40/50 / PRO 6000 workstation GPU)
  - `cpu_x86`         (x86_64 onboard / workstation CPU via ONNX Runtime)
  - `cpu_arm64`       (aarch64 edge CPU without GPU via ONNX Runtime)
"""

from __future__ import annotations

import ctypes
import ctypes.util
import os
import platform
import subprocess
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np


EXPECTED_INPUT_NAMES: Tuple[str, ...] = (
    "root_quat_buffer",
    "base_ang_vel_buffer",
    "dof_pos_buffer",
    "dof_vel_buffer",
    "actions_buffer",
    "target_body_pos_future_to_robot_base",
    "target_body_rot_future_to_robot_base",
    "control_mode",
    "future_time_offsets",
)

EXPECTED_OUTPUT_NAMES: Tuple[str, ...] = ("tgt_dof_pos", "raw_action")


@dataclass(frozen=True)
class ComputePlatformProfile:
    """Hardware-specific inference defaults & TensorRT builder settings."""

    key: str
    label: str
    arch: str
    preferred_backend: str  # tensorrt | ort_trt | ort_cuda | ort_cpu
    default_precision: str  # fp16 | bf16 | fp8 | fp32
    supported_precisions: Tuple[str, ...]
    use_cuda_graph: bool
    trt_workspace_mb: int
    ort_intra_threads: int
    engine_filename: str
    memory_bw_gbps: float
    expected_fp16_ms_range: Tuple[float, float]
    notes: str


PLATFORM_PROFILES: Dict[str, ComputePlatformProfile] = {
    "jetson_thor": ComputePlatformProfile(
        key="jetson_thor",
        label="NVIDIA Jetson AGX Thor (Blackwell sm_110, 128 GB)",
        arch="aarch64",
        preferred_backend="tensorrt",
        default_precision="fp16",
        supported_precisions=("fp16", "bf16", "fp8"),
        use_cuda_graph=True,
        trt_workspace_mb=2048,
        ort_intra_threads=2,
        engine_filename="policy_thor_fp16.engine",
        memory_bw_gbps=273.0,
        expected_fp16_ms_range=(0.7, 1.3),
        notes="Primary all-on-Thor single-box target; pair with PurePythonFuncSPTrans ankle solver (0.17 ms).",
    ),
    "jetson_orin_64g": ComputePlatformProfile(
        key="jetson_orin_64g",
        label="NVIDIA Jetson AGX Orin 64GB (Ampere sm_87, 64 GB)",
        arch="aarch64",
        preferred_backend="tensorrt",
        default_precision="fp16",
        supported_precisions=("fp16", "fp32"),
        use_cuda_graph=True,
        trt_workspace_mb=2048,
        ort_intra_threads=2,
        engine_filename="policy_orin64_fp16.engine",
        memory_bw_gbps=204.8,
        expected_fp16_ms_range=(1.1, 2.0),
        notes="Comfortable 50 Hz margin (<10% of 20 ms budget) in TRT FP16 + CUDA Graph; lock MAXN + jetson_clocks.",
    ),
    "jetson_orin_32g": ComputePlatformProfile(
        key="jetson_orin_32g",
        label="NVIDIA Jetson AGX Orin 32GB (Ampere sm_87, 32 GB)",
        arch="aarch64",
        preferred_backend="tensorrt",
        default_precision="fp16",
        supported_precisions=("fp16", "fp32"),
        use_cuda_graph=True,
        trt_workspace_mb=1024,
        ort_intra_threads=2,
        engine_filename="policy_orin32_fp16.engine",
        memory_bw_gbps=204.8,
        expected_fp16_ms_range=(1.1, 2.1),
        notes="Same 204.8 GB/s DRAM bandwidth as Orin 64GB; uses 1024 MB TRT workspace to keep build RAM lean.",
    ),
    "desktop_gpu": ComputePlatformProfile(
        key="desktop_gpu",
        label="Discrete NVIDIA GPU (RTX 30/40/50 / PRO 6000)",
        arch="x86_64",
        preferred_backend="tensorrt",
        default_precision="fp16",
        supported_precisions=("fp16", "bf16", "fp32"),
        use_cuda_graph=True,
        trt_workspace_mb=4096,
        ort_intra_threads=2,
        engine_filename="policy_gpu_fp16.engine",
        memory_bw_gbps=600.0,
        expected_fp16_ms_range=(0.25, 0.70),
        notes="Supports native TRT .engine (fastest) or ORT CUDA/TRT EP; ideal for offboard workstation & Sim2Sim.",
    ),
    "cpu_x86": ComputePlatformProfile(
        key="cpu_x86",
        label="x86_64 CPU (ONNX Runtime CPU EP)",
        arch="x86_64",
        preferred_backend="ort_cpu",
        default_precision="fp32",
        supported_precisions=("fp32",),
        use_cuda_graph=False,
        trt_workspace_mb=0,
        ort_intra_threads=8,
        engine_filename="",
        memory_bw_gbps=60.0,
        expected_fp16_ms_range=(8.0, 18.0),
        notes="49.9M XXXL-6L FP32 ONNX (~200 MB) is memory-BW bound on CPU; 50 Hz tight on 8-core onboard x86.",
    ),
    "cpu_arm64": ComputePlatformProfile(
        key="cpu_arm64",
        label="aarch64 CPU (ONNX Runtime CPU EP)",
        arch="aarch64",
        preferred_backend="ort_cpu",
        default_precision="fp32",
        supported_precisions=("fp32",),
        use_cuda_graph=False,
        trt_workspace_mb=0,
        ort_intra_threads=4,
        engine_filename="",
        memory_bw_gbps=50.0,
        expected_fp16_ms_range=(15.0, 40.0),
        notes="CPU-only fallback on ARM64; prefer GPU TensorRT on Thor/Orin for real-time 50 Hz hardware control.",
    ),
}


def _read_total_ram_gb() -> float:
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith("MemTotal:"):
                kb = int(line.split()[1])
                return kb / (1024.0 * 1024.0)
    except Exception:
        pass
    return 0.0


def _read_device_tree_model() -> str:
    for path in ("/proc/device-tree/model", "/sys/firmware/devicetree/base/model"):
        try:
            p = Path(path)
            if p.is_file():
                return p.read_bytes().replace(b"\x00", b"").decode("utf-8", errors="ignore").strip()
        except Exception:
            continue
    return ""


def _probe_nvidia_gpu() -> Tuple[str, float, str]:
    """Return `(gpu_name, vram_gb, compute_cap)` via `nvidia-smi` without importing torch."""
    try:
        out = subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,memory.total,compute_cap",
                "--format=csv,noheader,nounits",
            ],
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=2.0,
        ).strip()
        if out:
            first = out.splitlines()[0].split(",")
            name = first[0].strip()
            vram_mb = float(first[1].strip()) if len(first) > 1 and first[1].strip().replace(".", "", 1).isdigit() else 0.0
            cc = first[2].strip() if len(first) > 2 else ""
            return name, round(vram_mb / 1024.0, 2), cc
    except Exception:
        pass
    return "", 0.0, ""


def detect_compute_platform() -> Dict[str, Any]:
    """Detect the current deployment platform and return its profile metadata."""
    arch = platform.machine().lower()
    dt_model = _read_device_tree_model()
    dt_lower = dt_model.lower()
    ram_gb = round(_read_total_ram_gb(), 2)
    cpu_cores = int(os.cpu_count() or 4)
    gpu_name, vram_gb, compute_cap = _probe_nvidia_gpu()

    if "thor" in dt_lower or "thor" in gpu_name.lower():
        key = "jetson_thor"
    elif "orin" in dt_lower or "orin" in gpu_name.lower():
        if "32" in dt_lower or (0.0 < ram_gb < 44.0):
            key = "jetson_orin_32g"
        else:
            key = "jetson_orin_64g"
    elif gpu_name:
        key = "desktop_gpu"
    elif arch in ("aarch64", "arm64"):
        key = "cpu_arm64"
    else:
        key = "cpu_x86"

    prof = PLATFORM_PROFILES[key]
    return {
        "platform_key": key,
        "arch": arch,
        "device_tree_model": dt_model,
        "gpu_name": gpu_name,
        "vram_gb": vram_gb,
        "compute_cap": compute_cap,
        "total_ram_gb": ram_gb,
        "cpu_cores": cpu_cores,
        "profile": prof,
        "profile_dict": asdict(prof),
    }


def build_trtexec_command(
    onnx_path: Path | str,
    engine_path: Path | str,
    *,
    platform_key: str = "auto",
    precision: Optional[str] = None,
    workspace_mb: Optional[int] = None,
    use_cuda_graph: Optional[bool] = None,
    trt_major: int = 10,
) -> List[str]:
    """Return the exact `trtexec` command to build a ScaleBFM TensorRT engine for any target platform."""
    if platform_key == "auto":
        detected = detect_compute_platform()["platform_key"]
        key = detected if detected in ("jetson_thor", "jetson_orin_64g", "jetson_orin_32g", "desktop_gpu") else "desktop_gpu"
    else:
        key = str(platform_key).lower()
    if key not in PLATFORM_PROFILES:
        raise ValueError(f"Unknown platform_key={key!r}; valid: {sorted(PLATFORM_PROFILES)}")

    prof = PLATFORM_PROFILES[key]
    prec = str(precision or prof.default_precision).lower()
    ws_mb = int(workspace_mb if workspace_mb is not None else max(prof.trt_workspace_mb, 1024))
    cuda_graph = prof.use_cuda_graph if use_cuda_graph is None else bool(use_cuda_graph)

    cmd = [
        "trtexec",
        f"--onnx={onnx_path}",
        f"--saveEngine={engine_path}",
    ]
    if int(trt_major) >= 9:
        cmd.append(f"--memPoolSize=workspace:{ws_mb}M")
    else:
        # JetPack 5 / TensorRT 8.x on Jetson AGX Orin
        cmd.append(f"--workspace={ws_mb}")
    if cuda_graph:
        cmd.append("--useCudaGraph")
    if prec == "fp16":
        cmd.append("--fp16")
    elif prec == "bf16":
        cmd.append("--bf16")
    elif prec == "fp8":
        cmd.extend(["--fp8", "--fp16"])
    elif prec != "fp32":
        raise ValueError(f"Unsupported TensorRT precision: {prec!r} (expected fp16|bf16|fp8|fp32)")
    return cmd


def build_thor_trtexec_command(
    onnx_path: Path | str,
    engine_path: Path | str,
    *,
    precision: str = "fp16",
    workspace_mb: int = 2048,
) -> List[str]:
    """Backward-compatible wrapper returning the Jetson AGX Thor `trtexec` build command."""
    return build_trtexec_command(
        onnx_path,
        engine_path,
        platform_key="jetson_thor",
        precision=precision,
        workspace_mb=workspace_mb,
        use_cuda_graph=True,
        trt_major=10,
    )


def build_trt_engine_python(
    onnx_path: Path | str,
    engine_path: Path | str,
    *,
    precision: str = "fp16",
    workspace_mb: int = 2048,
) -> Path:
    """Compile an ONNX file to a TensorRT `.engine` via the Python `tensorrt` Builder API.

    Useful when `tensorrt` is installed via pip/JetPack without `trtexec` in `PATH`.
    """
    import tensorrt as trt  # type: ignore[import-not-found]

    onnx_p = Path(onnx_path)
    eng_p = Path(engine_path)
    if not onnx_p.is_file():
        raise FileNotFoundError(f"ONNX model not found: {onnx_p}")

    logger = trt.Logger(trt.Logger.WARNING)
    builder = trt.Builder(logger)
    flags = 1 << int(trt.NetworkDefinitionCreationFlag.EXPLICIT_BATCH)
    network = builder.create_network(flags)
    parser = trt.OnnxParser(network, logger)
    if not parser.parse_from_file(str(onnx_p)):
        errs = [str(parser.get_error(i)) for i in range(parser.num_errors)]
        raise RuntimeError(f"TensorRT ONNX parse failed for {onnx_p}: {'; '.join(errs)}")

    config = builder.create_builder_config()
    ws_bytes = int(workspace_mb) * 1024 * 1024
    if hasattr(config, "set_memory_pool_limit"):
        config.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, ws_bytes)
    else:
        config.max_workspace_size = ws_bytes

    prec = str(precision).lower()
    if prec == "fp16" and builder.platform_has_fast_fp16:
        config.set_flag(trt.BuilderFlag.FP16)
    elif prec == "bf16" and hasattr(trt.BuilderFlag, "BF16"):
        config.set_flag(trt.BuilderFlag.BF16)
    elif prec == "fp8" and hasattr(trt.BuilderFlag, "FP8"):
        config.set_flag(trt.BuilderFlag.FP8)
        if builder.platform_has_fast_fp16:
            config.set_flag(trt.BuilderFlag.FP16)

    serialized = builder.build_serialized_network(network, config)
    if serialized is None:
        raise RuntimeError(f"TensorRT failed to build serialized engine for {onnx_p}")
    eng_p.parent.mkdir(parents=True, exist_ok=True)
    eng_p.write_bytes(bytes(serialized))
    return eng_p


class _CudartBufferHelper:
    """Minimal zero-PyTorch CUDA runtime wrapper over `libcudart.so` via ctypes."""

    CUDA_MEMCPY_H2D = 1
    CUDA_MEMCPY_D2H = 2

    def __init__(self, device_id: int = 0) -> None:
        lib = None
        for cand in (
            ctypes.util.find_library("cudart"),
            "libcudart.so",
            "libcudart.so.12",
            "libcudart.so.13",
            "libcudart.so.11.0",
            "/usr/local/cuda/lib64/libcudart.so",
        ):
            if not cand:
                continue
            try:
                lib = ctypes.CDLL(cand)
                break
            except OSError:
                continue
        if lib is None:
            raise RuntimeError("Could not load libcudart.so for zero-PyTorch TensorRT execution.")
        self._lib = lib
        self._check(self._lib.cudaSetDevice(ctypes.c_int(device_id)), "cudaSetDevice")
        self.stream = ctypes.c_void_p()
        self._check(self._lib.cudaStreamCreate(ctypes.byref(self.stream)), "cudaStreamCreate")
        self._allocs: List[int] = []

    def _check(self, err: int, op: str) -> None:
        if int(err) != 0:
            raise RuntimeError(f"CUDA runtime call {op} failed with error code {err}")

    def malloc(self, nbytes: int) -> int:
        ptr = ctypes.c_void_p()
        self._check(self._lib.cudaMalloc(ctypes.byref(ptr), ctypes.c_size_t(max(1, nbytes))), "cudaMalloc")
        addr = int(ptr.value or 0)
        self._allocs.append(addr)
        return addr

    def copy_h2d_async(self, dst_ptr: int, arr: np.ndarray) -> None:
        c_arr = np.ascontiguousarray(arr)
        self._check(
            self._lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst_ptr),
                ctypes.c_void_p(c_arr.ctypes.data),
                ctypes.c_size_t(c_arr.nbytes),
                ctypes.c_int(self.CUDA_MEMCPY_H2D),
                self.stream,
            ),
            "cudaMemcpyAsync(H2D)",
        )

    def copy_d2h_async(self, dst_arr: np.ndarray, src_ptr: int) -> None:
        self._check(
            self._lib.cudaMemcpyAsync(
                ctypes.c_void_p(dst_arr.ctypes.data),
                ctypes.c_void_p(src_ptr),
                ctypes.c_size_t(dst_arr.nbytes),
                ctypes.c_int(self.CUDA_MEMCPY_D2H),
                self.stream,
            ),
            "cudaMemcpyAsync(D2H)",
        )

    def synchronize(self) -> None:
        self._check(self._lib.cudaStreamSynchronize(self.stream), "cudaStreamSynchronize")

    def close(self) -> None:
        for addr in getattr(self, "_allocs", ()):
            try:
                self._lib.cudaFree(ctypes.c_void_p(addr))
            except Exception:
                pass
        self._allocs = []
        if getattr(self, "stream", None) and self.stream.value:
            try:
                self._lib.cudaStreamDestroy(self.stream)
            except Exception:
                pass
            self.stream = ctypes.c_void_p()

    def __del__(self) -> None:
        self.close()


class _TensorRtEngineRunner:
    """TensorRT 10.x / 8.x runtime with CUDA Graph replay and zero-PyTorch fallback.

    - Uses PyTorch CUDA tensors + CUDA Graph capture when `torch` with CUDA is installed.
    - Falls back to lightweight `ctypes` `libcudart.so` buffers when `torch` is absent
      (common on minimal Jetson AGX Thor / Orin production containers).
    - Supports both TRT 10.x/8.5+ (`execute_async_v3`) and TRT 8.x (`execute_async_v2`).
    """

    def __init__(
        self,
        engine_path: Path,
        *,
        device_id: int = 0,
        use_cuda_graph: bool = True,
    ) -> None:
        try:
            import tensorrt as trt  # type: ignore[import-not-found]
        except ImportError as exc:
            raise RuntimeError(
                "TensorRT engine backend requires the `tensorrt` Python package."
            ) from exc

        self._trt = trt
        self._device_id = int(device_id)
        self._use_cuda_graph = bool(use_cuda_graph)
        self._graph: Any = None
        self._graph_captured: bool = False
        self._warmup_runs: int = 0

        self._torch: Any = None
        self._cudart: Optional[_CudartBufferHelper] = None
        try:
            import torch  # type: ignore[import-not-found]

            if torch.cuda.is_available():
                self._torch = torch
        except ImportError:
            self._torch = None

        if self._torch is not None:
            try:
                self._torch.set_num_threads(1)
            except Exception:
                pass
            self._torch.cuda.set_device(self._device_id)
            self._stream = self._torch.cuda.Stream(device=self._device_id)
            self.buffer_mode = "torch_cuda"
        else:
            self._cudart = _CudartBufferHelper(device_id=self._device_id)
            self.buffer_mode = "libcudart_zero_torch"

        logger = trt.Logger(trt.Logger.WARNING)
        runtime = trt.Runtime(logger)
        self._engine = runtime.deserialize_cuda_engine(engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {engine_path}")
        self._context = self._engine.create_execution_context()

        self._use_v3 = hasattr(self._engine, "num_io_tensors") and hasattr(self._context, "execute_async_v3")
        self._in_meta: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = {}
        self._out_meta: Dict[str, Tuple[Tuple[int, ...], np.dtype]] = {}
        self._in_tensors: Dict[str, Any] = {}
        self._out_tensors: Dict[str, Any] = {}
        self._in_host_tensors: Dict[str, Any] = {}
        self._out_host_tensors: Dict[str, Any] = {}
        self._in_ptrs: Dict[str, int] = {}
        self._out_ptrs: Dict[str, int] = {}
        self._out_host: Dict[str, np.ndarray] = {}
        self._bindings: List[int] = []

        if self._use_v3:
            self._init_io_v3()
        else:
            self._init_io_v2()

    def _trt_to_np_dtype(self, dt: Any) -> np.dtype:
        trt = self._trt
        mapping = {
            trt.DataType.FLOAT: np.dtype(np.float32),
            trt.DataType.HALF: np.dtype(np.float16),
            trt.DataType.INT64: np.dtype(np.int64),
            trt.DataType.INT32: np.dtype(np.int32),
            trt.DataType.BOOL: np.dtype(np.bool_),
        }
        return mapping[dt]

    def _trt_to_torch_dtype(self, dt: Any) -> Any:
        trt, torch = self._trt, self._torch
        mapping = {
            trt.DataType.FLOAT: torch.float32,
            trt.DataType.HALF: torch.float16,
            trt.DataType.INT64: torch.int64,
            trt.DataType.INT32: torch.int32,
            trt.DataType.BOOL: torch.bool,
        }
        if hasattr(trt.DataType, "BF16"):
            mapping[trt.DataType.BF16] = torch.bfloat16
        return mapping[dt]

    def _alloc_tensor(self, name: str, shape: Tuple[int, ...], trt_dtype: Any, is_input: bool) -> int:
        np_dt = self._trt_to_np_dtype(trt_dtype)
        if is_input:
            self._in_meta[name] = (shape, np_dt)
        else:
            self._out_meta[name] = (shape, np_dt)

        if self._torch is not None:
            t_dt = self._trt_to_torch_dtype(trt_dtype)
            buf = self._torch.empty(shape, dtype=t_dt, device=f"cuda:{self._device_id}")
            try:
                host_buf = self._torch.empty(shape, dtype=t_dt, pin_memory=True)
            except Exception:
                host_buf = self._torch.empty(shape, dtype=t_dt)
            if is_input:
                self._in_tensors[name] = buf
                self._in_host_tensors[name] = host_buf
            else:
                self._out_tensors[name] = buf
                self._out_host_tensors[name] = host_buf
            return int(buf.data_ptr())

        assert self._cudart is not None
        nbytes = int(np.prod(shape)) * np_dt.itemsize
        ptr = self._cudart.malloc(nbytes)
        if is_input:
            self._in_ptrs[name] = ptr
        else:
            self._out_ptrs[name] = ptr
            self._out_host[name] = np.empty(shape, dtype=np_dt)
        return ptr

    def _init_io_v3(self) -> None:
        trt = self._trt
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            shape = tuple(int(d) for d in self._engine.get_tensor_shape(name))
            dt = self._engine.get_tensor_dtype(name)
            is_in = self._engine.get_tensor_mode(name) == trt.TensorIOMode.INPUT
            ptr = self._alloc_tensor(name, shape, dt, is_in)
            self._context.set_tensor_address(name, ptr)

    def _init_io_v2(self) -> None:
        self._bindings = [0] * self._engine.num_bindings
        for i in range(self._engine.num_bindings):
            name = self._engine.get_binding_name(i)
            shape = tuple(int(d) for d in self._engine.get_binding_shape(i))
            dt = self._engine.get_binding_dtype(i)
            is_in = bool(self._engine.binding_is_input(i))
            ptr = self._alloc_tensor(name, shape, dt, is_in)
            self._bindings[i] = ptr

    def _launch_engine(self, stream_handle: int) -> None:
        if self._use_v3:
            ok = self._context.execute_async_v3(stream_handle=stream_handle)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v3 failed")
        else:
            ok = self._context.execute_async_v2(bindings=self._bindings, stream_handle=stream_handle)
            if not ok:
                raise RuntimeError("TensorRT execute_async_v2 failed")

    def run(self, feed: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        if self._torch is not None:
            torch = self._torch
            with torch.cuda.stream(self._stream):
                for name, arr in feed.items():
                    dst = self._in_tensors[name]
                    h_in = self._in_host_tensors[name]
                    _, np_dt = self._in_meta[name]
                    np.copyto(h_in.numpy(), np.asarray(arr, dtype=np_dt))
                    dst.copy_(h_in, non_blocking=True)

                if self._use_cuda_graph and self._graph_captured:
                    self._graph.replay()
                elif self._use_cuda_graph and self._warmup_runs >= 2:
                    # Capture static execution graph after warmup so TRT lazy init is complete
                    self._stream.synchronize()
                    self._graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(self._graph, stream=self._stream):
                        self._launch_engine(int(self._stream.cuda_stream))
                    self._graph.replay()
                    self._graph_captured = True
                else:
                    self._launch_engine(int(self._stream.cuda_stream))
                    self._warmup_runs += 1
                self._out_host_tensors["tgt_dof_pos"].copy_(self._out_tensors["tgt_dof_pos"], non_blocking=True)
                self._out_host_tensors["raw_action"].copy_(self._out_tensors["raw_action"], non_blocking=True)
            self._stream.synchronize()
            tgt = np.asarray(self._out_host_tensors["tgt_dof_pos"].numpy(), dtype=np.float32).copy()
            raw = np.asarray(self._out_host_tensors["raw_action"].numpy(), dtype=np.float32).copy()
            return tgt, raw

        assert self._cudart is not None
        for name, arr in feed.items():
            _, np_dt = self._in_meta[name]
            self._cudart.copy_h2d_async(self._in_ptrs[name], np.asarray(arr, dtype=np_dt))
        self._launch_engine(int(self._cudart.stream.value or 0))
        for name, host_buf in self._out_host.items():
            self._cudart.copy_d2h_async(host_buf, self._out_ptrs[name])
        self._cudart.synchronize()
        return (
            np.asarray(self._out_host["tgt_dof_pos"], dtype=np.float32).copy(),
            np.asarray(self._out_host["raw_action"], dtype=np.float32).copy(),
        )


def make_dummy_feed(default_dof_pos: Sequence[float], control_mode: int = 7) -> Dict[str, np.ndarray]:
    """Construct a valid ScaleBFM 9-input feed dict for warmup, parity, or latency benchmarks."""
    q0 = np.asarray(default_dof_pos, dtype=np.float32).reshape(1, 1, 29)
    return {
        "root_quat_buffer": np.broadcast_to(
            np.array([[[1.0, 0.0, 0.0, 0.0]]], dtype=np.float32), (1, 3, 4)
        ).copy(),
        "base_ang_vel_buffer": np.zeros((1, 3, 3), dtype=np.float32),
        "dof_pos_buffer": np.broadcast_to(q0, (1, 3, 29)).copy(),
        "dof_vel_buffer": np.zeros((1, 3, 29), dtype=np.float32),
        "actions_buffer": np.zeros((1, 3, 29), dtype=np.float32),
        "target_body_pos_future_to_robot_base": np.zeros((1, 6, 14, 3), dtype=np.float32),
        "target_body_rot_future_to_robot_base": np.broadcast_to(
            np.array([[[[1.0, 0.0, 0.0, 0.0]]]], dtype=np.float32), (1, 6, 14, 4)
        ).copy(),
        "control_mode": np.array([int(control_mode)], dtype=np.int64),
        "future_time_offsets": np.array(
            [[[0.0], [0.02], [0.04], [0.06], [0.08], [0.20]]], dtype=np.float32
        ),
    }


class ScaleBfmInferenceBackend:
    """Unified multi-platform ScaleBFM inference wrapper: TensorRT .engine -> ORT (TRT/CUDA/CPU)."""

    def __init__(
        self,
        *,
        onnx_path: Optional[Path | str] = None,
        engine_path: Optional[Path | str] = None,
        preference: str = "auto",  # auto | tensorrt | ort_trt | ort_cuda | ort_cpu
        ort_intra_threads: int = 0,  # 0 = auto-tune from detected platform
        device_id: int = 0,
        use_cuda_graph: bool = True,
        trt_fp16: bool = True,
    ) -> None:
        self.platform_info = detect_compute_platform()
        self.platform_profile: ComputePlatformProfile = self.platform_info["profile"]
        self.onnx_path = Path(onnx_path) if onnx_path else None
        self.engine_path = self._resolve_engine_path(engine_path)
        self.preference = str(preference).lower()
        self.device_id = int(device_id)
        self.use_cuda_graph = bool(use_cuda_graph)
        self.trt_fp16 = bool(trt_fp16)
        self.active_backend: str = "uninitialized"
        self.last_infer_ms: float = 0.0

        self._trt_runner: Optional[_TensorRtEngineRunner] = None
        self._ort_session: Any = None
        self._ort_mod: Any = None
        self._ort_use_cuda_iobinding: bool = False
        self._ort_iobinding: Any = None
        self._ort_in_vals: Dict[str, Any] = {}
        self._ort_out_vals: Dict[str, Any] = {}

        threads = self._resolve_intra_threads(int(ort_intra_threads))
        self.ort_intra_threads = threads
        self._init_runtime(ort_intra_threads=threads)

    def _resolve_engine_path(self, engine_path: Optional[Path | str]) -> Optional[Path]:
        if engine_path and str(engine_path).lower() != "auto":
            p = Path(engine_path)
            if p.is_file():
                return p
            # Fall through to check platform-specific engine beside onnx_path if explicit file missing
            if self.onnx_path is None:
                return p
        base_dir = self.onnx_path.parent if self.onnx_path else None
        if base_dir is not None:
            for name in (self.platform_profile.engine_filename, "policy_fp16.engine"):
                if name and (base_dir / name).is_file():
                    return base_dir / name
        return Path(engine_path) if (engine_path and str(engine_path).lower() != "auto") else None

    def _resolve_intra_threads(self, requested: int) -> int:
        if requested > 0:
            return requested
        cpu_cores = int(self.platform_info.get("cpu_cores", 4))
        if self.preference == "ort_cpu" or self.platform_profile.key in ("cpu_x86", "cpu_arm64"):
            arch = str(self.platform_info.get("arch", "x86_64"))
            cpu_prof = PLATFORM_PROFILES["cpu_arm64" if arch in ("aarch64", "arm64") else "cpu_x86"]
            # Avoid hyperthread/E-core contention while saturating DRAM bandwidth
            return max(1, min(cpu_prof.ort_intra_threads, cpu_cores))
        return max(1, min(self.platform_profile.ort_intra_threads, cpu_cores))

    def _init_runtime(self, ort_intra_threads: int) -> None:
        # 1. Native TensorRT .engine (Thor / Orin 32G & 64G / Desktop GPU production path)
        if self.preference in ("auto", "tensorrt") and self.engine_path and self.engine_path.is_file():
            try:
                self._trt_runner = _TensorRtEngineRunner(
                    self.engine_path,
                    device_id=self.device_id,
                    use_cuda_graph=self.use_cuda_graph,
                )
                graph_tag = "+cudagraph" if (self.use_cuda_graph and self._trt_runner.buffer_mode == "torch_cuda") else ""
                self.active_backend = (
                    f"tensorrt:{self.engine_path.name}({self._trt_runner.buffer_mode}{graph_tag})"
                )
                return
            except Exception as exc:
                if self.preference == "tensorrt":
                    raise
                print(f"[ScaleBFM] TensorRT engine fallback ({exc}); trying ONNX Runtime.", flush=True)
        elif self.preference == "tensorrt":
            raise FileNotFoundError(
                f"preference='tensorrt' requested, but engine_path does not exist: {self.engine_path}. "
                "Build one with: python scripts/build_scalebfm_engine.py --onnx <policy.onnx>"
            )

        # 2. ONNX Runtime (TensorRT EP -> CUDA EP -> CPU EP)
        if self.onnx_path is None or not self.onnx_path.is_file():
            raise FileNotFoundError(
                f"ScaleBFM model not found: onnx_path={self.onnx_path}, engine_path={self.engine_path}. "
                "Export via MLAB4_Fast export_deploy.py first."
            )
        import onnxruntime as ort

        avail = set(ort.get_available_providers())
        providers: List[Any] = []
        ws_bytes = max(512, self.platform_profile.trt_workspace_mb or 1024) * 1024 * 1024

        if self.preference in ("auto", "ort_trt") and "TensorrtExecutionProvider" in avail:
            providers.append(
                (
                    "TensorrtExecutionProvider",
                    {
                        "device_id": self.device_id,
                        "trt_fp16_enable": self.trt_fp16,
                        "trt_max_workspace_size": ws_bytes,
                        "trt_engine_cache_enable": True,
                        "trt_engine_cache_path": str(self.onnx_path.parent / "trt_cache"),
                    },
                )
            )
        if self.preference in ("auto", "ort_trt", "ort_cuda") and "CUDAExecutionProvider" in avail:
            cuda_opts: Dict[str, Any] = {
                "device_id": self.device_id,
                "arena_extend_strategy": "kSameAsRequested",
                "cudnn_conv_algo_search": "HEURISTIC",
                "do_copy_in_default_stream": True,
            }
            if self.use_cuda_graph:
                cuda_opts["enable_cuda_graph"] = True
            providers.append(("CUDAExecutionProvider", cuda_opts))
        if self.preference in ("auto", "ort_cpu") or not providers:
            if self.preference in ("ort_trt", "ort_cuda") and not providers:
                raise RuntimeError(
                    f"Requested backend {self.preference!r}, but ONNX Runtime available providers are {sorted(avail)}."
                )
            providers.append("CPUExecutionProvider")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = max(1, ort_intra_threads)
        opts.inter_op_num_threads = 1
        opts.execution_mode = ort.ExecutionMode.ORT_SEQUENTIAL
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.enable_cpu_mem_arena = True
        opts.enable_mem_pattern = True

        self._ort_mod = ort
        self._ort_session = ort.InferenceSession(str(self.onnx_path), opts, providers=providers)
        got_inputs = tuple(inp.name for inp in self._ort_session.get_inputs())
        got_outputs = tuple(out.name for out in self._ort_session.get_outputs())
        if got_inputs != EXPECTED_INPUT_NAMES or got_outputs != EXPECTED_OUTPUT_NAMES:
            raise ValueError(
                f"ScaleBFM ONNX IO mismatch: got inputs={got_inputs}, outputs={got_outputs}"
            )
        used = self._ort_session.get_providers()
        primary = used[0] if used else "unknown"
        if primary == "CPUExecutionProvider":
            self.active_backend = f"onnxruntime:{primary}(threads={opts.intra_op_num_threads})"
        elif primary == "CUDAExecutionProvider" and self.use_cuda_graph:
            self._ort_use_cuda_iobinding = True
            self.active_backend = f"onnxruntime:{primary}(dev={self.device_id}+iobinding+cudagraph)"
        else:
            self.active_backend = f"onnxruntime:{primary}(dev={self.device_id})"

    def _run_ort_cuda_iobinding(self, feed: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        ort = self._ort_mod
        if self._ort_iobinding is None:
            iob = self._ort_session.io_binding()
            for name, arr in feed.items():
                ov = ort.OrtValue.ortvalue_from_numpy(np.ascontiguousarray(arr), "cuda", self.device_id)
                self._ort_in_vals[name] = ov
                iob.bind_ortvalue_input(name, ov)
            for out_meta in self._ort_session.get_outputs():
                shape = [int(d) if isinstance(d, int) and d > 0 else 1 for d in out_meta.shape]
                if len(shape) == 2 and shape[1] == 1:
                    shape[1] = 29
                ov_out = ort.OrtValue.ortvalue_from_shape_and_type(shape, np.float32, "cuda", self.device_id)
                self._ort_out_vals[out_meta.name] = ov_out
                iob.bind_ortvalue_output(out_meta.name, ov_out)
            self._ort_iobinding = iob
        else:
            for name, arr in feed.items():
                self._ort_in_vals[name].update_inplace(np.ascontiguousarray(arr))
        self._ort_session.run_with_iobinding(self._ort_iobinding)
        return self._ort_out_vals["tgt_dof_pos"].numpy(), self._ort_out_vals["raw_action"].numpy()

    def warmup(self, default_dof_pos: Sequence[float], n_iters: int = 5) -> None:
        feed = make_dummy_feed(default_dof_pos, control_mode=7)
        for _ in range(max(1, n_iters)):
            self.run(feed)

    def run(self, feed: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray]:
        t0 = time.perf_counter()
        if self._trt_runner is not None:
            tgt, raw = self._trt_runner.run(feed)
        elif self._ort_use_cuda_iobinding:
            tgt, raw = self._run_ort_cuda_iobinding(feed)
        else:
            tgt, raw = self._ort_session.run(None, feed)
        self.last_infer_ms = (time.perf_counter() - t0) * 1000.0
        return np.asarray(tgt, dtype=np.float32), np.asarray(raw, dtype=np.float32)

    def benchmark(
        self,
        default_dof_pos: Sequence[float],
        *,
        warmup: int = 10,
        iters: int = 50,
        control_mode: int = 7,
    ) -> Dict[str, Any]:
        """Measure single-frame inference latency distribution (ms) and 50 Hz budget margin."""
        feed = make_dummy_feed(default_dof_pos, control_mode=control_mode)
        for _ in range(max(1, warmup)):
            self.run(feed)
        lat_ms: List[float] = []
        for _ in range(max(1, iters)):
            self.run(feed)
            lat_ms.append(self.last_infer_ms)
        arr = np.asarray(lat_ms, dtype=np.float64)
        p50 = float(np.percentile(arr, 50))
        p95 = float(np.percentile(arr, 95))
        p99 = float(np.percentile(arr, 99))
        mean = float(arr.mean())
        return {
            "backend": self.active_backend,
            "platform": self.platform_profile.key,
            "iters": int(iters),
            "mean_ms": round(mean, 3),
            "p50_ms": round(p50, 3),
            "p95_ms": round(p95, 3),
            "p99_ms": round(p99, 3),
            "max_ms": round(float(arr.max()), 3),
            "hz_p50": round(1000.0 / max(p50, 1e-6), 1),
            "within_50hz_budget": bool(p99 < 20.0),
        }
