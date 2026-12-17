"""Lightweight unified GPU model runner (native TensorRT 10/11 + ONNX Runtime CUDA).

Zero heavy ML framework dependencies (no PyTorch / CuPy required):
- ``NativeTrtRunner`` loads compiled ``.engine`` / ``.plan`` files via ``tensorrt`` and
  executes asynchronously on a dedicated CUDA stream using ``ctypes`` ``cudart`` bindings
  with persistent reusable device buffers.
- ``OnnxGpuRunner`` loads ``.onnx`` files via ``onnxruntime-gpu`` (``CUDAExecutionProvider``
  with automatic CPU fallback).
"""

from __future__ import annotations

import ctypes
import os
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

_DLL_REGISTERED = False
_DLL_LOCK = threading.Lock()
_SHARED_TRT_LOGGER: Any = None

CUDA_MEMCPY_H2D = 1
CUDA_MEMCPY_D2H = 2


def _get_trt_logger() -> Any:
    global _SHARED_TRT_LOGGER
    if _SHARED_TRT_LOGGER is None:
        import tensorrt as trt

        _SHARED_TRT_LOGGER = trt.Logger(trt.Logger.WARNING)
    return _SHARED_TRT_LOGGER


def ensure_nvidia_dlls_registered() -> None:
    """Register CUDA Toolkit & pip nvidia/tensorrt DLL folders on Windows (idempotent)."""
    global _DLL_REGISTERED
    if _DLL_REGISTERED:
        return
    with _DLL_LOCK:
        if _DLL_REGISTERED:
            return
        if sys.platform == "win32":
            candidates: list[Path] = []
            cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
            if cuda_root.is_dir():
                for ver_dir in sorted(cuda_root.iterdir(), reverse=True):
                    for sub in ("bin/x64", "bin"):
                        p = ver_dir / sub
                        if p.is_dir():
                            candidates.append(p)
            site = Path(sys.prefix) / "Lib" / "site-packages"
            for pattern in (
                "nvidia/*/bin",
                "nvidia/*/lib",
                "tensorrt_libs",
                "tensorrt_cu13_libs",
                "tensorrt_cu12_libs",
            ):
                for p in site.glob(pattern):
                    if p.is_dir():
                        candidates.append(p)
            added: list[str] = []
            for p in candidates:
                s = str(p)
                if s not in added:
                    if hasattr(os, "add_dll_directory"):
                        os.add_dll_directory(s)
                    added.append(s)
            if added:
                os.environ["PATH"] = os.pathsep.join(added) + os.pathsep + os.environ.get("PATH", "")
        _DLL_REGISTERED = True


def _load_cudart() -> ctypes.CDLL:
    ensure_nvidia_dlls_registered()
    if sys.platform == "win32":
        cuda_root = Path(r"C:\Program Files\NVIDIA GPU Computing Toolkit\CUDA")
        for ver_dir in sorted(cuda_root.iterdir(), reverse=True) if cuda_root.is_dir() else []:
            for sub in ("bin/x64", "bin"):
                for dll in sorted((ver_dir / sub).glob("cudart64_*.dll"), reverse=True):
                    lib = ctypes.CDLL(str(dll))
                    _configure_cudart_sigs(lib)
                    return lib
        for name in ("cudart64_13.dll", "cudart64_12.dll"):
            try:
                lib = ctypes.CDLL(name)
                _configure_cudart_sigs(lib)
                return lib
            except OSError:
                continue
        raise RuntimeError("Could not locate cudart64_*.dll; install NVIDIA CUDA Toolkit 12/13.")
    for name in ("libcudart.so.13", "libcudart.so.12", "libcudart.so"):
        try:
            lib = ctypes.CDLL(name)
            _configure_cudart_sigs(lib)
            return lib
        except OSError:
            continue
    raise RuntimeError("Could not locate libcudart.so; install NVIDIA CUDA Runtime 12/13.")


def _configure_cudart_sigs(lib: ctypes.CDLL) -> None:
    lib.cudaMalloc.argtypes = [ctypes.POINTER(ctypes.c_void_p), ctypes.c_size_t]
    lib.cudaMalloc.restype = ctypes.c_int
    lib.cudaFree.argtypes = [ctypes.c_void_p]
    lib.cudaFree.restype = ctypes.c_int
    lib.cudaMemcpyAsync.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_int,
        ctypes.c_void_p,
    ]
    lib.cudaMemcpyAsync.restype = ctypes.c_int
    lib.cudaStreamCreate.argtypes = [ctypes.POINTER(ctypes.c_void_p)]
    lib.cudaStreamCreate.restype = ctypes.c_int
    lib.cudaStreamSynchronize.argtypes = [ctypes.c_void_p]
    lib.cudaStreamSynchronize.restype = ctypes.c_int
    lib.cudaStreamDestroy.argtypes = [ctypes.c_void_p]
    lib.cudaStreamDestroy.restype = ctypes.c_int


def _trt_dtype_to_numpy(dtype: Any) -> np.dtype[Any]:
    import tensorrt as trt

    mapping = {
        trt.DataType.FLOAT: np.float32,
        trt.DataType.HALF: np.float16,
        trt.DataType.INT32: np.int32,
        trt.DataType.INT64: np.int64,
        trt.DataType.INT8: np.int8,
        trt.DataType.UINT8: np.uint8,
        trt.DataType.BOOL: np.bool_,
    }
    return np.dtype(mapping.get(dtype, np.float32))


class NativeTrtRunner:
    """Thread-safe TensorRT 10/11 engine runner with reusable CUDA device buffers."""

    def __init__(self, engine_path: str | Path) -> None:
        ensure_nvidia_dlls_registered()
        import tensorrt as trt

        self.engine_path = Path(engine_path)
        if not self.engine_path.exists():
            raise FileNotFoundError(f"TensorRT engine not found: {self.engine_path}")

        self._cudart = _load_cudart()
        self._lock = threading.Lock()
        self._logger = _get_trt_logger()
        self._runtime = trt.Runtime(self._logger)
        self._engine = self._runtime.deserialize_cuda_engine(self.engine_path.read_bytes())
        if self._engine is None:
            raise RuntimeError(f"Failed to deserialize TensorRT engine: {self.engine_path}")
        self._context = self._engine.create_execution_context()
        if self._context is None:
            self._engine = None
            self._runtime = None
            raise RuntimeError(f"Failed to create TensorRT execution context: {self.engine_path}")

        self._stream = ctypes.c_void_p()
        rc = self._cudart.cudaStreamCreate(ctypes.byref(self._stream))
        if rc != 0:
            self._context = None
            self._engine = None
            self._runtime = None
            raise RuntimeError(f"cudaStreamCreate failed with error {rc}")

        self.input_names: list[str] = []
        self.output_names: list[str] = []
        self._dtypes: dict[str, np.dtype[Any]] = {}
        self._max_batches: dict[str, int] = {}
        for i in range(self._engine.num_io_tensors):
            name = self._engine.get_tensor_name(i)
            mode = self._engine.get_tensor_mode(name)
            self._dtypes[name] = _trt_dtype_to_numpy(self._engine.get_tensor_dtype(name))
            if mode == trt.TensorIOMode.INPUT:
                self.input_names.append(name)
                shape = tuple(self._engine.get_tensor_shape(name))
                if shape and shape[0] > 0:
                    self._max_batches[name] = int(shape[0])
                elif self._engine.num_optimization_profiles > 0:
                    _, _, mx = self._engine.get_tensor_profile_shape(name, 0)
                    self._max_batches[name] = int(mx[0]) if mx and mx[0] > 0 else 16
                else:
                    self._max_batches[name] = 16
            else:
                self.output_names.append(name)

        # name -> (device_ptr, allocated_bytes)
        self._buffers: dict[str, tuple[ctypes.c_void_p, int]] = {}
        self._closed = False

    @property
    def max_batch_size(self) -> int:
        if not self._max_batches:
            return 1
        return min(self._max_batches.values())

    def _ensure_buffer(self, name: str, nbytes: int) -> ctypes.c_void_p:
        req = max(16, int(nbytes))
        cur = self._buffers.get(name)
        if cur is not None and cur[1] >= req:
            return cur[0]
        if cur is not None:
            self._cudart.cudaFree(cur[0])
        ptr = ctypes.c_void_p()
        rc = self._cudart.cudaMalloc(ctypes.byref(ptr), req)
        if rc != 0:
            raise RuntimeError(f"cudaMalloc({req} bytes) for {name} failed with error {rc}")
        self._buffers[name] = (ptr, req)
        return ptr

    def _run_chunk(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        # Pin contiguous host input arrays alive until cudaStreamSynchronize completes.
        host_refs: list[np.ndarray] = []
        for name in self.input_names:
            arr = np.ascontiguousarray(inputs[name], dtype=self._dtypes[name])
            host_refs.append(arr)
            ok_shape = self._context.set_input_shape(name, tuple(arr.shape))
            if not ok_shape:
                raise ValueError(
                    f"Invalid TensorRT input shape {tuple(arr.shape)} for '{name}' in {self.engine_path.name}"
                )
            d_ptr = self._ensure_buffer(name, arr.nbytes)
            self._context.set_tensor_address(name, d_ptr.value)
            rc = self._cudart.cudaMemcpyAsync(d_ptr, arr.ctypes.data, arr.nbytes, CUDA_MEMCPY_H2D, self._stream)
            if rc != 0:
                raise RuntimeError(f"cudaMemcpyAsync H2D failed for {name}: {rc}")

        outputs: dict[str, np.ndarray] = {}
        out_ptrs: dict[str, ctypes.c_void_p] = {}
        for name in self.output_names:
            out_shape = tuple(int(d) for d in self._context.get_tensor_shape(name))
            if any(d < 0 for d in out_shape):
                raise RuntimeError(
                    f"Unresolved TensorRT output shape {out_shape} for '{name}' in {self.engine_path.name}"
                )
            out_arr = np.empty(out_shape, dtype=self._dtypes[name])
            d_ptr = self._ensure_buffer(name, out_arr.nbytes)
            self._context.set_tensor_address(name, d_ptr.value)
            outputs[name] = out_arr
            out_ptrs[name] = d_ptr

        ok = self._context.execute_async_v3(self._stream.value)
        if not ok:
            raise RuntimeError(f"TensorRT execute_async_v3 failed for {self.engine_path.name}")

        for name, out_arr in outputs.items():
            rc = self._cudart.cudaMemcpyAsync(
                out_arr.ctypes.data, out_ptrs[name], out_arr.nbytes, CUDA_MEMCPY_D2H, self._stream
            )
            if rc != 0:
                raise RuntimeError(f"cudaMemcpyAsync D2H failed for {name}: {rc}")
        rc = self._cudart.cudaStreamSynchronize(self._stream)
        if rc != 0:
            raise RuntimeError(f"cudaStreamSynchronize failed: {rc}")
        host_refs.clear()
        return outputs

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Run inference; automatically chunks along axis 0 if batch exceeds engine max_batch_size."""
        with self._lock:
            if self._closed:
                raise RuntimeError("NativeTrtRunner is closed")
            first_in = inputs[self.input_names[0]]
            batch = int(first_in.shape[0]) if first_in.ndim > 0 else 1
            max_b = self.max_batch_size
            if batch <= max_b:
                return self._run_chunk(inputs)
            chunks: list[dict[str, np.ndarray]] = []
            for start in range(0, batch, max_b):
                end = min(batch, start + max_b)
                sub = {k: v[start:end] for k, v in inputs.items()}
                chunks.append(self._run_chunk(sub))
            return {name: np.concatenate([c[name] for c in chunks], axis=0) for name in self.output_names}

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._stream.value:
                try:
                    self._cudart.cudaStreamSynchronize(self._stream)
                except Exception:
                    pass
            for ptr, _ in self._buffers.values():
                try:
                    self._cudart.cudaFree(ptr)
                except Exception:
                    pass
            self._buffers.clear()
            if self._stream.value:
                try:
                    self._cudart.cudaStreamDestroy(self._stream)
                except Exception:
                    pass
                self._stream = ctypes.c_void_p()
            # Release TensorRT context -> engine -> runtime in reverse creation order to reclaim VRAM immediately.
            self._context = None
            self._engine = None
            self._runtime = None


class OnnxGpuRunner:
    """Thread-safe ONNX Runtime CUDAExecutionProvider runner."""

    def __init__(self, onnx_path: str | Path) -> None:
        ensure_nvidia_dlls_registered()
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.onnx_path}")

        ort.set_default_logger_severity(3)
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self._session = ort.InferenceSession(
            str(self.onnx_path),
            sess_options=opts,
            providers=["CUDAExecutionProvider", "CPUExecutionProvider"],
        )
        self.input_names = [i.name for i in self._session.get_inputs()]
        self.output_names = [o.name for o in self._session.get_outputs()]
        self._lock = threading.Lock()
        first_shape = self._session.get_inputs()[0].shape
        self._static_batch = int(first_shape[0]) if (first_shape and isinstance(first_shape[0], int) and first_shape[0] > 0) else 0

    @property
    def active_providers(self) -> list[str]:
        return list(self._session.get_providers())

    def run(self, inputs: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        with self._lock:
            first_in = inputs[self.input_names[0]]
            batch = int(first_in.shape[0]) if first_in.ndim > 0 else 1
            if self._static_batch == 1 and batch > 1:
                chunks = []
                for idx in range(batch):
                    sub = {k: np.ascontiguousarray(v[idx : idx + 1], dtype=np.float32) for k, v in inputs.items()}
                    raw = self._session.run(self.output_names, sub)
                    chunks.append(dict(zip(self.output_names, raw)))
                return {name: np.concatenate([c[name] for c in chunks], axis=0) for name in self.output_names}
            feed = {k: np.ascontiguousarray(v, dtype=np.float32) for k, v in inputs.items()}
            raw = self._session.run(self.output_names, feed)
            return dict(zip(self.output_names, raw))

    def close(self) -> None:
        return


def resolve_model_path(model_path: str | Path) -> Path:
    """Resolve a model path against CWD first, then the project root if relative."""
    p = Path(model_path)
    if p.is_absolute() or p.exists():
        return p
    project_candidate = Path(__file__).resolve().parents[2] / p
    if project_candidate.exists():
        return project_candidate
    return p


def load_gpu_runner(model_path: str | Path, *, backend: str = "tensorrt") -> NativeTrtRunner | OnnxGpuRunner:
    """Load a TensorRT ``.engine`` or ONNX ``.onnx`` model cleanly for the requested backend."""
    path = resolve_model_path(model_path)
    if backend == "tensorrt":
        if path.suffix.lower() in {".engine", ".plan", ".trt"} and path.exists():
            return NativeTrtRunner(path)
        # Allow passing .onnx while sibling *_fp16.engine exists
        alt_engine = resolve_model_path(path.with_name(path.stem + "_fp16.engine"))
        if alt_engine.exists():
            return NativeTrtRunner(alt_engine)
        if path.suffix.lower() == ".onnx" and path.exists():
            return OnnxGpuRunner(path)
        raise FileNotFoundError(f"TensorRT engine not found: {path}")

    # backend == "onnx"
    if path.suffix.lower() == ".onnx" and path.exists():
        return OnnxGpuRunner(path)
    if path.suffix.lower() in {".engine", ".plan", ".trt"} and path.exists():
        return NativeTrtRunner(path)
    raise FileNotFoundError(f"ONNX model not found: {path}")
