"""ctypes binding for the candle-accel-ffi cdylib.

Build the library first:

    cargo build --release -p candle-accel-ffi --features cuda

Then either set ``CANDLE_ACCEL_LIB`` or rely on the repository
``target/release`` lookup.
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any

# Vulkan's heuristic keeps some discrete GPUs on the CPU path.  The benchmark
# and Python API are meant to measure GPU execution, so force native kernels
# unless the caller explicitly overrides the upstream switch.
os.environ.setdefault("CANDLE_VULKAN_NATIVE", "1")


class CandleAccelError(RuntimeError):
    """Raised when the native library or a backend fails."""


def _library_candidates() -> list[Path]:
    names = {
        "win32": "candle_accel_ffi.dll",
        "darwin": "libcandle_accel_ffi.dylib",
    }
    name = names.get(sys.platform, "libcandle_accel_ffi.so")
    candidates: list[Path] = []
    env = os.environ.get("CANDLE_ACCEL_LIB")
    if env:
        candidates.append(Path(env))
    package_dir = Path(__file__).resolve().parent
    candidates.append(package_dir / "lib" / name)
    repo_root = package_dir.parents[1]
    candidates.append(repo_root / "target" / "release" / name)
    candidates.append(repo_root / "target" / "debug" / name)
    return candidates


def library_path() -> Path | None:
    for candidate in _library_candidates():
        if candidate.is_file():
            return candidate
    return None


def _load() -> ctypes.CDLL:
    path = library_path()
    if path is None:
        searched = ", ".join(str(path) for path in _library_candidates())
        raise CandleAccelError(
            "candle-accel-ffi library not found. Build it with "
            "`cargo build --release -p candle-accel-ffi --features cuda` "
            f"(or rocm/vulkan) and set CANDLE_ACCEL_LIB. Searched: {searched}"
        )
    try:
        return ctypes.CDLL(str(path))
    except OSError as exc:
        raise CandleAccelError(f"failed to load {path}: {exc}") from exc


_lib = _load()
_lib.candle_accel_free_string.argtypes = [ctypes.c_void_p]
_lib.candle_accel_free_string.restype = None
_lib.candle_accel_version.argtypes = []
_lib.candle_accel_version.restype = ctypes.c_void_p
_lib.candle_accel_backend_info_json.argtypes = []
_lib.candle_accel_backend_info_json.restype = ctypes.c_void_p
_lib.candle_accel_benchmark_json.argtypes = [
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_int,
]
_lib.candle_accel_benchmark_json.restype = ctypes.c_void_p
_lib.candle_accel_matmul_f32.argtypes = [
    ctypes.c_char_p,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.POINTER(ctypes.c_float),
    ctypes.c_size_t,
    ctypes.c_size_t,
    ctypes.c_int,
    ctypes.POINTER(ctypes.c_double),
    ctypes.POINTER(ctypes.c_double),
]
_lib.candle_accel_matmul_f32.restype = ctypes.c_void_p


def _take_string(ptr: int | None) -> str | None:
    if not ptr:
        return None
    try:
        return ctypes.string_at(ptr).decode("utf-8")
    finally:
        _lib.candle_accel_free_string(ptr)


def version() -> str:
    return _take_string(_lib.candle_accel_version()) or ""


def backend_info() -> dict[str, Any]:
    payload = json.loads(_take_string(_lib.candle_accel_backend_info_json()) or "{}")
    if not payload.get("ok"):
        raise CandleAccelError(payload.get("error", "backend_info failed"))
    return payload["result"]


def available_backends() -> list[str]:
    return [
        name
        for name, info in backend_info().get("backends", {}).items()
        if info.get("available")
    ]


def require_backend(name: str) -> None:
    info = backend_info().get("backends", {}).get(name)
    if not info or not info.get("available"):
        detail = info.get("error") if isinstance(info, dict) else None
        raise CandleAccelError(
            f"backend {name!r} is not available"
            + (f": {detail}" if detail else "")
        )


def _numpy():
    try:
        import numpy as np
    except ImportError as exc:  # pragma: no cover - depends on environment
        raise CandleAccelError("numpy is required for matmul") from exc
    return np


def matmul_with_report(
    a: Any,
    b: Any,
    *,
    backend: str = "auto",
    iters: int = 1,
    warmup: int = 0,
    verify: bool = True,
) -> tuple[Any, dict[str, Any]]:
    np = _numpy()
    lhs = np.ascontiguousarray(a, dtype=np.float32)
    rhs = np.ascontiguousarray(b, dtype=np.float32)
    if lhs.ndim != 2 or rhs.ndim != 2:
        raise CandleAccelError("matmul expects two 2-D arrays")
    if lhs.shape[1] != rhs.shape[0]:
        raise CandleAccelError(f"shape mismatch: {lhs.shape} @ {rhs.shape}")
    m, k = lhs.shape
    n = rhs.shape[1]
    out = np.empty((m, n), dtype=np.float32)
    elapsed = ctypes.c_double(0.0)
    max_error = ctypes.c_double(float("nan"))
    error_ptr = _lib.candle_accel_matmul_f32(
        backend.encode("utf-8"),
        m,
        k,
        n,
        lhs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        rhs.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        out.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
        max(1, int(iters)),
        max(0, int(warmup)),
        1 if verify else 0,
        ctypes.byref(elapsed),
        ctypes.byref(max_error),
    )
    error = _take_string(error_ptr)
    if error:
        raise CandleAccelError(error)
    actual_backend = (
        backend_info().get("auto_backend", "cpu")
        if backend == "auto"
        else backend
    )
    report = {
        "requested_backend": backend,
        "backend": actual_backend,
        "m": m,
        "k": k,
        "n": n,
        "iters": max(1, int(iters)),
        "warmup": max(0, int(warmup)),
        "elapsed_ms_per_iter": elapsed.value,
        "max_abs_err": None if not verify else max_error.value,
        "verified": bool(verify and max_error.value <= 1e-3),
    }
    return out, report


def matmul(a: Any, b: Any, *, backend: str = "auto", verify: bool = True) -> Any:
    """Return an accelerated f32 matmul result as a numpy array."""
    out, _ = matmul_with_report(a, b, backend=backend, verify=verify)
    return out


def benchmark_matmul(
    *,
    backend: str = "auto",
    m: int = 1024,
    k: int | None = None,
    n: int | None = None,
    iters: int = 20,
    warmup: int = 3,
    verify: bool = True,
) -> dict[str, Any]:
    """Run the deterministic native benchmark and return its report."""
    k = m if k is None else k
    n = m if n is None else n
    payload = json.loads(
        _take_string(
            _lib.candle_accel_benchmark_json(
                backend.encode("utf-8"),
                int(m),
                int(k),
                int(n),
                max(1, int(iters)),
                max(0, int(warmup)),
                1 if verify else 0,
            )
        )
        or "{}"
    )
    if not payload.get("ok"):
        raise CandleAccelError(payload.get("error", "benchmark failed"))
    return payload["result"]