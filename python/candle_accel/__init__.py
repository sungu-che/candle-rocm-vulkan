"""Python access to candle-rocm-vulkan CUDA/ROCm/Vulkan acceleration.

The native library is loaded through ctypes.  It must be built from the
repository root, for example:

    cargo build --release -p candle-accel-ffi --features cuda

Set ``CANDLE_ACCEL_LIB`` to the resulting cdylib when it is not in
``target/release`` or ``target/debug``.
"""

from ._ffi import (
    CandleAccelError,
    available_backends,
    backend_info,
    benchmark_matmul,
    library_path,
    matmul,
    matmul_with_report,
    require_backend,
    version,
)

__all__ = [
    "CandleAccelError",
    "available_backends",
    "backend_info",
    "benchmark_matmul",
    "library_path",
    "matmul",
    "matmul_with_report",
    "require_backend",
    "version",
]

__version__ = "0.1.0"