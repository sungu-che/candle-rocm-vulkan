# candle-accel Python binding

`candle_accel` loads the `candle-accel-ffi` cdylib with `ctypes`.  It exposes
backend discovery, a numpy-compatible f32 matmul, and a deterministic matmul
benchmark.  It does not require PyTorch or a Python wheel of candle.

## Build

From the repository root, build the backend you want:

```bash
# NVIDIA CUDA (Colab GPU runtime)
cargo build --release -p candle-accel-ffi --features cuda

# AMD ROCm/HIP
cargo build --release -p candle-accel-ffi --features rocm

# Vulkan (NVIDIA/AMD/Intel; no SDK required at run time)
cargo build --release -p candle-accel-ffi --features vulkan

# CPU-only fallback
cargo build --release -p candle-accel-ffi
```

The loader looks at `CANDLE_ACCEL_LIB`, then `target/release` and
`target/debug` next to the repository root.

## Use

```bash
export PYTHONPATH="$PWD/python"
export CANDLE_ACCEL_LIB="$PWD/target/release/libcandle_accel_ffi.so"

python -m candle_accel info
python -m candle_accel benchmark --backend auto --size 1024 --iters 20
python -m candle_accel benchmark --backend cuda --size 2048 --iters 50 --require-gpu
```

```python
import numpy as np
import candle_accel

print(candle_accel.backend_info())
a = np.random.default_rng(0).standard_normal((512, 512), dtype=np.float32)
b = np.random.default_rng(1).standard_normal((512, 512), dtype=np.float32)
c = candle_accel.matmul(a, b, backend="auto")
report = candle_accel.benchmark_matmul(backend="auto", m=1024, iters=20)
assert report["max_abs_err"] < 1e-3
```

## Notes

- `CANDLE_VULKAN_NATIVE=1` is set by default so a discrete Vulkan GPU is not
  silently kept on the CPU heuristic.  Set it to `0` before import to restore
  the upstream heuristic.
- The benchmark verifies GPU output against the CPU reference unless
  `verify=False`/`--no-verify` is used.
- `max_abs_err` for f32 matmul is expected to be below `1e-3`; this is a
  correctness gate, while GFLOPS is a performance measurement.
- CUDA, ROCm and Vulkan each require the corresponding driver/runtime on the
  host.  The Python layer does not bundle those drivers.