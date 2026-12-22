#!/usr/bin/env bash
# WSL2 validation for candle-accel-ffi + Python binding.
#
# Defaults to a user-space toolchain in $HOME/mamba (see docs) and an
# out-of-tree Cargo target in $HOME/candle-target, because /mnt/c is DrvFS and
# should not hold Linux build artifacts.
#
# Usage:
#   scripts/wsl2_gpu_validate.sh [--features cuda|vulkan|cuda,vulkan] \
#     [--backend auto|cuda|vulkan] [--size 1024] [--iters 20] [--no-require-gpu]
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
ENV_PREFIX="${CANDLE_ACCEL_ENV:-$HOME/mamba}"
FEATURES="${CANDLE_ACCEL_FEATURES:-cuda}"
BACKEND="${CANDLE_ACCEL_BACKEND:-auto}"
SIZE=1024
ITERS=20
REQUIRE_GPU=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --features) FEATURES="$2"; shift 2 ;;
    --backend) BACKEND="$2"; shift 2 ;;
    --size) SIZE="$2"; shift 2 ;;
    --iters) ITERS="$2"; shift 2 ;;
    --no-require-gpu) REQUIRE_GPU=0; shift ;;
    -h|--help) sed -n '2,14p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ -x "$ENV_PREFIX/bin/python" ]]; then
  export PATH="$ENV_PREFIX/bin:$PATH"
  export CUDA_PATH="${CUDA_PATH:-$ENV_PREFIX}"
  export CUDA_HOME="${CUDA_HOME:-$ENV_PREFIX}"
  if [[ -x "$ENV_PREFIX/bin/x86_64-conda-linux-gnu-g++" ]]; then
    export NVCC_CCBIN="${NVCC_CCBIN:-$ENV_PREFIX/bin/x86_64-conda-linux-gnu-g++}"
  fi
fi
if [[ -d /usr/lib/wsl/lib ]]; then
  export LIBRARY_PATH="/usr/lib/wsl/lib:${LIBRARY_PATH:-}"
  export LD_LIBRARY_PATH="/usr/lib/wsl/lib:${LD_LIBRARY_PATH:-}"
fi
if [[ -d "$ENV_PREFIX/lib" ]]; then
  export LD_LIBRARY_PATH="$ENV_PREFIX/lib:${LD_LIBRARY_PATH:-}"
fi
export CARGO_TARGET_DIR="${CARGO_TARGET_DIR:-$HOME/candle-target}"
export CUDA_COMPUTE_CAP="${CUDA_COMPUTE_CAP:-86}"
cd "$ROOT"

echo "[wsl2] features=$FEATURES backend=$BACKEND target=$CARGO_TARGET_DIR"
cargo build --release -p candle-accel-ffi --features "$FEATURES"
export CANDLE_ACCEL_LIB="$CARGO_TARGET_DIR/release/libcandle_accel_ffi.so"
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"

python -m unittest discover -s python/tests -v
python -m candle_accel info
args=(--backend "$BACKEND" --size "$SIZE" --iters "$ITERS")
if [[ "$REQUIRE_GPU" = 1 && "$BACKEND" != cpu ]]; then
  args+=(--require-gpu)
fi
python -m candle_accel benchmark "${args[@]}"