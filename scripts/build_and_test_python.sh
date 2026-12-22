#!/usr/bin/env bash
# Build candle-accel-ffi and verify the Python binding on Linux/macOS.
#
# Usage:
#   scripts/build_and_test_python.sh [--features cuda|rocm|vulkan|""] [--output report.json]
#
# With no --features, the script selects CUDA when nvcc/nvidia-smi is present,
# ROCm when hipcc/rocminfo is present, and Vulkan when a loader is present.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
FEATURES="${CANDLE_ACCEL_FEATURES:-}"
OUTPUT="${CANDLE_ACCEL_REPORT:-$ROOT/candle_accel_report.json}"
AUTO_FEATURES=1
while [[ $# -gt 0 ]]; do
  case "$1" in
    --features) FEATURES="$2"; AUTO_FEATURES=0; shift 2 ;;
    --output) OUTPUT="$2"; shift 2 ;;
    -h|--help)
      sed -n '2,12p' "$0"; exit 0 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if [[ "$AUTO_FEATURES" = 1 && -z "$FEATURES" ]]; then
  features=()
  if command -v nvcc >/dev/null 2>&1 || command -v nvidia-smi >/dev/null 2>&1; then
    features+=("cuda")
  elif command -v hipcc >/dev/null 2>&1 || command -v rocminfo >/dev/null 2>&1; then
    features+=("rocm")
  fi
  if command -v vulkaninfo >/dev/null 2>&1 || \
     { command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q libvulkan.so; }; then
    features+=("vulkan")
  fi
  FEATURES="$(IFS=,; echo "${features[*]}")"
fi

PYTHON="${PYTHON:-python3}"
command -v "$PYTHON" >/dev/null 2>&1 || PYTHON=python

echo "[candle-accel] features=${FEATURES:-cpu}"
if [[ -n "$FEATURES" ]]; then
  cargo build --release -p candle-accel-ffi --features "$FEATURES"
else
  cargo build --release -p candle-accel-ffi
fi

case "$(uname -s)" in
  Darwin) LIB="$ROOT/target/release/libcandle_accel_ffi.dylib" ;;
  MINGW*|MSYS*|CYGWIN*) LIB="$ROOT/target/release/candle_accel_ffi.dll" ;;
  *) LIB="$ROOT/target/release/libcandle_accel_ffi.so" ;;
esac
export CANDLE_ACCEL_LIB="$LIB"
export PYTHONPATH="$ROOT/python${PYTHONPATH:+:$PYTHONPATH}"

"$PYTHON" -m unittest discover -s python/tests -v
"$PYTHON" -m candle_accel info > "$OUTPUT.info.json"
cat "$OUTPUT.info.json"
if [[ -n "$FEATURES" ]]; then
  "$PYTHON" -m candle_accel benchmark --backend auto --size 1024 --iters 20 \
    --require-gpu > "$OUTPUT"
else
  "$PYTHON" -m candle_accel benchmark --backend cpu --size 512 --iters 10 > "$OUTPUT"
fi
cat "$OUTPUT"
echo "[candle-accel] report: $OUTPUT"