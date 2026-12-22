from __future__ import annotations

import argparse
import json
import sys

from ._ffi import CandleAccelError, backend_info, benchmark_matmul


def main() -> int:
    parser = argparse.ArgumentParser(
        prog="python -m candle_accel",
        description="CUDA/ROCm/Vulkan accelerated matmul through candle-rocm-vulkan",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("info", help="print compiled/runtime backend information")
    bench = sub.add_parser("benchmark", aliases=["bench"], help="run matmul benchmark")
    bench.add_argument("--backend", default="auto", choices=["auto", "cpu", "cuda", "rocm", "vulkan"])
    bench.add_argument("--size", type=int, default=1024, help="m=k=n when set")
    bench.add_argument("--m", type=int)
    bench.add_argument("--k", type=int)
    bench.add_argument("--n", type=int)
    bench.add_argument("--iters", type=int, default=20)
    bench.add_argument("--warmup", type=int, default=3)
    bench.add_argument("--no-verify", action="store_true")
    bench.add_argument(
        "--require-gpu",
        action="store_true",
        help="fail if the selected backend is CPU",
    )
    args = parser.parse_args()

    if args.command == "info":
        print(json.dumps({"ok": True, "result": backend_info()}, indent=2))
        return 0

    m = args.m if args.m is not None else args.size
    k = args.k if args.k is not None else m
    n = args.n if args.n is not None else m
    try:
        report = benchmark_matmul(
            backend=args.backend,
            m=m,
            k=k,
            n=n,
            iters=args.iters,
            warmup=args.warmup,
            verify=not args.no_verify,
        )
    except CandleAccelError as exc:
        print(json.dumps({"ok": False, "error": str(exc)}, indent=2))
        return 1
    if args.require_gpu and report.get("backend") == "cpu":
        print(
            json.dumps(
                {"ok": False, "error": "GPU required but auto selected CPU", "result": report},
                indent=2,
            )
        )
        return 2
    print(json.dumps({"ok": True, "result": report}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())