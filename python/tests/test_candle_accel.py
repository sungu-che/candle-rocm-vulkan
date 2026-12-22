from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

PYTHON_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PYTHON_DIR))

try:
    import candle_accel  # noqa: E402
except Exception as exc:  # pragma: no cover - depends on build
    candle_accel = None
    IMPORT_ERROR = exc
else:
    IMPORT_ERROR = None


@unittest.skipIf(candle_accel is None, f"candle_accel unavailable: {IMPORT_ERROR}")
class CandleAccelPython(unittest.TestCase):
    def test_backend_info(self):
        info = candle_accel.backend_info()
        self.assertEqual(info["schema"], "candle_accel_backend_info_v1")
        self.assertTrue(info["backends"]["cpu"]["available"])
        self.assertIn("cuda", info["compiled_features"])
        self.assertIn("rocm", info["compiled_features"])
        self.assertIn("vulkan", info["compiled_features"])

    def test_cpu_matmul_matches_numpy(self):
        rng = np.random.default_rng(7)
        a = rng.standard_normal((64, 48), dtype=np.float32)
        b = rng.standard_normal((48, 32), dtype=np.float32)
        actual = candle_accel.matmul(a, b, backend="cpu")
        expected = a @ b
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)

    def test_cpu_benchmark(self):
        report = candle_accel.benchmark_matmul(
            backend="cpu", m=64, k=48, n=32, iters=3, warmup=1
        )
        self.assertEqual(report["backend"], "cpu")
        self.assertTrue(report["verified"])
        self.assertLess(report["max_abs_err"], 1e-3)
        self.assertGreater(report["gflops"], 0.0)

    def test_available_gpu_backends_match_numpy(self):
        gpu_backends = [
            name for name in candle_accel.available_backends() if name != "cpu"
        ]
        if not gpu_backends:
            self.skipTest("no GPU backend available")
        rng = np.random.default_rng(11)
        a = rng.standard_normal((64, 48), dtype=np.float32)
        b = rng.standard_normal((48, 32), dtype=np.float32)
        expected = a @ b
        for backend in gpu_backends:
            with self.subTest(backend=backend):
                actual, report = candle_accel.matmul_with_report(
                    a, b, backend=backend, verify=True
                )
                np.testing.assert_allclose(actual, expected, rtol=2e-3, atol=2e-4)
                self.assertTrue(report["verified"])
                self.assertLess(report["max_abs_err"], 1e-3)


if __name__ == "__main__":
    unittest.main()