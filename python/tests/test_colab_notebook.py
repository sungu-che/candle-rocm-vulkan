from __future__ import annotations

import json
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
NOTEBOOK = REPO / "notebooks" / "colab_gpu_check.ipynb"


class ColabNotebook(unittest.TestCase):
    def test_notebook_clones_repo_and_builds(self):
        document = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        text = "\n".join(
            "".join(cell.get("source", [])) for cell in document["cells"]
        )
        self.assertIn("sungu-che/candle-rocm-vulkan.git", text)
        self.assertIn("google.colab", text)
        self.assertIn("scripts/build_and_test_python.sh", text)
        self.assertIn("candle_accel_report.json", text)
        self.assertIn("CANDLE_REPO", text)
        self.assertNotIn("HF_TOKEN", text)
        self.assertNotIn("OPENAI_API_KEY", text)


if __name__ == "__main__":
    unittest.main()