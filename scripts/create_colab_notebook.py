#!/usr/bin/env python3
"""Generate a self-cloning Colab notebook for candle-accel-ffi."""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "notebooks" / "colab_gpu_check.ipynb"


def notebook(cells: list[tuple[str, str]]) -> dict:
    return {
        "cells": [
            {
                "cell_type": kind,
                "metadata": {},
                "source": [line + "\n" for line in source.splitlines()],
                **(
                    {"outputs": [], "execution_count": None}
                    if kind == "code"
                    else {}
                ),
            }
            for kind, source in cells
        ],
        "metadata": {
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {"name": "python", "version": "3"},
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


CELLS = [
    (
        "markdown",
        "# candle-rocm-vulkan · GPU backend check\n\n"
        "이 노트북은 저장소를 `/content/work/candle-rocm-vulkan`에 자동 clone하고, "
        "CUDA/ROCm/Vulkan 백엔드를 빌드한 뒤 `candle_accel` Python 바인딩으로 "
        "matmul을 검증한다. 결과는 환경 게이트이며 벤치마크 점수가 아니다.",
    ),
    (
        "code",
        """import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ.get('CANDLE_REPO', '/content/work/candle-rocm-vulkan'))
if not (REPO / '.git').is_dir():
    REPO.parent.mkdir(parents=True, exist_ok=True)
    try:
        from google.colab import github
        github.clone_repo(
            'sungu-che/candle-rocm-vulkan', str(REPO), branch='master'
        )
    except Exception:
        subprocess.run(
            [
                'git', 'clone', '--branch', 'master',
                'https://github.com/sungu-che/candle-rocm-vulkan.git',
                str(REPO),
            ],
            check=True,
        )
os.chdir(REPO)

if shutil.which('cargo') is None:
    subprocess.run(
        'curl --proto "=https" --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y',
        shell=True,
        check=True,
    )
    os.environ['PATH'] = str(Path.home() / '.cargo/bin') + ':' + os.environ['PATH']
subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'numpy'], check=True)
print('repo:', REPO)
""",
    ),
    (
        "code",
        """import os
import shutil
import subprocess
from pathlib import Path

features = []
if shutil.which('nvidia-smi') or shutil.which('nvcc'):
    features.append('cuda')
if shutil.which('rocminfo') or shutil.which('hipcc') or Path('/opt/rocm').is_dir():
    features.append('rocm')
if os.environ.get('CANDLE_ENABLE_VULKAN') == '1':
    features.append('vulkan')
feature_arg = ','.join(features)
command = ['bash', 'scripts/build_and_test_python.sh']
if feature_arg:
    command += ['--features', feature_arg]
print('build command:', ' '.join(command))
subprocess.run(command, cwd=REPO, check=True)
""",
    ),
    (
        "code",
        """import json
from pathlib import Path

info_path = REPO / 'candle_accel_report.json.info.json'
report_path = REPO / 'candle_accel_report.json'
info = json.loads(info_path.read_text()) if info_path.exists() else {}
report = json.loads(report_path.read_text()) if report_path.exists() else {}
print(json.dumps({'info': info, 'benchmark': report}, indent=2))

# Drive가 마운트되어 있으면 결과를 보존한다.
drive = Path('/content/drive/MyDrive')
if drive.is_dir():
    out = drive / 'candle-accel-reports'
    out.mkdir(parents=True, exist_ok=True)
    if report_path.exists():
        (out / report_path.name).write_text(report_path.read_text())
    if info_path.exists():
        (out / info_path.name).write_text(info_path.read_text())
    print('saved to', out)
""",
    ),
]


def main() -> None:
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(
        json.dumps(notebook(CELLS), ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()