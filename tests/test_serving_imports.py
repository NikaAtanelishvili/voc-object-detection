"""The ONNX serving path must not import PyTorch: the default Docker image does not install it.

Checked in a fresh interpreter, because this test session itself has torch loaded already.
"""

import subprocess
import sys
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
HEAVY = ("torch", "torchvision", "ultralytics", "torchmetrics", "pycocotools")


@pytest.mark.parametrize(
    "module", ["app.main", "vocdet.inference.service", "vocdet.inference.batch"]
)
def test_module_imports_no_training_stack(module: str) -> None:
    code = (
        f"import sys, importlib; importlib.import_module({module!r}); "
        f"print([m for m in {HEAVY!r} if m in sys.modules])"
    )
    out = subprocess.run(
        [sys.executable, "-c", code], cwd=REPO_ROOT, capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout + out.stderr
