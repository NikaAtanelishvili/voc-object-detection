"""inference/service.py: pinned weights per backend, and ONNX equal to PyTorch on real images."""

from pathlib import Path

import pytest
from PIL import Image

from vocdet.config import DeployConfig, load_job_config
from vocdet.inference.detector import WeightsMismatchError
from vocdet.inference.service import default_weights, detect, load_detector

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = load_job_config(REPO_ROOT / "configs" / "deploy.yaml", DeployConfig)
EXAMPLES = sorted((REPO_ROOT / "app" / "examples").glob("*.jpg"))
HAVE_WEIGHTS = all(default_weights(CFG, b, REPO_ROOT).exists() for b in ("onnx", "pytorch"))


@pytest.mark.parametrize("backend", ["onnx", "pytorch"])
def test_load_detector_refuses_unpinned_weights(backend: str, tmp_path: Path) -> None:
    weights = tmp_path / "model.bin"
    weights.write_bytes(b"not the pinned checkpoint")
    with pytest.raises(WeightsMismatchError):
        load_detector(CFG, backend, weights)


@pytest.mark.skipif(not HAVE_WEIGHTS, reason="needs runs/<run_id>/weights (local only)")
def test_onnx_and_pytorch_give_the_same_detections() -> None:
    onnx = load_detector(CFG, "onnx", default_weights(CFG, "onnx", REPO_ROOT))
    torch = load_detector(CFG, "pytorch", default_weights(CFG, "pytorch", REPO_ROOT))
    for path in EXAMPLES:
        image = Image.open(path).convert("RGB")
        a, b = detect(onnx, image, 0.05, None), detect(torch, image, 0.05, None)
        assert [d["label"] for d in a.detections] == [d["label"] for d in b.detections], path.name
        for x, y in zip(a.detections, b.detections, strict=True):
            assert x["score"] == pytest.approx(y["score"], abs=1e-3)
            assert x["box_xyxy"] == pytest.approx(y["box_xyxy"], abs=0.2)
