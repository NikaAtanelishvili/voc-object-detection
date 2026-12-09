"""inference/detector.py: pinned weights are checked, and the backend matches the evaluated path."""

from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from vocdet.eval.predict import SCORE_THRESHOLD, predict_yolo
from vocdet.inference.detector import PyTorchBackend, WeightsMismatchError, check_sha256

REPO_ROOT = Path(__file__).resolve().parents[1]
COCO_WEIGHTS = REPO_ROOT / "yolo26n.pt"  # downloaded locally by Ultralytics; absent in CI


def test_check_sha256_refuses_other_weights(tmp_path: Path) -> None:
    weights = tmp_path / "best.pt"
    weights.write_bytes(b"not the pinned checkpoint")
    with pytest.raises(WeightsMismatchError, match="expected"):
        check_sha256(weights, "0" * 64)


@pytest.mark.skipif(not COCO_WEIGHTS.exists(), reason="needs yolo26n.pt (local only)")
def test_backend_on_an_rgb_array_matches_predict_yolo_on_the_file() -> None:
    from ultralytics import YOLO

    paths = sorted((REPO_ROOT / "app" / "examples").glob("*.jpg"))[:3]
    reference = predict_yolo(YOLO(str(COCO_WEIGHTS)), paths, imgsz=640, batch=2, device="cpu")
    assert sum(len(r.scores) for r in reference) > 0
    backend = PyTorchBackend(COCO_WEIGHTS, imgsz=640)
    for path, ref in zip(paths, reference, strict=True):
        got = backend.predict(np.asarray(Image.open(path).convert("RGB")), SCORE_THRESHOLD)
        assert got.labels.tolist() == ref.labels.tolist()
        np.testing.assert_allclose(got.boxes, ref.boxes, atol=0.01)
        np.testing.assert_allclose(got.scores, ref.scores, atol=0.01)
