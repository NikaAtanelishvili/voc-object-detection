"""vocdet predict (inference/batch.py): outputs, skipped files, class filter, CLI wiring (P7.8)."""

import csv
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import vocdet.inference.service as service
from vocdet.cli import main
from vocdet.constants import VOC_CLASSES
from vocdet.eval.schema import Prediction
from vocdet.inference.batch import image_files, predict_folder

DOG, CAT = VOC_CLASSES.index("dog"), VOC_CLASSES.index("cat")


class FakeDetector:
    backend = "fake"
    imgsz = 640

    def predict(self, image: np.ndarray, conf: float) -> Prediction:
        boxes = np.array([[1, 2, 30, 40], [5, 5, 20, 20], [0, 0, 10, 10]], np.float32)
        scores = np.array([0.9, 0.6, 0.3], np.float32)
        keep = scores >= conf
        return Prediction("image", boxes[keep], scores[keep], np.array([DOG, CAT, CAT])[keep])


@pytest.fixture
def images(tmp_path: Path) -> Path:
    folder = tmp_path / "images"
    folder.mkdir()
    Image.new("RGB", (64, 48), (10, 20, 30)).save(folder / "b.png")
    Image.new("RGB", (80, 60), (10, 20, 30)).save(folder / "a.jpg")
    (folder / "broken.jpg").write_bytes(b"not a jpeg")
    (folder / "notes.txt").write_text("ignored")
    (folder / "sub").mkdir()
    Image.new("RGB", (8, 8)).save(folder / "sub" / "nested.png")  # not recursive
    return folder


def test_image_files_are_sorted_and_not_recursive(images: Path) -> None:
    assert [p.name for p in image_files(images)] == ["a.jpg", "b.png", "broken.jpg"]


def test_predict_folder_writes_annotated_images_json_and_csv(images: Path, tmp_path: Path) -> None:
    out = tmp_path / "out"
    summary = predict_folder(FakeDetector(), images, out, conf=0.5, model="E_test_run")
    assert sorted(p.name for p in (out / "annotated").iterdir()) == ["a.png", "b.png"]
    assert Image.open(out / "annotated" / "a.png").size == (80, 60)
    saved = json.loads((out / "detections.json").read_text())
    assert saved == summary and saved["threshold"] == 0.5 and saved["backend"] == "fake"
    assert [i["file"] for i in saved["images"]] == ["a.jpg", "b.png"]
    assert saved["skipped"][0]["file"] == "broken.jpg"
    assert [d["score"] for d in saved["images"][0]["detections"]] == [0.9, 0.6]  # 0.3 < conf
    with (out / "detections.csv").open() as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 4 and rows[0] == {
        "file": "a.jpg", "label": "dog", "score": "0.9",
        "x1": "1.0", "y1": "2.0", "x2": "30.0", "y2": "40.0",
    }  # fmt: skip


def test_class_filter(images: Path, tmp_path: Path) -> None:
    summary = predict_folder(FakeDetector(), images, tmp_path / "out", conf=0.1, classes={CAT})
    assert {d["label"] for i in summary["images"] for d in i["detections"]} == {"cat"}


def test_cli_uses_the_deployed_detector_and_operating_threshold(
    images: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    calls = {}

    def fake_load(cfg, backend, weights):
        calls["backend"], calls["weights"] = backend, weights
        return FakeDetector()

    monkeypatch.setattr(service, "load_detector", fake_load)
    monkeypatch.setattr(service, "operating_threshold", lambda cfg, results_dir: 0.5)
    out = tmp_path / "out"
    assert main(["predict", "--images", str(images), "--out", str(out), "--classes", "dog"]) == 0
    assert calls["backend"] == "onnx" and calls["weights"].name == "best.onnx"  # the defaults
    saved = json.loads((out / "detections.json").read_text())
    assert saved["threshold"] == 0.5 and saved["classes"] == [DOG]


def test_cli_rejects_unknown_classes(images: Path, tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        main(["predict", "--images", str(images), "--out", str(tmp_path), "--classes", "unicorn"])
