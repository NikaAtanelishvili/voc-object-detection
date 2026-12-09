"""Load the deployed detector and run it on one image: shared by the API, the UI and the CLI (P7.8).

Everything that turns an image into a response lives here, so `vocdet predict`, the FastAPI service
and the Gradio demo return identical detections: same weights (pinned by sha256 in
configs/deploy.yaml), same preprocessing (square letterbox, OpenCV resize: ADR-016), same threshold
rule. The ONNX backend needs only onnxruntime, so the default Docker image carries no PyTorch.
"""

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np
from PIL import Image

from vocdet.config import DeployConfig
from vocdet.constants import VOC_CLASSES
from vocdet.eval.visualize import detection_texts, draw_boxes
from vocdet.inference.detector import Detector, OnnxBackend, PyTorchBackend, check_sha256

Backend = Literal["onnx", "pytorch"]
BOX_COLOR = (230, 0, 0)


def default_weights(cfg: DeployConfig, backend: Backend, repo_root: Path) -> Path:
    """The local copy of the pinned checkpoint: runs/<run_id>/weights/best.{onnx,pt}."""
    name = "best.onnx" if backend == "onnx" else "best.pt"
    return repo_root / "runs" / cfg.run_id / "weights" / name


def load_detector(cfg: DeployConfig, backend: Backend, weights: Path) -> Detector:
    """The pinned model on CPU; refuses any file whose sha256 is not the one in deploy.yaml."""
    if backend == "onnx":
        if not cfg.web_model_sha256:
            raise ValueError("configs/deploy.yaml has no web_model_sha256 for the ONNX model")
        check_sha256(weights, cfg.web_model_sha256)
        return OnnxBackend(weights, cfg.imgsz)  # resize="opencv": the evaluated preprocessing
    check_sha256(weights, cfg.weights_sha256)
    return PyTorchBackend(weights, cfg.imgsz)


def operating_threshold(cfg: DeployConfig, results_dir: Path) -> float:
    """The deployed run's F1-optimal confidence on val (scripts/operating_threshold.py)."""
    path = results_dir / "runs" / cfg.run_id / "operating_threshold.json"
    return json.loads(path.read_text())["operating_threshold"]["threshold"]


@dataclass
class DetectionResult:
    detections: list[dict]
    counts_per_class: dict[str, int]
    inference_ms: float
    image_size: dict[str, int]
    threshold: float
    backend: str

    def as_dict(self) -> dict:
        return self.__dict__.copy()


def detect(
    detector: Detector, image: Image.Image, conf: float, classes: set[int] | None
) -> DetectionResult:
    """Run the detector once and build the response: detections sorted by score, counts by class."""
    start = time.perf_counter()
    prediction = detector.predict(np.asarray(image), conf)
    inference_ms = (time.perf_counter() - start) * 1000
    detections = []
    for box, score, label in zip(
        prediction.boxes, prediction.scores, prediction.labels, strict=True
    ):
        if score < conf or (classes is not None and int(label) not in classes):
            continue
        detections.append(
            {
                "label": VOC_CLASSES[int(label)],
                "score": round(float(score), 4),
                "box_xyxy": [round(float(v), 1) for v in box],
            }
        )
    detections.sort(key=lambda d: -d["score"])
    counts: dict[str, int] = {}
    for d in detections:
        counts[d["label"]] = counts.get(d["label"], 0) + 1
    return DetectionResult(
        detections=detections,
        counts_per_class=dict(sorted(counts.items())),
        inference_ms=round(inference_ms, 1),
        image_size={"width": image.width, "height": image.height},
        threshold=conf,
        backend=detector.backend,
    )


def annotate(image: Image.Image, result: DetectionResult) -> Image.Image:
    """The image with each detection's box, class and score drawn on it."""
    labels = [VOC_CLASSES.index(d["label"]) for d in result.detections]
    scores = [d["score"] for d in result.detections]
    boxes = [d["box_xyxy"] for d in result.detections]
    return draw_boxes(image, boxes, detection_texts(labels, scores), BOX_COLOR)
