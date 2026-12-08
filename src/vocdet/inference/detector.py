"""One inference interface for every way of running the deployed model (P6.2).

The service only talks to a `Detector`: give it an RGB image and a confidence floor, get back a
`Prediction` with VOC class indices, exactly the schema the evaluator scores. Phase 7 ships the
PyTorch backend only (reordered plan, DEVIATIONS 2026-11-06); Phase 6 adds ONNX and OpenVINO
backends behind the same interface, so the app does not change.
"""

import hashlib
from pathlib import Path
from typing import Protocol

import numpy as np

from vocdet.eval.predict import MAX_DETECTIONS, MODEL_MAX_DET, build_class_map, to_voc_prediction
from vocdet.eval.schema import Prediction


class Detector(Protocol):
    backend: str
    imgsz: int

    def predict(self, image: np.ndarray, conf: float) -> Prediction:
        """Detections with score >= conf on an HxWx3 uint8 RGB image, boxes in its pixels."""
        ...


class WeightsMismatchError(RuntimeError):
    """The weights file is not the pinned checkpoint (configs/deploy.yaml weights_sha256)."""


def check_sha256(path: Path, expected: str) -> None:
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest != expected:
        raise WeightsMismatchError(f"{path} has sha256 {digest}, expected {expected}")


class PyTorchBackend:
    """Ultralytics YOLO on CPU, with the same class mapping and top-100 cut as predict_yolo."""

    backend = "pytorch"

    def __init__(self, weights: Path, imgsz: int = 640, device: str = "cpu") -> None:
        from ultralytics import YOLO  # heavy import, only when a real model is loaded

        self.model = YOLO(str(weights))
        self.imgsz = imgsz
        self.device = device
        # E6 weights carry COCO-spelled names (ADR-015); build_class_map maps them back to VOC.
        self.class_map = build_class_map(self.model.names)

    def predict(self, image: np.ndarray, conf: float) -> Prediction:
        # Ultralytics reads numpy arrays as BGR (OpenCV order), like the files predict_yolo passes.
        bgr = np.ascontiguousarray(image[:, :, ::-1])
        result = self.model.predict(
            bgr, conf=conf, max_det=MODEL_MAX_DET, imgsz=self.imgsz, device=self.device,
            rect=False, verbose=False,  # square letterbox, exactly as evaluated (ADR-016)
        )[0]  # fmt: skip
        return to_voc_prediction(
            "image",
            result.boxes.xyxy.cpu().numpy(),
            result.boxes.conf.cpu().numpy(),
            result.boxes.cls.cpu().numpy().astype(np.int64),
            self.class_map,
            MAX_DETECTIONS,
        )
