"""What the API and the UI share: image decoding, one detection call, and drawing (Phase 7).

Both front ends call the same functions, so the demo shows exactly what the API returns. Errors are
raised as specific exceptions that app/main.py turns into HTTP status codes.
"""

import io
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, UnidentifiedImageError

from vocdet.config import DeployConfig
from vocdet.constants import VOC_CLASSES
from vocdet.eval.visualize import detection_texts, draw_boxes
from vocdet.inference.detector import Detector

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}
BOX_COLOR = (230, 0, 0)


class UnsupportedImageTypeError(ValueError):
    """The upload is not JPEG, PNG or WebP (HTTP 415)."""


class ImageTooLargeError(ValueError):
    """The upload exceeds MAX_UPLOAD_BYTES (HTTP 413)."""


class UndecodableImageError(ValueError):
    """The bytes do not decode as the declared image type (HTTP 400)."""


class UnknownClassError(ValueError):
    """A class filter names something that is not a VOC class (HTTP 422)."""


def decode_upload(data: bytes, content_type: str | None) -> Image.Image:
    """Validate an upload and return it as an RGB image."""
    if content_type not in ALLOWED_TYPES:
        raise UnsupportedImageTypeError(
            f"Unsupported type {content_type!r}; send JPEG, PNG or WebP"
        )
    if len(data) > MAX_UPLOAD_BYTES:
        raise ImageTooLargeError(f"Image is {len(data)} bytes; the limit is {MAX_UPLOAD_BYTES}")
    try:
        image = Image.open(io.BytesIO(data))
        image.load()
    except (UnidentifiedImageError, OSError) as error:
        raise UndecodableImageError(f"Could not decode the image: {error}") from error
    if image.format != ALLOWED_TYPES[content_type]:
        raise UndecodableImageError(f"Declared {content_type} but the data is {image.format}")
    return image.convert("RGB")


def parse_classes(classes: list[str] | None) -> set[int] | None:
    """VOC class names (repeated or comma-separated) → class indices; None means all classes."""
    if not classes:
        return None
    names = [name.strip() for item in classes for name in item.split(",") if name.strip()]
    unknown = sorted(set(names) - set(VOC_CLASSES))
    if unknown:
        raise UnknownClassError(f"Unknown classes {unknown}; valid: {', '.join(VOC_CLASSES)}")
    return {VOC_CLASSES.index(name) for name in names}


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


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


def operating_threshold(cfg: DeployConfig, results_dir: Path) -> float:
    """The deployed run's F1-optimal confidence on val (scripts/operating_threshold.py)."""
    path = results_dir / "runs" / cfg.run_id / "operating_threshold.json"
    return json.loads(path.read_text())["operating_threshold"]["threshold"]


def model_info(cfg: DeployConfig, results_dir: Path, backend: str) -> dict:
    """What /model-info reports, read from the deployed run's results files (no typed numbers)."""
    run_dir = results_dir / "runs" / cfg.run_id
    val = json.loads((run_dir / "metrics.json").read_text())
    info = {
        "exp_id": cfg.exp_id,
        "run_id": cfg.run_id,
        "classes": list(VOC_CLASSES),
        "backend": backend,
        "imgsz": cfg.imgsz,
        "operating_threshold": operating_threshold(cfg, results_dir),
        "val_metrics": {"map50": val["map50"], "map50_95": val["map50_95"]},
        "weights": {"repo": cfg.hub_repo, "file": cfg.hub_filename, "revision": cfg.hub_revision},
    }
    test_file = run_dir / "metrics_test.json"
    if test_file.exists():
        test = json.loads(test_file.read_text())
        info["test_metrics"] = {"map50": test["map50"], "map50_95": test["map50_95"]}
    return info
