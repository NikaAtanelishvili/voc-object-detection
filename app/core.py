"""What the API and the UI share on top of vocdet.inference.service: upload validation (Phase 7).

The detection call and drawing live in vocdet.inference.service, used by the API, the UI and the
`vocdet predict` CLI alike, so all three return exactly the same detections. Errors are raised as
specific exceptions that app/main.py turns into HTTP status codes.
"""

import io
import json
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from vocdet.config import DeployConfig
from vocdet.constants import VOC_CLASSES
from vocdet.inference.service import operating_threshold

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
ALLOWED_TYPES = {"image/jpeg": "JPEG", "image/png": "PNG", "image/webp": "WEBP"}


class UnsupportedImageTypeError(ValueError):
    """The upload is not JPEG, PNG or WebP (HTTP 415)."""


class ImageTooLargeError(ValueError):
    """The upload exceeds MAX_UPLOAD_BYTES (HTTP 413)."""


class UndecodableImageError(ValueError):
    """The bytes do not decode as the declared image type (HTTP 400)."""


class UnknownClassError(ValueError):
    """A class filter names something that is not a VOC class (HTTP 422)."""


class WrongBackendError(ValueError):
    """The request asks for a backend this server does not run (HTTP 422)."""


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


def png_bytes(image: Image.Image) -> bytes:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return buffer.getvalue()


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
