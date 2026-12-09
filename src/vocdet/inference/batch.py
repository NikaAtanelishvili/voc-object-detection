"""Batch prediction on a folder of new images: `vocdet predict` (P7.8).

Each image goes through vocdet.inference.service.detect, the same call the API and the demo make, so
the detections are identical to the service's for the same image and threshold (ADR-016). Output:
- <out>/annotated/<name>.png, the image with boxes, classes and scores;
- <out>/detections.json, per image: size, inference time, detections; plus the settings used;
- <out>/detections.csv, one row per detection: file,label,score,x1,y1,x2,y2.
Images that cannot be decoded are skipped and listed under "skipped" in the JSON, with the reason.
"""

import csv
import json
import logging
from pathlib import Path

from PIL import Image, UnidentifiedImageError

from vocdet.inference.detector import Detector
from vocdet.inference.service import annotate, detect

logger = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def image_files(folder: Path) -> list[Path]:
    """Images directly in folder (not recursive), in name order."""
    if not folder.is_dir():
        raise NotADirectoryError(f"{folder} is not a folder")
    return sorted(p for p in folder.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)


def predict_folder(
    detector: Detector,
    images_dir: Path,
    out_dir: Path,
    conf: float,
    classes: set[int] | None = None,
    model: str = "",
) -> dict:
    """Detect objects in every image of images_dir and write the three outputs; return the JSON."""
    annotated_dir = out_dir / "annotated"
    annotated_dir.mkdir(parents=True, exist_ok=True)
    results, skipped, rows = [], [], []
    for path in image_files(images_dir):
        try:
            image = Image.open(path)
            image.load()
        except (UnidentifiedImageError, OSError) as error:
            logger.warning("Skipping %s: %s", path.name, error)
            skipped.append({"file": path.name, "reason": str(error)})
            continue
        image = image.convert("RGB")
        result = detect(detector, image, conf, classes)
        annotate(image, result).save(annotated_dir / f"{path.stem}.png")
        results.append(
            {
                "file": path.name,
                "image_size": result.image_size,
                "inference_ms": result.inference_ms,
                "detections": result.detections,
            }
        )
        rows += [[path.name, d["label"], d["score"], *d["box_xyxy"]] for d in result.detections]
    summary = {
        "model": model,
        "backend": detector.backend,
        "threshold": conf,
        "classes": sorted(classes) if classes is not None else None,
        "images": results,
        "skipped": skipped,
    }
    (out_dir / "detections.json").write_text(json.dumps(summary, indent=2) + "\n")
    with (out_dir / "detections.csv").open("w", newline="") as f:
        writer = csv.writer(f, lineterminator="\n")
        writer.writerow(["file", "label", "score", "x1", "y1", "x2", "y2"])
        writer.writerows(rows)
    logger.info(
        "%d images, %d detections, %d skipped -> %s", len(results), len(rows), len(skipped), out_dir
    )
    return summary
