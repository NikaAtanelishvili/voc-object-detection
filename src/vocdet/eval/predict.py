"""Model adapters: run a model over images and return `Prediction`s (eval/schema.py).

predict_yolo serves both the zero-shot COCO model (E0b) and our fine-tuned VOC models (P4.2): the
class map translates the model's own class indices to VOC indices, and classes without a VOC
counterpart are dropped. predict_frcnn serves our Faster R-CNN (P3.3).
"""

import logging
from collections.abc import Iterator
from pathlib import Path

import numpy as np
import torch
from torchvision.io import ImageReadMode, decode_image

from vocdet.data.dataset import LABEL_OFFSET

# Re-exported: the mapping lives in a torch-free module so the ONNX service can use it.
from vocdet.eval.postprocess import (  # noqa: F401
    MAX_DETECTIONS,
    MODEL_MAX_DET,
    SCORE_THRESHOLD,
    build_class_map,
    to_voc_prediction,
)
from vocdet.eval.schema import Prediction

logger = logging.getLogger(__name__)


def _batches(items: list, size: int) -> Iterator[list]:
    for start in range(0, len(items), size):
        yield items[start : start + size]


def predict_yolo(
    model,
    image_paths: list[Path],
    imgsz: int = 640,
    batch: int = 16,
    device: str | None = None,
) -> list[Prediction]:
    """Run an Ultralytics model and convert every result. image_id = file stem.

    Ultralytics returns boxes already scaled back to original image pixels, in xyxy. Its predict
    default (rect=True) pads one image, or a batch of equal shapes, only to a multiple of the stride
    but pads a mixed batch to a full square, so results would depend on batch composition.
    rect=False always letterboxes to imgsz x imgsz, as the service and static exports do (ADR-016).
    """
    class_map = build_class_map(model.names)
    predictions = []
    for chunk in _batches([str(p) for p in image_paths], batch):
        results = model.predict(
            chunk,
            conf=SCORE_THRESHOLD,
            max_det=MODEL_MAX_DET,
            imgsz=imgsz,
            device=device,
            rect=False,  # square letterbox for every image: batch-independent (ADR-016)
            verbose=False,
        )
        for path, r in zip(chunk, results, strict=True):
            predictions.append(
                to_voc_prediction(
                    Path(path).stem,
                    r.boxes.xyxy.cpu().numpy(),
                    r.boxes.conf.cpu().numpy(),
                    r.boxes.cls.cpu().numpy().astype(np.int64),
                    class_map,
                )
            )
        logger.info("Predicted %d / %d images", len(predictions), len(image_paths))
    return predictions


def frcnn_output_to_prediction(image_id: str, output: dict) -> Prediction:
    """One torchvision detection output -> Prediction.

    torchvision labels are VOC class_id + LABEL_OFFSET (0 is background and never returned), so
    the offset is subtracted here: the exact inverse of the dataset's `+ LABEL_OFFSET`. The model
    already applies the 0.001 score threshold and the top-100 cap (models/frcnn.py).
    """
    labels = output["labels"].cpu().numpy() - LABEL_OFFSET
    return Prediction(
        image_id,
        output["boxes"].float().cpu().numpy(),
        output["scores"].float().cpu().numpy(),
        labels,
    )


@torch.no_grad()
def predict_frcnn(
    model,
    image_ids: list[str],
    image_dir: Path,
    device: torch.device,
    batch_size: int = 8,
) -> list[Prediction]:
    """Run Faster R-CNN over images (read like the training dataset: RGB floats in [0, 1])."""
    model.eval()
    predictions = []
    for chunk in _batches(image_ids, batch_size):
        images = [
            decode_image(str(image_dir / f"{i}.jpg"), mode=ImageReadMode.RGB)
            .float()
            .div(255)
            .to(device)
            for i in chunk
        ]
        outputs = model(images)
        predictions.extend(
            frcnn_output_to_prediction(i, out) for i, out in zip(chunk, outputs, strict=True)
        )
    logger.info("Faster R-CNN predicted %d images", len(predictions))
    return predictions
