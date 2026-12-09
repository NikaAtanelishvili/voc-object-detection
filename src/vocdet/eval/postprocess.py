"""Model class indices -> VOC classes, and the top-100 cut: shared by every adapter (torch-free).

Kept apart from eval/predict.py, which imports torch, so the slim ONNX service image (ADR-016) can
map detections without installing PyTorch.
"""

import numpy as np

from vocdet.constants import COCO_TO_VOC, VOC_CLASSES
from vocdet.eval.schema import Prediction

SCORE_THRESHOLD = 0.001  # standard for mAP (PLAN.md §4)
MAX_DETECTIONS = 100  # kept per image after mapping to VOC classes
MODEL_MAX_DET = 300  # asked from the model before mapping, so non-VOC classes cannot use up the 100


def build_class_map(model_names: dict[int, str]) -> dict[int, int]:
    """Model class index -> VOC index, by name.

    VOC names map to themselves (fine-tuned models); COCO names go through COCO_TO_VOC (zero-shot);
    anything else is dropped. Raises unless all 20 VOC classes are covered.
    """
    class_map = {}
    for index, name in model_names.items():
        voc_name = name if name in VOC_CLASSES else COCO_TO_VOC.get(name)
        if voc_name is not None:
            class_map[int(index)] = VOC_CLASSES.index(voc_name)
    if sorted(class_map.values()) != list(range(len(VOC_CLASSES))):
        raise ValueError(
            f"Model classes do not cover all 20 VOC classes: {sorted(class_map.values())}"
        )
    return class_map


def to_voc_prediction(
    image_id: str,
    boxes: np.ndarray,
    scores: np.ndarray,
    model_labels: np.ndarray,
    class_map: dict[int, int],
    max_detections: int = MAX_DETECTIONS,
) -> Prediction:
    """Map labels to VOC, drop unmapped classes, keep the top max_detections by score."""
    keep = np.array([int(label) in class_map for label in model_labels], dtype=bool)
    boxes, scores, model_labels = boxes[keep], scores[keep], model_labels[keep]
    order = np.argsort(-scores, kind="stable")[:max_detections]
    labels = np.array([class_map[int(label)] for label in model_labels[order]], dtype=np.int64)
    return Prediction(image_id, boxes[order], scores[order], labels)
