"""One inference interface for every way of running the deployed model (P6.2).

The service only talks to a `Detector`: give it an RGB image and a confidence floor, get back a
`Prediction` with VOC class indices, exactly the schema the evaluator scores.

- PyTorchBackend: Ultralytics does the pre- and postprocessing.
- OnnxBackend: an exported graph (ADR-017) with our own `letterbox`, `nms` and `decode`, written as
  plain numpy so web/detector.js can mirror them line by line. Each one reproduces Ultralytics
  8.4.191 (data/augment.py::LetterBox, utils/nms.py::non_max_suppression, utils/ops.py::scale_boxes)
  for the square letterbox of ADR-016.
"""

import ast
import hashlib
from pathlib import Path
from typing import Protocol

import cv2
import numpy as np

from vocdet.eval.postprocess import (
    MAX_DETECTIONS,
    MODEL_MAX_DET,
    build_class_map,
    to_voc_prediction,
)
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


# Ultralytics predict defaults, the values every evaluated YOLO result used.
IOU_THRESHOLD = 0.7
CLASS_OFFSET = 7680  # max_wh: shifts each class's boxes apart so one NMS pass is per class
PAD_VALUE = 114


def resize_bilinear(image: np.ndarray, new_w: int, new_h: int) -> np.ndarray:
    """Float bilinear resize, the exact algorithm of web/detector.js::resizeBilinear.

    Same pixel-centre convention as OpenCV's INTER_LINEAR (source = (dst + 0.5) * scale - 0.5,
    clamped), but computed in float64 and rounded half up, as JS Math.round does. OpenCV computes in
    fixed point, so the two differ by at most one intensity level on some pixels.
    """
    h, w = image.shape[:2]
    fy = np.clip((np.arange(new_h) + 0.5) * (h / new_h) - 0.5, 0, h - 1)
    fx = np.clip((np.arange(new_w) + 0.5) * (w / new_w) - 0.5, 0, w - 1)
    y0, x0 = np.floor(fy).astype(int), np.floor(fx).astype(int)
    y1, x1 = np.minimum(y0 + 1, h - 1), np.minimum(x0 + 1, w - 1)
    wy, wx = (fy - y0)[:, None, None], (fx - x0)[None, :, None]
    src = image.astype(np.float64)
    top = src[y0][:, x0] + (src[y0][:, x1] - src[y0][:, x0]) * wx
    bottom = src[y1][:, x0] + (src[y1][:, x1] - src[y1][:, x0]) * wx
    return np.floor(top + (bottom - top) * wy + 0.5).astype(np.uint8)


def letterbox(
    image: np.ndarray, size: int = 640, resize: str = "opencv"
) -> tuple[np.ndarray, float, float, int, int]:
    """RGB HxWx3 uint8 → (1x3xSxS float32 in [0, 1], gain_x, gain_y, pad_x, pad_y).

    Scale to fit, keep the aspect ratio (scaling up too), centre, pad with grey 114. Python's
    round() rounds halves to even; the JS port must do the same. resize="opencv" is Ultralytics'
    cv2.INTER_LINEAR (the evaluated path); resize="bilinear" is the browser's resize_bilinear.
    """
    h, w = image.shape[:2]
    r = min(size / h, size / w)
    new_w, new_h = max(round(w * r), 1), max(round(h * r), 1)
    if (new_w, new_h) != (w, h):
        if resize == "opencv":
            image = cv2.resize(image, (new_w, new_h), interpolation=cv2.INTER_LINEAR)
        elif resize == "bilinear":
            image = resize_bilinear(image, new_w, new_h)
        else:
            raise ValueError(f"resize must be 'opencv' or 'bilinear', not {resize!r}")
    dw, dh = (size - new_w) / 2, (size - new_h) / 2
    top, left = round(dh - 0.1), round(dw - 0.1)
    canvas = np.full((size, size, 3), PAD_VALUE, dtype=np.uint8)
    canvas[top : top + new_h, left : left + new_w] = image
    tensor = canvas.transpose(2, 0, 1)[None].astype(np.float32) / 255.0
    return tensor, new_w / w, new_h / h, left, top


def box_iou_one(box: np.ndarray, boxes: np.ndarray) -> np.ndarray:
    """IoU of one xyxy box with many."""
    x1 = np.maximum(box[0], boxes[:, 0])
    y1 = np.maximum(box[1], boxes[:, 1])
    x2 = np.minimum(box[2], boxes[:, 2])
    y2 = np.minimum(box[3], boxes[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area = (box[2] - box[0]) * (box[3] - box[1])
    areas = (boxes[:, 2] - boxes[:, 0]) * (boxes[:, 3] - boxes[:, 1])
    return inter / (area + areas - inter)


def nms(boxes: np.ndarray, scores: np.ndarray, iou_threshold: float) -> np.ndarray:
    """Greedy NMS: keep the best box, drop boxes overlapping it above the threshold, repeat."""
    order = np.argsort(-scores, kind="stable")
    keep = []
    while order.size:
        best, order = order[0], order[1:]
        keep.append(best)
        order = order[box_iou_one(boxes[best], boxes[order]) <= iou_threshold]
    return np.array(keep, dtype=np.int64)


def decode(
    output: np.ndarray,
    conf: float,
    image_hw: tuple[int, int],
    gain_x: float,
    gain_y: float,
    pad_x: int,
    pad_y: int,
    max_det: int = MODEL_MAX_DET,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Raw (1, 4 + nc, anchors) output → (boxes xyxy in image pixels, scores, model class indices).

    Each anchor keeps its best class; scores must exceed conf (strictly, as in Ultralytics); NMS per
    class at IoU 0.7; the top max_det survive; boxes are mapped back through the letterbox and
    clipped to the image.
    """
    pred = output[0].T  # (anchors, 4 + nc)
    class_scores = pred[:, 4:]
    labels = class_scores.argmax(1)
    scores = class_scores[np.arange(len(pred)), labels]
    keep = scores > conf
    xywh, scores, labels = pred[keep, :4], scores[keep], labels[keep]
    boxes = np.concatenate([xywh[:, :2] - xywh[:, 2:] / 2, xywh[:, :2] + xywh[:, 2:] / 2], axis=1)
    kept = nms(boxes + labels[:, None] * CLASS_OFFSET, scores, IOU_THRESHOLD)[:max_det]
    boxes, scores, labels = boxes[kept], scores[kept], labels[kept]
    h, w = image_hw
    boxes = (boxes - [pad_x, pad_y, pad_x, pad_y]) / [gain_x, gain_y, gain_x, gain_y]
    boxes = np.clip(boxes, 0, [w, h, w, h]).astype(np.float32)
    return boxes, scores.astype(np.float32), labels.astype(np.int64)


class OnnxBackend:
    """An exported YOLO graph (static 1x3xSxS input) on onnxruntime, any precision variant."""

    backend = "onnx"

    def __init__(self, model_path: Path, imgsz: int = 640, resize: str = "opencv") -> None:
        import onnxruntime as ort  # only when an ONNX model is used

        self.session = ort.InferenceSession(str(model_path), providers=["CPUExecutionProvider"])
        self.input = self.session.get_inputs()[0]
        self.input_type = np.float16 if self.input.type == "tensor(float16)" else np.float32
        self.imgsz = imgsz
        self.resize = resize  # "opencv" as evaluated; "bilinear" reproduces the browser demo
        # Ultralytics stores the class names in the graph metadata, as a Python dict literal.
        names = ast.literal_eval(self.session.get_modelmeta().custom_metadata_map["names"])
        self.class_map = build_class_map(names)

    def predict(self, image: np.ndarray, conf: float) -> Prediction:
        tensor, gain_x, gain_y, pad_x, pad_y = letterbox(image, self.imgsz, self.resize)
        output = self.session.run(None, {self.input.name: tensor.astype(self.input_type)})[0]
        boxes, scores, labels = decode(
            output.astype(np.float32), conf, image.shape[:2], gain_x, gain_y, pad_x, pad_y
        )
        return to_voc_prediction("image", boxes, scores, labels, self.class_map, MAX_DETECTIONS)
