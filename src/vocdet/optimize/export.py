"""Export the deployed YOLO model to ONNX, and make FP16 and INT8 variants (ADR-017, P6.1 in part).

- export_onnx: Ultralytics' exporter with a static 1x3xSxS input and the default `nms=None`. Passing
  nms=False would switch YOLO26 to its NMS-free one-to-one head, which is not the head we evaluated
  (that path runs NMS after the network); the default keeps the evaluated one-to-many head.
- to_fp16: weights and activations in float16; inputs and outputs stay float32 for callers.
- to_int8: static QDQ quantization of the convolutions only, calibrated on TRAIN images, so val
  stays an honest check. Quantizing the whole graph gives mAP 0: the head concatenates box
  coordinates (0-640 px) with class probabilities (0-1), and one 8-bit scale for that tensor rounds
  every class score to zero. Keeping the decoding ops (Concat, Sigmoid, Mul, ...) in float
  avoids that.
"""

import shutil
from pathlib import Path

import numpy as np
from PIL import Image

from vocdet.inference.detector import letterbox

EXPECTED_OUTPUT = [1, 24, 8400]  # 4 box values + 20 classes, 8400 anchors at 640


def export_onnx(weights: Path, out: Path, imgsz: int = 640) -> Path:
    """FP32 ONNX of a checkpoint at `out`; fails unless the output is the raw evaluated head."""
    import onnxruntime as ort
    from ultralytics import YOLO

    exported = Path(
        YOLO(str(weights)).export(format="onnx", imgsz=imgsz, dynamic=False, device="cpu")
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    shutil.move(exported, out)
    shape = (
        ort.InferenceSession(str(out), providers=["CPUExecutionProvider"]).get_outputs()[0].shape
    )
    if shape != EXPECTED_OUTPUT:
        raise ValueError(
            f"{out}: output shape {shape}, expected {EXPECTED_OUTPUT} (raw one-to-many head)"
        )
    return out


def to_fp16(src: Path, out: Path) -> Path:
    import onnx
    from onnxruntime.transformers.float16 import convert_float_to_float16

    model = convert_float_to_float16(onnx.load(str(src)), keep_io_types=True)
    onnx.save(model, str(out))
    return out


def to_int8(src: Path, out: Path, calibration_images: list[Path], imgsz: int = 640) -> Path:
    from onnxruntime.quantization import (
        CalibrationDataReader,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    class Reader(CalibrationDataReader):
        """Feeds letterboxed calibration images, the same preprocessing as inference."""

        def __init__(self) -> None:
            self.images = iter(calibration_images)

        def get_next(self) -> dict | None:
            path = next(self.images, None)
            if path is None:
                return None
            tensor = letterbox(np.asarray(Image.open(path).convert("RGB")), imgsz)[0]
            return {"images": tensor}

    quantize_static(
        str(src), str(out), Reader(), quant_format=QuantFormat.QDQ, per_channel=True,
        activation_type=QuantType.QUInt8, weight_type=QuantType.QInt8,
        op_types_to_quantize=["Conv"],
    )  # fmt: skip
    return out
