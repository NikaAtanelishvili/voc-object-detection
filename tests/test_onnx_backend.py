"""ONNX path: letterbox geometry, NMS, decoding, and OnnxBackend wiring on a tiny graph."""

from pathlib import Path

import numpy as np
import pytest

from vocdet.constants import VOC_CLASSES
from vocdet.inference.detector import OnnxBackend, decode, letterbox, nms


def test_letterbox_scales_centres_and_pads_like_ultralytics() -> None:
    image = np.full((375, 500, 3), 200, np.uint8)
    tensor, gain_x, gain_y, pad_x, pad_y = letterbox(image, 640)
    assert tensor.shape == (1, 3, 640, 640) and tensor.dtype == np.float32
    assert (gain_x, gain_y) == (640 / 500, 480 / 375) and (pad_x, pad_y) == (0, 80)
    assert tensor[0, :, 0, 0] == pytest.approx(114 / 255)  # grey padding
    assert tensor[0, :, 320, 320] == pytest.approx(200 / 255)  # image content


def test_letterbox_rounds_halves_to_even() -> None:
    # A 256-wide, 1-high image scales by 2.5: the height is round(2.5), which is 2 under Python's
    # half-to-even rounding (JS Math.round would give 3; web/detector.js must match Python).
    _, gain_x, gain_y, pad_x, pad_y = letterbox(np.zeros((1, 256, 3), np.uint8), 640)
    assert gain_x == 640 / 256 and gain_y == 2.0 and pad_x == 0 and pad_y == 319


def test_nms_suppresses_overlaps_above_the_threshold_only() -> None:
    boxes = np.array([[0, 0, 10, 10], [1, 1, 11, 11], [20, 20, 30, 30]], np.float32)
    scores = np.array([0.9, 0.8, 0.7], np.float32)
    # IoU(box 0, box 1) = 0.68: kept at threshold 0.7, suppressed at 0.6.
    assert nms(boxes, scores, 0.7).tolist() == [0, 1, 2]
    assert nms(boxes, scores, 0.6).tolist() == [0, 2]


def raw_output(anchors: list[tuple[float, float, float, float, int, float]]) -> np.ndarray:
    """(1, 24, n) raw head output from (cx, cy, w, h, class, score) rows."""
    out = np.zeros((1, 24, len(anchors)), np.float32)
    for k, (cx, cy, w, h, cls, score) in enumerate(anchors):
        out[0, :4, k] = (cx, cy, w, h)
        out[0, 4 + cls, k] = score
    return out


def test_decode_is_class_aware_strict_on_conf_and_maps_back_to_the_image() -> None:
    dog, cat = VOC_CLASSES.index("dog"), VOC_CLASSES.index("cat")
    out = raw_output(
        [
            (100, 180, 40, 40, dog, 0.9),
            (101, 181, 40, 40, dog, 0.8),  # same class, overlapping: suppressed
            (101, 181, 40, 40, cat, 0.6),  # other class, same place: kept (class-aware NMS)
            (300, 300, 20, 20, dog, 0.5),  # exactly at conf: dropped (strict >)
        ]
    )
    boxes, scores, labels = decode(out, 0.5, (375, 500), 640 / 500, 480 / 375, 0, 80)
    assert labels.tolist() == [dog, cat] and scores.tolist() == pytest.approx([0.9, 0.6])
    # x: (100 - 20) / 1.28 = 62.5; y: (180 - 20 - 80) / 1.28 = 62.5
    assert boxes[0].tolist() == pytest.approx([62.5, 62.5, 93.75, 93.75])


def test_decode_clips_boxes_to_the_image() -> None:
    out = raw_output([(5, 85, 40, 40, 0, 0.9)])
    boxes, _, _ = decode(out, 0.1, (375, 500), 1.28, 1.28, 0, 80)
    assert boxes[0, 0] == 0 and boxes[0, 1] == 0


def tiny_model(path: Path, output: np.ndarray) -> Path:
    """An ONNX graph that ignores its 1x3x640x640 input and returns `output`, with class names."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    const = helper.make_node("Constant", [], ["raw"], value=numpy_helper.from_array(output))
    shape = helper.make_node("Shape", ["images"], ["shape"])  # keeps the input in the graph
    out = helper.make_node("Identity", ["raw"], ["output0"])
    graph = helper.make_graph(
        [const, shape, out],
        "tiny",
        [helper.make_tensor_value_info("images", TensorProto.FLOAT, [1, 3, 640, 640])],
        [helper.make_tensor_value_info("output0", TensorProto.FLOAT, list(output.shape))],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    names = dict(enumerate(VOC_CLASSES))
    model.metadata_props.append(onnx.StringStringEntryProto(key="names", value=str(names)))
    onnx.save(model, str(path))
    return path


def test_onnx_backend_returns_voc_predictions(tmp_path: Path) -> None:
    dog = VOC_CLASSES.index("dog")
    model = tiny_model(tmp_path / "tiny.onnx", raw_output([(320, 320, 100, 100, dog, 0.9)]))
    prediction = OnnxBackend(model).predict(np.zeros((640, 640, 3), np.uint8), 0.25)
    assert prediction.labels.tolist() == [dog] and prediction.scores.tolist() == pytest.approx(
        [0.9]
    )
    assert prediction.boxes[0].tolist() == pytest.approx([270, 270, 370, 370])


def test_browser_resize_is_identity_at_equal_size_and_within_one_level_of_opencv() -> None:
    import cv2

    from vocdet.inference.detector import resize_bilinear

    rng = np.random.default_rng(0)
    image = rng.integers(0, 256, (37, 53, 3), dtype=np.uint8)
    assert np.array_equal(resize_bilinear(image, 53, 37), image)
    for size in ((80, 60), (20, 15)):  # up- and downscaling
        ours = resize_bilinear(image, *size).astype(int)
        theirs = cv2.resize(image, size, interpolation=cv2.INTER_LINEAR).astype(int)
        assert ours.shape == theirs.shape and np.abs(ours - theirs).max() <= 1


def test_letterbox_rejects_an_unknown_resize_mode() -> None:
    with pytest.raises(ValueError, match="resize"):
        letterbox(np.zeros((10, 20, 3), np.uint8), 640, "nearest")
