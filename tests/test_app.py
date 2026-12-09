"""FastAPI service with a fake detector: happy path, error codes, class filter, counts (P7.3).

CI never needs real weights: create_app takes the detector factory, and the fake returns fixed
detections, so every number below is known in advance.
"""

import io
import json
from pathlib import Path

import numpy as np
import pytest
from app.core import MAX_UPLOAD_BYTES
from app.main import create_app
from fastapi.testclient import TestClient
from PIL import Image

from vocdet.config import DeployConfig
from vocdet.constants import VOC_CLASSES
from vocdet.eval.schema import Prediction

CFG = DeployConfig(
    exp_id="E_test",
    run_id="E_test_run",
    hub_repo="me/models",
    hub_filename="best.pt",
    hub_revision="0" * 40,
    weights_sha256="0" * 64,
)
DOG, CAT, PERSON = (VOC_CLASSES.index(c) for c in ("dog", "cat", "person"))


class FakeDetector:
    backend = "fake"
    imgsz = 640

    def __init__(self) -> None:
        self.calls: list[tuple[tuple[int, ...], float]] = []

    def predict(self, image: np.ndarray, conf: float) -> Prediction:
        self.calls.append((image.shape, conf))
        boxes = np.array([[1, 2, 30, 40], [5, 5, 20, 20], [0, 0, 10, 10], [2, 2, 8, 8]], np.float32)
        scores = np.array([0.9, 0.6, 0.45, 0.2], np.float32)
        labels = np.array([DOG, DOG, CAT, PERSON])
        keep = scores >= conf
        return Prediction("image", boxes[keep], scores[keep], labels[keep])


@pytest.fixture
def results_dir(tmp_path: Path) -> Path:
    run = tmp_path / "runs" / CFG.run_id
    run.mkdir(parents=True)
    (run / "metrics.json").write_text(json.dumps({"map50": 0.8, "map50_95": 0.6}))
    (run / "operating_threshold.json").write_text(
        json.dumps({"operating_threshold": {"threshold": 0.5}})
    )
    return tmp_path


@pytest.fixture
def client(results_dir: Path):
    detector = FakeDetector()
    app = create_app(CFG, lambda cfg: detector, results_dir, with_ui=False)
    with TestClient(app) as c:  # the context runs the lifespan, which loads the detector
        c.detector = detector
        yield c


def image_bytes(fmt: str = "PNG", size: tuple[int, int] = (64, 48)) -> bytes:
    buffer = io.BytesIO()
    Image.new("RGB", size, (120, 90, 60)).save(buffer, format=fmt)
    return buffer.getvalue()


def upload(data: bytes | None = None, content_type: str = "image/png") -> dict:
    return {"file": ("x", data if data is not None else image_bytes(), content_type)}


def test_health_and_model_info(client: TestClient) -> None:
    health = client.get("/health").json()
    assert health["status"] == "ok" and health["model"] == "E_test (E_test_run)"
    info = client.get("/model-info").json()
    assert info["classes"] == list(VOC_CLASSES) and info["backend"] == "fake"
    assert info["operating_threshold"] == 0.5 and info["val_metrics"]["map50"] == 0.8
    assert "test_metrics" not in info  # no metrics_test.json for this run


def test_predict_uses_the_operating_threshold_by_default(client: TestClient) -> None:
    body = client.post("/predict", files=upload()).json()
    assert [d["score"] for d in body["detections"]] == [0.9, 0.6]  # >= 0.5, highest first
    assert body["counts_per_class"] == {"dog": 2}
    assert body["image_size"] == {"width": 64, "height": 48}
    assert body["threshold"] == 0.5 and body["backend"] == "fake"
    assert client.detector.calls[-1] == ((48, 64, 3), 0.5)  # RGB array, H x W x 3


def test_conf_and_class_filter(client: TestClient) -> None:
    body = client.post("/predict", params={"conf": 0.1}, files=upload()).json()
    assert body["counts_per_class"] == {"cat": 1, "dog": 2, "person": 1}
    body = client.post("/predict", params={"conf": 0.1, "classes": "cat,person"}, files=upload())
    assert body.json()["counts_per_class"] == {"cat": 1, "person": 1}
    repeated = [("conf", "0.1"), ("classes", "dog"), ("classes", "person")]
    body = client.post("/predict", params=repeated, files=upload()).json()
    assert body["counts_per_class"] == {"dog": 2, "person": 1}


@pytest.mark.parametrize(
    ("params", "files", "status"),
    [
        ({}, upload(b"not an image", "text/plain"), 415),
        ({}, upload(b"\0" * (MAX_UPLOAD_BYTES + 1), "image/png"), 413),
        ({}, upload(b"garbage", "image/jpeg"), 400),
        ({}, upload(image_bytes("JPEG"), "image/png"), 400),  # declared PNG, actually JPEG
        ({"classes": "dog,unicorn"}, upload(), 422),
        ({"conf": 1.5}, upload(), 422),
        ({"backend": "openvino-int8"}, upload(), 422),  # arrives with Phase 6
        ({"backend": "pytorch"}, upload(), 422),  # the fake server runs "fake"
    ],
)
def test_error_codes(client: TestClient, params: dict, files: dict, status: int) -> None:
    response = client.post("/predict", params=params, files=files)
    assert response.status_code == status, response.text


def test_webp_is_accepted(client: TestClient) -> None:
    response = client.post("/predict", files=upload(image_bytes("WEBP"), "image/webp"))
    assert response.status_code == 200


def test_annotated_returns_a_png_of_the_input_size(client: TestClient) -> None:
    response = client.post("/predict/annotated", files=upload())
    assert response.status_code == 200 and response.headers["content-type"] == "image/png"
    assert Image.open(io.BytesIO(response.content)).size == (64, 48)


def test_ui_is_mounted_and_root_redirects(results_dir: Path) -> None:
    app = create_app(CFG, lambda cfg: FakeDetector(), results_dir, with_ui=True)
    with TestClient(app) as c:
        assert c.get("/", follow_redirects=False).headers["location"] == "/ui/"
        assert c.get("/ui/").status_code == 200
