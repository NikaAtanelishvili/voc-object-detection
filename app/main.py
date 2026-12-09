"""FastAPI service for the deployed detector, with the Gradio demo mounted at /ui (P7.1).

Run locally: `make serve` (uvicorn app.main:app). The detector is created once at startup, in the
lifespan, by a factory passed to create_app: production loads the pinned weights, tests pass a fake,
so CI never needs real weights. Endpoints read the detector from app.state through a dependency.
"""

import os
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Query, Request, UploadFile
from fastapi.responses import JSONResponse, RedirectResponse, Response

from app.core import (
    ImageTooLargeError,
    UndecodableImageError,
    UnknownClassError,
    UnsupportedImageTypeError,
    WrongBackendError,
    decode_upload,
    model_info,
    parse_classes,
    png_bytes,
)
from vocdet import __version__
from vocdet.config import DeployConfig, load_job_config
from vocdet.inference.detector import Detector
from vocdet.inference.service import (
    annotate,
    default_weights,
    detect,
    load_detector,
    operating_threshold,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY_CONFIG = Path(os.environ.get("VOCDET_DEPLOY_CONFIG", REPO_ROOT / "configs" / "deploy.yaml"))
RESULTS_DIR = Path(os.environ.get("VOCDET_RESULTS_DIR", REPO_ROOT / "results"))

STATUS_CODES = {
    UnsupportedImageTypeError: 415,
    ImageTooLargeError: 413,
    UndecodableImageError: 400,
    UnknownClassError: 422,
    WrongBackendError: 422,
}


def load_configured_detector(cfg: DeployConfig) -> Detector:
    """$VOCDET_BACKEND (onnx, the default, or pytorch) with $VOCDET_WEIGHTS or the local copy.

    The Docker images set both: the default image is ONNX-only (no PyTorch installed).
    """
    backend = os.environ.get("VOCDET_BACKEND", "onnx")
    if backend not in ("onnx", "pytorch"):
        raise ValueError(f"VOCDET_BACKEND must be onnx or pytorch, not {backend!r}")
    weights = Path(os.environ.get("VOCDET_WEIGHTS", default_weights(cfg, backend, REPO_ROOT)))
    return load_detector(cfg, backend, weights)


def get_detector(request: Request) -> Detector:
    return request.app.state.detector


DetectorDep = Annotated[Detector, Depends(get_detector)]

Conf = Annotated[
    float | None,
    Query(ge=0.0, le=1.0, description="Confidence floor; default: the operating threshold."),
]
Classes = Annotated[
    list[str] | None, Query(description="VOC class names to keep (repeat or comma-separate).")
]
Backend = Annotated[
    Literal["onnx", "pytorch"] | None,
    Query(description="Must match the backend this server runs (see /model-info); default: it."),
]


def create_app(
    cfg: DeployConfig,
    load_detector: Callable[[DeployConfig], Detector] = load_configured_detector,
    results_dir: Path = RESULTS_DIR,
    with_ui: bool = True,
) -> FastAPI:
    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        app.state.detector = load_detector(cfg)
        app.state.info = model_info(cfg, results_dir, app.state.detector.backend)
        yield

    app = FastAPI(title="VOC object detection", version=__version__, lifespan=lifespan)

    for error_type, status in STATUS_CODES.items():

        def handler(request: Request, error: Exception, status: int = status) -> JSONResponse:
            return JSONResponse(status_code=status, content={"detail": str(error)})

        app.add_exception_handler(error_type, handler)

    @app.get("/health")
    def health() -> dict:
        return {
            "status": "ok",
            "model": f"{cfg.exp_id} ({cfg.run_id})",
            "version": __version__,
            "git_sha": os.environ.get("VOCDET_GIT_SHA", "unknown"),
        }

    @app.get("/model-info")
    def get_model_info(request: Request) -> dict:
        return request.app.state.info

    async def run(
        request: Request,
        detector: Detector,
        file: UploadFile,
        conf: float | None,
        classes: list[str] | None,
        backend: str | None,
    ):
        if backend is not None and backend != detector.backend:
            raise WrongBackendError(f"This server runs {detector.backend!r}, not {backend!r}")
        class_ids = parse_classes(classes)  # 422 before the upload is even read
        image = decode_upload(await file.read(), file.content_type)
        threshold = request.app.state.info["operating_threshold"] if conf is None else conf
        return image, detect(detector, image, threshold, class_ids)

    @app.post("/predict")
    async def predict(
        request: Request,
        detector: DetectorDep,
        file: Annotated[UploadFile, File(description="JPEG, PNG or WebP, at most 10 MB.")],
        conf: Conf = None,
        classes: Classes = None,
        backend: Backend = None,
    ) -> dict:
        _, result = await run(request, detector, file, conf, classes, backend)
        return result.as_dict()

    @app.post("/predict/annotated", response_class=Response)
    async def predict_annotated(
        request: Request,
        detector: DetectorDep,
        file: Annotated[UploadFile, File()],
        conf: Conf = None,
        classes: Classes = None,
        backend: Backend = None,
    ) -> Response:
        image, result = await run(request, detector, file, conf, classes, backend)
        return Response(content=png_bytes(annotate(image, result)), media_type="image/png")

    @app.get("/", include_in_schema=False)
    def root() -> RedirectResponse:
        return RedirectResponse(url="/ui/" if with_ui else "/docs")

    if with_ui:
        import gradio as gr

        from app.ui import build_ui

        ui = build_ui(lambda: app.state, operating_threshold(cfg, results_dir))
        app = gr.mount_gradio_app(app, ui, path="/ui")
    return app


# Importing reads only configs/deploy.yaml; the weights load when the server starts (lifespan).
app = create_app(load_job_config(DEPLOY_CONFIG, DeployConfig))
