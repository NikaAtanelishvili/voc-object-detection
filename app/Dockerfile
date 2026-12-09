# Local REST API + Gradio demo on CPU (P7.4, ADR-016). Build from the repo root:
#   make docker-build            ONNX Runtime only, no PyTorch (the default, last stage: `onnx`)
#   make docker-build-pytorch    the PyTorch backend (stage `pytorch`, Ultralytics + torch CPU)
#   make docker-run              http://localhost:7860/ui  (docs at /docs)
# Python 3.13 slim (owner decision 2026-10-28). Pins come from uv.lock. The pinned model file is
# downloaded and sha256-checked at build time. Both images serve identical detections (ADR-016).
FROM python:3.13-slim AS base

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

# libGL and glib for opencv-python (letterbox resize in both backends).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces and most hosts run containers as uid 1000. Everything below is built as that
# user, so no chown pass is needed (re-owning the venv afterwards would copy it into another layer).
RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /home/app/service
# UV_NO_CACHE: uv's download cache would otherwise be baked into the dependency layer.
ENV UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/home/app/venv \
    PATH="/home/app/venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics GRADIO_ANALYTICS_ENABLED=False

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health', timeout=5)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]


# PyTorch backend: the vocdet package with all its dependencies (torch CPU from uv.lock) + `app`.
FROM base AS pytorch
COPY --chown=app:app pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-default-groups --group app --no-install-project
COPY --chown=app:app src/ src/
COPY --chown=app:app app/ app/
COPY --chown=app:app configs/deploy.yaml configs/deploy.yaml
# /model-info and the default threshold come from these result files (no typed numbers).
COPY --chown=app:app results/runs/E6s_20261102-1659_3f5e706/metrics.json \
     results/runs/E6s_20261102-1659_3f5e706/metrics_test.json \
     results/runs/E6s_20261102-1659_3f5e706/operating_threshold.json \
     results/runs/E6s_20261102-1659_3f5e706/
RUN uv sync --locked --no-default-groups --group app
# Optional secret `hf_token`, only for a private model repo; never stored in a layer.
RUN --mount=type=secret,id=hf_token,uid=1000 \
    python app/download_weights.py configs/deploy.yaml /home/app/models/best.pt \
        --backend pytorch --token-file /run/secrets/hf_token
ARG GIT_SHA=unknown
ENV VOCDET_BACKEND=pytorch VOCDET_WEIGHTS=/home/app/models/best.pt VOCDET_GIT_SHA=$GIT_SHA


# ONNX backend (default): only the `serve` group (onnxruntime, FastAPI, Gradio, OpenCV, ...).
# --only-group: plain --group would still install the project's own dependencies (torch). The
# vocdet package is not installed either, for the same reason; it runs from src/.
FROM base AS onnx
COPY --chown=app:app pyproject.toml uv.lock README.md ./
RUN uv sync --locked --only-group serve --no-install-project
COPY --chown=app:app src/ src/
COPY --chown=app:app app/ app/
COPY --chown=app:app configs/deploy.yaml configs/deploy.yaml
COPY --chown=app:app results/runs/E6s_20261102-1659_3f5e706/metrics.json \
     results/runs/E6s_20261102-1659_3f5e706/metrics_test.json \
     results/runs/E6s_20261102-1659_3f5e706/operating_threshold.json \
     results/runs/E6s_20261102-1659_3f5e706/
RUN --mount=type=secret,id=hf_token,uid=1000 \
    python app/download_weights.py configs/deploy.yaml /home/app/models/best.onnx \
        --backend onnx --token-file /run/secrets/hf_token
ARG GIT_SHA=unknown
ENV PYTHONPATH=/home/app/service/src \
    VOCDET_BACKEND=onnx VOCDET_WEIGHTS=/home/app/models/best.onnx VOCDET_GIT_SHA=$GIT_SHA
