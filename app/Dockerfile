# The demo service: FastAPI + Gradio on CPU (P7.4, ADR-016). Build from the repo root:
#   make docker-build   (docker build -f app/Dockerfile .)
#   make docker-run     (http://localhost:7860/ui)
# Python 3.13 slim (owner decision 2026-10-28). Runtime dependencies + the `app` group only, CPU torch
# from uv.lock. The pinned checkpoint is downloaded and sha256-checked at build time.
FROM python:3.13-slim

COPY --from=ghcr.io/astral-sh/uv:0.13.5 /uv /usr/local/bin/uv

# libGL and glib for opencv-python (an Ultralytics dependency).
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Hugging Face Spaces runs containers as uid 1000. Everything below is built as that user, so no
# chown pass is needed (re-owning the venv afterwards would copy ~2 GB into another layer).
RUN useradd --create-home --uid 1000 app
USER app
WORKDIR /home/app/service
# UV_NO_CACHE: uv's download cache would otherwise be baked into the dependency layer.
ENV UV_NO_CACHE=1 UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/home/app/venv \
    PATH="/home/app/venv/bin:$PATH" PYTHONUNBUFFERED=1 \
    YOLO_CONFIG_DIR=/tmp/ultralytics GRADIO_ANALYTICS_ENABLED=False

# Dependencies first, so code changes do not reinstall torch.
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

# Optional secret `hf_token`, only while the model repo is private; never stored in a layer.
RUN --mount=type=secret,id=hf_token,uid=1000 \
    python app/download_weights.py configs/deploy.yaml /home/app/models/best.pt \
        --token-file /run/secrets/hf_token

ARG GIT_SHA=unknown
ENV VOCDET_WEIGHTS=/home/app/models/best.pt VOCDET_GIT_SHA=$GIT_SHA

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://localhost:7860/health', timeout=5)"
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "7860"]
