# voc-object-detection

End-to-end 20-class object detection on **Pascal VOC 2012** with PyTorch. A two-stage detector
(torchvision Faster R-CNN, own training loop) is compared against one-stage Ultralytics YOLO26 models
through controlled ablations and one shared evaluator. The best model is optimized for **CPU inference**
(ONNX) and runs **in the browser** on a free static Hugging Face Space (ONNX Runtime Web); a
**FastAPI + Gradio** service with Docker serves the same model as a local REST API.
Training runs on Kaggle GPUs; all code is developed and tested locally.

## Live demo

**<https://huggingface.co/spaces/nikaata007/vocdet-demo>**. The page alone, without the Hugging Face
frame: <https://nikaata007-vocdet-demo.static.hf.space>.

The page (`web/`) runs the deployed model, E6s (YOLO26s), entirely in the browser with ONNX Runtime
Web. Images never leave the device. The model loads from
[`nikaata007/vocdet-models`](https://huggingface.co/nikaata007/vocdet-models) at a pinned commit:
- **WebGPU** (GPU with FP16 shader support): the FP16 model, 19 MB. Its accuracy over all of val
  matches the evaluated model.
- **WebGPU** without FP16 support: the FP32 model, 38 MB.
- **WASM** (no WebGPU): the FP32 model on several threads. The Space sends COOP/COEP headers, which
  makes the page cross-origin isolated.

The first visit downloads the model, so expect a few seconds before the first detection. The page
shows which path it runs. `make deploy` rebuilds and publishes the Space, and
`uv run python scripts/smoke_test_live.py [--gpu]` checks the live page.

The browser repeats the Python pre- and postprocessing in JavaScript (letterbox, decoding, NMS).
`make web-parity` runs val images through both in headless Chromium and checks that the boxes and
scores agree. `scripts/web_parity.py --backend webgpu --variant fp16 --val-map` scores the browser
path on all of val. To run the page locally against your own exported model:

```bash
make onnx        # export FP32 / FP16 / INT8 ONNX and measure each on val
make web-local   # build the site with the local model, serve it at http://localhost:8000
```

## Results

TODO (generated from `results/` by `scripts/build_report_tables.py`, Phase 5)

## Quick start

```bash
make setup   # uv sync + pre-commit install
make check   # format check + lint + tests
```

## Reproduce

TODO (exact commands per experiment, Phase 8)

## Run locally (REST API + demo)

The FastAPI service (with a Gradio demo at `/ui`) runs the deployed model, E6s, on CPU. It needs the
pinned checkpoint, either at `runs/<run_id>/weights/best.pt` (see `configs/deploy.yaml`) or through Docker,
which downloads it at build time and checks its sha256.

```bash
make serve                         # http://localhost:7860/docs (API), /ui (demo)
make docker-build && make docker-run   # same service in a container (non-root, healthcheck on /health)
```

```bash
curl -F "file=@app/examples/2008_000982.jpg;type=image/jpeg" "localhost:7860/predict?conf=0.43"
curl -F "file=@app/examples/2008_000982.jpg;type=image/jpeg" localhost:7860/predict/annotated -o out.png
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, model, version, git sha |
| `GET /model-info` | classes, backend, image size, default threshold, val/test metrics (read from `results/`) |
| `POST /predict` | multipart image (JPEG/PNG/WebP, ≤10 MB); query `conf`, `classes` (comma-separated VOC names) |
| `POST /predict/annotated` | same, returns a PNG with boxes |

Errors: 415 unsupported type, 413 too large, 400 undecodable, 422 unknown class or bad parameter. The
default confidence is the model's F1-optimal threshold on val.

## Project structure

```
src/vocdet/   data pipeline, models, training (Faster R-CNN loop, YOLO wrapper), the one evaluator,
              error analysis, inference backends (Detector interface)
scripts/      Kaggle runs and pulls, results collection, bootstrap CIs, final test evaluation, reports
configs/      one YAML per experiment, data and deploy configs
app/          FastAPI service, Gradio UI, Dockerfile, example images
web/          static in-browser demo (index.html + detector.js on ONNX Runtime Web)
results/      metrics, per-run configs and metadata, paired comparisons (small text files only)
reports/      experiment, EDA and error-analysis reports (tables generated from results/)
splits/       frozen train/val/test image-ID lists
tests/        unit tests; CI never needs the dataset or weights
```

Comments that cite `PLAN.md`, `ADR-n` or `docs/` refer to the author's design notes, which are kept
outside this repository.

## Licenses

- Code: MIT (see `LICENSE`).
- Ultralytics is **AGPL-3.0**. That is fine for this open-source project, but a closed-source production
  service would need an Ultralytics enterprise license or a different one-stage detector.
- Pascal VOC data: subject to the VOC terms of use (Flickr image licenses). TODO: link (Phase 8).
