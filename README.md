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

E6s (YOLO26s) runs entirely in your browser: images never leave the device. The first visit
downloads the model, so expect a few seconds before the first detection. How it is built and pinned:
[Deployment](#deployment).

## Results

TODO (generated from `results/` by `scripts/build_report_tables.py`, Phase 5)

## Quick start

```bash
make setup   # uv sync + pre-commit install
make check   # format check + lint + tests
```

## Reproduce

TODO (exact commands per experiment, Phase 8)

## Deployment

### Why a static Space

The plan was a FastAPI + Gradio Docker Space on Hugging Face's free CPU tier. Hugging Face has since
made Docker and CPU-basic Spaces paid for free accounts, while **static** Spaces stay free. So the
public demo is a static page that runs the model in the visitor's browser with ONNX Runtime Web,
and the FastAPI service runs locally in Docker (below).

### Architecture

```mermaid
flowchart LR
    subgraph Browser["Visitor's browser"]
        UI["index.html<br/>upload, examples, threshold, class filter"]
        JS["detector.js<br/>letterbox · decode · NMS<br/>(JS twin of inference/detector.py)"]
        ORT["onnxruntime-web 1.31.1<br/>WebGPU FP16 / FP32 or WASM FP32 (threads)"]
        UI --> JS --> ORT
    end
    Space["Static Space nikaata007/vocdet-demo<br/>index.html, detector.js, config.json, examples"]
    Hub["Model repo nikaata007/vocdet-models<br/>best.onnx / best_fp16.onnx at a pinned commit"]
    CDN["jsDelivr<br/>onnxruntime-web, pinned version"]
    Space -- "page + config.json" --> UI
    Hub -- "model file (CORS)" --> ORT
    CDN -- "runtime (CORS)" --> ORT
```

- **Generated config.** `scripts/build_web.py` writes `config.json` from `results/` (default threshold =
  val F1-optimal, val/test mAP50) and from the ONNX metadata (class names). No number is typed into the
  page.
- **Same pre- and postprocessing.** The page repeats the Python letterbox, decoding and NMS.
  `scripts/web_parity.py` runs val images through both in Chromium, and CI checks the recorded results
  (`tests/test_web_records.py`).
- **Backends.** Where available, the page uses WebGPU; otherwise it uses WASM:

  | Path | Model | Check |
  |---|---|---|
  | WebGPU, GPU with `shader-f16` | FP16, 19 MB | per-box parity is a recorded expected failure (half precision moves boxes up to ~4 px); accepted because its full-val mAP matches the evaluated model (+0.0005) |
  | WebGPU, no `shader-f16` | FP32, 38 MB | matches Python exactly |
  | WASM (no WebGPU) | FP32, 38 MB, multithreaded | matches Python exactly |

- **Multithreaded WASM.** WASM threads need `SharedArrayBuffer`, which needs a cross-origin isolated
  page. The Space README sets it through Hugging Face's `custom_headers`:

  ```yaml
  custom_headers:
    cross-origin-embedder-policy: require-corp
    cross-origin-opener-policy: same-origin
    cross-origin-resource-policy: cross-origin
  ```

  The model (huggingface.co) and onnxruntime-web (jsDelivr) both send CORS headers, so they still load
  under `require-corp`. Example thumbnails use `crossorigin="anonymous"` for the same reason. The page
  is isolated both on the direct URL and inside the Hugging Face frame.

### Pinned model

`configs/deploy.yaml` pins every deployed file to a Hub **commit** (never a branch) and a **sha256**:
the PyTorch checkpoint, the FP32 ONNX file and the FP16 ONNX file. Each consumer checks the hash:
- `make deploy` (`scripts/deploy_space.py`) downloads both web models anonymously, as a visitor's browser
  would;
- the Docker build downloads its model file;
- the local service and `vocdet predict` refuse any file whose sha256 differs.

Rolling back means pointing `deploy.yaml` at an earlier commit and redeploying.

```bash
make deploy                                    # rebuild and publish the Space (needs HF_TOKEN)
uv run python scripts/smoke_test_live.py --gpu # check the live page (drop --gpu for the WASM path)
```

### Local REST API (Docker)

The FastAPI service, with a Gradio demo at `/ui`, serves the same model on CPU. The default image runs
**ONNX Runtime only, without PyTorch** (1.43 GB). The PyTorch backend is an optional build target
(3.15 GB). Both use the evaluated preprocessing (square letterbox, OpenCV resize: ADR-016) and
return identical detections.

```bash
make docker-build && make docker-run           # ONNX image: http://localhost:7860/ui, API docs at /docs
make docker-build-pytorch && make docker-run-pytorch   # the PyTorch backend instead
make serve                                     # without Docker (local weights in runs/<run_id>/weights/)
```

```bash
curl -F "file=@app/examples/2008_000982.jpg;type=image/jpeg" localhost:7860/predict
curl -F "file=@app/examples/2008_000982.jpg;type=image/jpeg" localhost:7860/predict/annotated -o out.png
```

| Endpoint | Purpose |
|---|---|
| `GET /health` | status, model, version, git sha |
| `GET /model-info` | classes, backend, image size, default threshold, val/test metrics (read from `results/`) |
| `POST /predict` | multipart image (JPEG/PNG/WebP, ≤10 MB); query `conf`, `classes` (comma-separated VOC names), `backend` |
| `POST /predict/annotated` | same, returns a PNG with boxes |

Errors:
- 415: unsupported type;
- 413: too large;
- 400: undecodable;
- 422: unknown class, bad parameter, or a `backend` this server does not run.

### Batch prediction

```bash
uv run vocdet predict --images my_photos/ --out predictions/ [--backend onnx|pytorch] [--conf 0.5] [--classes dog,cat]
```

This writes `predictions/annotated/*.png`, `detections.json` (per image: size, time, detections) and
`detections.csv` (one row per box), through the same code path as the service.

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
