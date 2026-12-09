"""Python vs browser parity: the same val images through OnnxBackend and through web/ (ADR-017).

Usage: uv run python scripts/web_parity.py [--images 20] [--conf 0.1]
       [--backend wasm|webgpu] [--variant fp32|fp16] [--val-map]

Builds the static site with a local copy of the FP32 model, serves it on localhost, opens it in
headless Chromium (Playwright) and calls the page's window.vocdet.detectUrl on each image. The same
images go through vocdet.inference.detector.OnnxBackend with resize="bilinear", the browser's exact
resize (OpenCV's fixed-point resize differs by up to one intensity level; its effect on val mAP is
measured separately by scripts/export_onnx.py). Detections above --conf are matched one to
one (same class, highest IoU) and must agree: every detection clearly above the threshold has a
partner, boxes within BOX_TOL pixels, scores within SCORE_TOL. Detections within MARGIN of the
threshold may appear on one side only, because tiny pixel differences move scores across it.
Writes results/runs/<run_id>/web_parity.json (WASM FP32) or web_parity_<backend>_<variant>.json.
Val only. --backend webgpu launches Chromium with Vulkan, which reaches the machine's real GPU
(checked: Intel Gen12, shader-f16), and forces the page onto WebGPU; FP16 only runs there, and its
reference is the same FP16 graph in onnxruntime (CPU). GPU arithmetic differs from the CPU reference
(summation order, and half precision for FP16), so those paths get wider tolerances, fixed before
the first run: TOLERANCES below.

--val-map runs every val image through the page at the mAP confidence (0.001) and scores the
browser's detections with the one evaluator: the accuracy of the path visitors actually get.
Writes web_val_map_<backend>_<variant>.json.
"""

import argparse
import functools
import http.server
import json
import shutil
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np
from PIL import Image

from build_web import build
from vocdet.config import DeployConfig, load_job_config
from vocdet.constants import VOC_CLASSES
from vocdet.data.splits import load_splits
from vocdet.eval.error_analysis import box_iou
from vocdet.eval.predict import SCORE_THRESHOLD
from vocdet.inference.detector import OnnxBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
# (box pixels in the original image, score). WASM FP32: same algorithm and precision, only float
# noise. WebGPU FP32: different summation order on the GPU. WebGPU FP16: half precision (relative
# 1e-3, ~0.6 px at 640 px) on both sides, but different hardware.
TOLERANCES = {
    ("wasm", "fp32"): (0.05, 1e-3),
    ("webgpu", "fp32"): (0.1, 2e-3),
    ("webgpu", "fp16"): (1.0, 0.01),
}
MARGIN = 0.02
# A web variant is accuracy-equivalent to the evaluated model if |Δ| on val mAP50 and mAP50-95 is
# at most this (tests/test_web_records.py). Chosen on 2026-12-10, after the FP16 measurement, but
# far below the seed-to-seed spread (0.013) and the rejected INT8 loss (-0.018).
VAL_MAP_EQUIVALENCE = 0.005
GPU_FLAGS = ["--enable-unsafe-webgpu", "--enable-features=Vulkan", "--use-vulkan=native",
             "--use-angle=vulkan", "--ignore-gpu-blocklist"]  # fmt: skip


def python_detections(backend: OnnxBackend, path: Path, conf: float) -> list[dict]:
    p = backend.predict(np.asarray(Image.open(path).convert("RGB")), conf)
    return [
        {"box": b.tolist(), "score": float(s), "name": VOC_CLASSES[int(c)]}
        for b, s, c in zip(p.boxes, p.scores, p.labels, strict=True)
    ]


def compare(py: list[dict], js: list[dict], conf: float, box_tol: float, score_tol: float) -> dict:
    """Match detections one to one by class and IoU; report the worst disagreements."""
    unmatched_js = list(range(len(js)))
    box_diff, score_diff, missing = 0.0, 0.0, []
    for d in sorted(py, key=lambda d: -d["score"]):
        candidates = [k for k in unmatched_js if js[k]["name"] == d["name"]]
        if candidates:
            ious = box_iou(np.array([d["box"]]), np.array([js[k]["box"] for k in candidates]))[0]
            best = int(np.argmax(ious))
            if ious[best] > 0.5:
                k = candidates[best]
                unmatched_js.remove(k)
                box_diff = max(box_diff, float(np.abs(np.subtract(d["box"], js[k]["box"])).max()))
                score_diff = max(score_diff, abs(d["score"] - js[k]["score"]))
                continue
        missing.append(("python", d["name"], round(d["score"], 4)))
    missing += [("js", js[k]["name"], round(js[k]["score"], 4)) for k in unmatched_js]
    serious = [m for m in missing if m[2] > conf + MARGIN]
    return {
        "python": len(py),
        "js": len(js),
        "max_box_diff_px": box_diff,
        "max_score_diff": score_diff,
        "unmatched_near_threshold": [m for m in missing if m[2] <= conf + MARGIN],
        "unmatched": serious,
        "ok": not serious and box_diff <= box_tol and score_diff <= score_tol,
    }


def write_val_map(page, ids: list[str], cfg: DeployConfig, args: argparse.Namespace) -> int:
    """Score the browser's detections on all of val with the one evaluator."""
    import pandas as pd

    from vocdet.eval.evaluator import evaluate
    from vocdet.eval.schema import Prediction, ground_truth_from_annotations

    predictions = []
    for image_id in ids:
        js = page.evaluate(
            "([u, c]) => window.vocdet.detectUrl(u, c)", [f"val/{image_id}.jpg", SCORE_THRESHOLD]
        )
        predictions.append(
            Prediction(
                image_id,
                np.array([d["box"] for d in js], dtype=np.float32).reshape(-1, 4),
                np.array([d["score"] for d in js], dtype=np.float32),
                np.array([VOC_CLASSES.index(d["name"]) for d in js], dtype=np.int64),
            )
        )
    annotations = pd.read_parquet(args.data_dir / "annotations.parquet")
    metrics = evaluate(predictions, ground_truth_from_annotations(annotations, ids))
    evaluated = json.loads(
        (REPO_ROOT / "results" / "runs" / cfg.run_id / "metrics.json").read_text()
    )
    result = {
        "backend": args.backend,
        "variant": args.variant,
        "images": len(ids),
        "browser": page.inner_text("#backend"),
        "val_map50": metrics["map50"],
        "val_map50_95": metrics["map50_95"],
        "delta_map50_vs_evaluated": metrics["map50"] - evaluated["map50"],
        "delta_map50_95_vs_evaluated": metrics["map50_95"] - evaluated["map50_95"],
    }
    out = (
        REPO_ROOT
        / "results"
        / "runs"
        / cfg.run_id
        / f"web_val_map_{args.backend}_{args.variant}.json"
    )
    out.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))  # noqa: T201
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "voc_prepared")
    parser.add_argument("--backend", choices=("wasm", "webgpu"), default="wasm")
    parser.add_argument("--variant", choices=("fp32", "fp16"), default="fp32")
    parser.add_argument("--val-map", action="store_true", help="Score all val images (mAP).")
    args = parser.parse_args()
    if (args.backend, args.variant) not in TOLERANCES:
        sys.exit("the page runs FP16 only on WebGPU (WASM stays FP32)")
    box_tol, score_tol = TOLERANCES[(args.backend, args.variant)]

    from playwright.sync_api import sync_playwright

    cfg = load_job_config(REPO_ROOT / "configs" / "deploy.yaml", DeployConfig)
    weights = REPO_ROOT / "runs" / cfg.run_id / "weights"
    onnx, onnx16 = weights / "best.onnx", weights / "best_fp16.onnx"
    ids = load_splits(REPO_ROOT / "splits")["val"]
    ids = ids if args.val_map else ids[: args.images]
    reference = onnx16 if args.variant == "fp16" else onnx
    backend = OnnxBackend(reference, cfg.imgsz, resize="bilinear")

    with tempfile.TemporaryDirectory() as tmp:
        site = build(Path(tmp) / "site", "model.onnx", onnx, cfg)
        shutil.copyfile(onnx, site / "model.onnx")
        shutil.copyfile(onnx16, site / "model_fp16.onnx")
        (site / "val").mkdir()
        for image_id in ids:
            src = args.data_dir / "yolo" / "images" / "val" / f"{image_id}.jpg"
            shutil.copyfile(src, site / "val" / src.name)
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        # The FP16 file is offered only when testing FP16; otherwise WebGPU would prefer it.
        fp16 = "&model_fp16=model_fp16.onnx" if args.variant == "fp16" else ""
        query = f"model=model.onnx{fp16}&backend={args.backend}"
        url = f"http://127.0.0.1:{server.server_address[1]}/index.html?{query}"

        per_image = {}
        with sync_playwright() as p:
            browser = p.chromium.launch(args=GPU_FLAGS if args.backend == "webgpu" else [])
            page = browser.new_page()
            page.goto(url)
            page.wait_for_function("window.vocdet && window.vocdet.ready", timeout=180_000)
            js_backend = page.inner_text("#backend")
            used = page.evaluate("[window.vocdet.backend, window.vocdet.precision]")
            if used != [args.backend, args.variant]:
                sys.exit(f"page ran {used}, asked for {[args.backend, args.variant]}")
            if args.val_map:
                return write_val_map(page, ids, cfg, args)
            for image_id in ids:
                js = page.evaluate(
                    "([u, c]) => window.vocdet.detectUrl(u, c)", [f"val/{image_id}.jpg", args.conf]
                )
                py = python_detections(backend, site / "val" / f"{image_id}.jpg", args.conf)
                per_image[image_id] = compare(py, js, args.conf, box_tol, score_tol)
            browser.close()
        server.shutdown()

    summary = {
        "images": len(ids),
        "conf": args.conf,
        "backend": args.backend,
        "variant": args.variant,
        "reference": reference.name,
        "tolerances": {"box_px": box_tol, "score": score_tol, "margin": MARGIN},
        "browser_backend": js_backend,
        "detections_python": sum(r["python"] for r in per_image.values()),
        "detections_js": sum(r["js"] for r in per_image.values()),
        "max_box_diff_px": max(r["max_box_diff_px"] for r in per_image.values()),
        "max_score_diff": max(r["max_score_diff"] for r in per_image.values()),
        "unmatched_near_threshold": sum(
            len(r["unmatched_near_threshold"]) for r in per_image.values()
        ),
        "all_ok": all(r["ok"] for r in per_image.values()),
        "per_image": per_image,
    }
    suffix = (
        ""
        if (args.backend, args.variant) == ("wasm", "fp32")
        else f"_{args.backend}_{args.variant}"
    )
    out = REPO_ROOT / "results" / "runs" / cfg.run_id / f"web_parity{suffix}.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_image"}, indent=2))  # noqa: T201
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
