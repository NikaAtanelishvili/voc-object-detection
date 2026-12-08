"""Python vs browser parity: the same val images through OnnxBackend and through web/ (ADR-017).

Usage: uv run python scripts/web_parity.py [--images 20] [--conf 0.1]

Builds the static site with a local copy of the FP32 model, serves it on localhost, opens it in
headless Chromium (Playwright) and calls the page's window.vocdet.detectUrl on each image. The same
images go through vocdet.inference.detector.OnnxBackend with resize="bilinear", the browser's exact
resize (OpenCV's fixed-point resize differs by up to one intensity level; its effect on val mAP is
measured separately by scripts/export_onnx.py). Detections above --conf are matched one to
one (same class, highest IoU) and must agree: every detection clearly above the threshold has a
partner, boxes within BOX_TOL pixels, scores within SCORE_TOL. Detections within MARGIN of the
threshold may appear on one side only, because tiny pixel differences move scores across it.
Writes results/runs/<run_id>/web_parity.json. Val only. Headless Chromium has no WebGPU, so this
checks the WASM backend; WebGPU runs the same graph and the same JS pre/postprocessing.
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
from vocdet.inference.detector import OnnxBackend

REPO_ROOT = Path(__file__).resolve().parents[1]
BOX_TOL = 0.05  # pixels in the original image; same algorithm on both sides, only float noise
SCORE_TOL = 1e-3
MARGIN = 0.02


def python_detections(backend: OnnxBackend, path: Path, conf: float) -> list[dict]:
    p = backend.predict(np.asarray(Image.open(path).convert("RGB")), conf)
    return [
        {"box": b.tolist(), "score": float(s), "name": VOC_CLASSES[int(c)]}
        for b, s, c in zip(p.boxes, p.scores, p.labels, strict=True)
    ]


def compare(py: list[dict], js: list[dict], conf: float) -> dict:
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
        "ok": not serious and box_diff <= BOX_TOL and score_diff <= SCORE_TOL,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--images", type=int, default=20)
    parser.add_argument("--conf", type=float, default=0.1)
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "voc_prepared")
    args = parser.parse_args()

    from playwright.sync_api import sync_playwright

    cfg = load_job_config(REPO_ROOT / "configs" / "deploy.yaml", DeployConfig)
    onnx = REPO_ROOT / "runs" / cfg.run_id / "weights" / "best.onnx"
    ids = load_splits(REPO_ROOT / "splits")["val"][: args.images]
    backend = OnnxBackend(onnx, cfg.imgsz, resize="bilinear")

    with tempfile.TemporaryDirectory() as tmp:
        site = build(Path(tmp) / "site", "model.onnx", onnx, cfg)
        shutil.copyfile(onnx, site / "model.onnx")
        (site / "val").mkdir()
        for image_id in ids:
            src = args.data_dir / "yolo" / "images" / "val" / f"{image_id}.jpg"
            shutil.copyfile(src, site / "val" / src.name)
        handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(site))
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        url = f"http://127.0.0.1:{server.server_address[1]}/index.html?model=model.onnx"

        per_image = {}
        with sync_playwright() as p:
            browser = p.chromium.launch()
            page = browser.new_page()
            page.goto(url)
            page.wait_for_function("window.vocdet && window.vocdet.ready", timeout=180_000)
            js_backend = page.inner_text("#backend")
            for image_id in ids:
                js = page.evaluate(
                    "([u, c]) => window.vocdet.detectUrl(u, c)", [f"val/{image_id}.jpg", args.conf]
                )
                py = python_detections(backend, site / "val" / f"{image_id}.jpg", args.conf)
                per_image[image_id] = compare(py, js, args.conf)
            browser.close()
        server.shutdown()

    summary = {
        "images": len(ids),
        "conf": args.conf,
        "tolerances": {"box_px": BOX_TOL, "score": SCORE_TOL, "margin": MARGIN},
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
    out = REPO_ROOT / "results" / "runs" / cfg.run_id / "web_parity.json"
    out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "per_image"}, indent=2))  # noqa: T201
    return 0 if summary["all_ok"] else 1


if __name__ == "__main__":
    sys.exit(main())
