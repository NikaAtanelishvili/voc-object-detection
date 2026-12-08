"""Export the deployed model to ONNX (FP32, FP16, INT8) and measure each variant on val (ADR-017).

Usage: uv run python scripts/export_onnx.py [--calibration 200]

Reads configs/deploy.yaml, writes runs/<run_id>/weights/best{,_fp16,_int8}.onnx (gitignored; the web
demo loads them from the Hub), and results/runs/<run_id>/onnx_variants.json: size, sha256, val mAP
through the one evaluator, and the delta to the recorded PyTorch val metrics. INT8 is calibrated on
a seeded sample of train images. Val only.
"""

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from vocdet.config import DeployConfig, load_job_config
from vocdet.data.splits import load_splits
from vocdet.eval.evaluator import evaluate
from vocdet.eval.predict import SCORE_THRESHOLD
from vocdet.eval.schema import Prediction, ground_truth_from_annotations
from vocdet.inference.detector import OnnxBackend, check_sha256
from vocdet.optimize.export import export_onnx, to_fp16, to_int8

REPO_ROOT = Path(__file__).resolve().parents[1]


def val_metrics(
    model: Path, data_dir: Path, ids: list[str], gt: list, resize: str = "opencv"
) -> dict:
    backend = OnnxBackend(model, resize=resize)
    predictions = []
    for image_id in ids:
        image = np.asarray(
            Image.open(data_dir / "yolo/images/val" / f"{image_id}.jpg").convert("RGB")
        )
        p = backend.predict(image, SCORE_THRESHOLD)
        predictions.append(Prediction(image_id, p.boxes, p.scores, p.labels))
    return evaluate(predictions, gt)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--calibration", type=int, default=200, help="Train images for INT8.")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "voc_prepared")
    args = parser.parse_args()

    cfg = load_job_config(REPO_ROOT / "configs" / "deploy.yaml", DeployConfig)
    weights_dir = REPO_ROOT / "runs" / cfg.run_id / "weights"
    check_sha256(weights_dir / "best.pt", cfg.weights_sha256)
    fp32 = export_onnx(weights_dir / "best.pt", weights_dir / "best.onnx", cfg.imgsz)
    fp16 = to_fp16(fp32, weights_dir / "best_fp16.onnx")
    train = load_splits(REPO_ROOT / "splits")["train"]
    sample = random.Random(0).sample(train, args.calibration)
    calibration = [args.data_dir / "yolo/images/train" / f"{i}.jpg" for i in sample]
    int8 = to_int8(fp32, weights_dir / "best_int8.onnx", calibration, cfg.imgsz)

    ids = load_splits(REPO_ROOT / "splits")["val"]
    gt = ground_truth_from_annotations(pd.read_parquet(args.data_dir / "annotations.parquet"), ids)
    recorded = json.loads((REPO_ROOT / "results/runs" / cfg.run_id / "metrics.json").read_text())
    variants = {}
    for name, path in (("fp32", fp32), ("fp16", fp16), ("int8", int8)):
        m = val_metrics(path, args.data_dir, ids, gt)
        variants[name] = {
            "file": path.name,
            "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "val_map50": m["map50"],
            "val_map50_95": m["map50_95"],
            "delta_map50_vs_pytorch": m["map50"] - recorded["map50"],
            "delta_map50_95_vs_pytorch": m["map50_95"] - recorded["map50_95"],
        }
        print(name, json.dumps(variants[name]))  # noqa: T201  (script output)
    # The browser resizes with float bilinear (web/detector.js), not OpenCV's fixed point.
    browser = val_metrics(fp32, args.data_dir, ids, gt, resize="bilinear")
    browser_preprocessing = {
        "variant": "fp32",
        "resize": "bilinear (web/detector.js)",
        "val_map50": browser["map50"],
        "val_map50_95": browser["map50_95"],
        "delta_map50_vs_pytorch": browser["map50"] - recorded["map50"],
        "delta_map50_95_vs_pytorch": browser["map50_95"] - recorded["map50_95"],
    }
    print("browser", json.dumps(browser_preprocessing))  # noqa: T201
    result = {
        "run_id": cfg.run_id,
        "pytorch_val": {"map50": recorded["map50"], "map50_95": recorded["map50_95"]},
        "int8_calibration": {"split": "train", "images": args.calibration, "seed": 0},
        "variants": variants,
        "browser_preprocessing": browser_preprocessing,
    }
    out = REPO_ROOT / "results/runs" / cfg.run_id / "onnx_variants.json"
    out.write_text(json.dumps(result, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
