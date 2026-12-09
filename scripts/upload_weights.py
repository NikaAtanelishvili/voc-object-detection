"""Upload the deployed ONNX models and a model card to the Hub, and pin the commit (ADR-017, P7.6).

Usage: uv run python scripts/upload_weights.py [--dry-run]   (needs HF_TOKEN with write access)

One commit to configs/deploy.yaml's hub_repo adds <run_id>/onnx/best.onnx (FP32, what the web demo
loads), <run_id>/onnx/best_fp16.onnx and README.md (the model card). The card is generated from
results/ (metrics, variant sizes and deltas, browser parity), so no number in it is typed by hand.
INT8 is measured but not published (its val loss is larger than the seed-to-seed spread). The
commit hash and the FP32 file's sha256 are then written into configs/deploy.yaml (web_model_*).
"""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

import yaml

from vocdet.config import DeployConfig, load_job_config

REPO_ROOT = Path(__file__).resolve().parents[1]
DEPLOY = REPO_ROOT / "configs" / "deploy.yaml"
GITHUB = "https://github.com/NikaAtanelishvili/voc-object-detection"


def model_card(cfg: DeployConfig) -> str:
    run_dir = REPO_ROOT / "results" / "runs" / cfg.run_id
    val = json.loads((run_dir / "metrics.json").read_text())
    test = json.loads((run_dir / "metrics_test.json").read_text())
    variants = json.loads((run_dir / "onnx_variants.json").read_text())
    parity = json.loads((run_dir / "web_parity.json").read_text())
    threshold = json.loads((run_dir / "operating_threshold.json").read_text())
    n_train = json.loads((run_dir / "run_meta.json").read_text())["num_train_images"]

    def row(name: str, v: dict) -> str:
        file = v["file"] if name != "int8" else "(not published)"
        return (
            f"| {name} | {file} | {v['bytes'] / 1e6:.1f} MB "
            f"| {v['delta_map50_vs_pytorch']:+.4f} | {v['delta_map50_95_vs_pytorch']:+.4f} |"
        )

    rows = "\n".join(row(name, v) for name, v in variants["variants"].items())
    browser = variants["browser_preprocessing"]
    b50, b5095 = browser["delta_map50_vs_pytorch"], browser["delta_map50_95_vs_pytorch"]
    test_label = "test (VOC2012 official val, 5823 images, evaluated once)"
    return f"""---
license: agpl-3.0
library_name: onnx
pipeline_tag: object-detection
tags: [yolo, pascal-voc, onnx, onnxruntime-web]
datasets: [pascal-voc-2012]
---

# VOC object detection models

Checkpoints from [{GITHUB.split("/", 3)[3]}]({GITHUB}): Pascal VOC 2012 detection (20 classes),
comparing torchvision Faster R-CNN with Ultralytics YOLO26. Each `<run_id>/weights/best.pt` is the
best checkpoint of one experiment; `<run_id>` names the experiment (see the repository).

## Deployed model: {cfg.exp_id} ({cfg.run_id})

YOLO26s fine-tuned on VOC 2012 train ({n_train} images) from COCO weights, with all 20 COCO head
rows copied and a short low-learning-rate schedule. It runs in the browser demo from
`{cfg.run_id}/onnx/best.onnx` (static 1×3×640×640 input, raw head output, NMS done by the caller).

| Split | mAP50 | mAP50-95 |
|---|---|---|
| val (572 images) | {val["map50"]:.4f} | {val["map50_95"]:.4f} |
| {test_label} | {test["map50"]:.4f} | {test["map50_95"]:.4f} |

COCO-style mAP (101-point interpolation, difficult objects ignored) from one evaluator for every
model. This configuration was designed after looking at val results; the test numbers, produced
once after model selection, are the unbiased estimate. Default confidence for display:
{threshold["operating_threshold"]["threshold"]:.2f} (F1-optimal on val).

## ONNX variants (val, deltas to the PyTorch checkpoint)

| Variant | File | Size | Δ mAP50 | Δ mAP50-95 |
|---|---|---|---|---|
{rows}

The browser resizes images with float bilinear instead of OpenCV's fixed point: on val that changes
mAP50 by {b50:+.4f} and mAP50-95 by {b5095:+.4f}.
A parity test on {parity["images"]} val images found browser and Python detections equal within
{parity["max_box_diff_px"]:.1e} px and {parity["max_score_diff"]:.1e} in score.

## Preprocessing and postprocessing

Letterbox to 640×640 (scale to fit, keep the aspect ratio, centre, pad with 114), RGB in [0, 1].
Output `(1, 24, 8400)`: box centre/size in letterbox pixels and 20 class scores. Keep each anchor's
best class, scores above the threshold, class-aware NMS at IoU 0.7, top 300, then undo the
letterbox.
Class names are in the ONNX metadata (COCO spelling of the VOC classes, in VOC order).

## Limitations

- Trained and evaluated on Pascal VOC only; 20 classes; small objects are the weakest area.
- One training seed per configuration.
- License: AGPL-3.0, because the model derives from Ultralytics YOLO26. VOC images are Flickr
  images under their own terms.
"""


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dry-run", action="store_true", help="Print the card, upload nothing.")
    args = parser.parse_args()

    cfg = load_job_config(DEPLOY, DeployConfig)
    card = model_card(cfg)
    if args.dry_run:
        print(card)  # noqa: T201  (script output)
        return 0

    from huggingface_hub import CommitOperationAdd, HfApi

    variants = json.loads(
        (REPO_ROOT / "results" / "runs" / cfg.run_id / "onnx_variants.json").read_text()
    )["variants"]
    weights_dir = REPO_ROOT / "runs" / cfg.run_id / "weights"
    for name in ("fp32", "fp16"):
        path = weights_dir / variants[name]["file"]
        if hashlib.sha256(path.read_bytes()).hexdigest() != variants[name]["sha256"]:
            sys.exit(
                f"{path} is not the measured file (sha256 differs); rerun scripts/export_onnx.py"
            )
    folder = f"{cfg.run_id}/onnx"
    operations = [
        CommitOperationAdd(f"{folder}/best.onnx", weights_dir / variants["fp32"]["file"]),
        CommitOperationAdd(f"{folder}/best_fp16.onnx", weights_dir / variants["fp16"]["file"]),
        CommitOperationAdd("README.md", card.encode()),
    ]
    api = HfApi(token=os.environ["HF_TOKEN"])
    commit = api.create_commit(
        cfg.hub_repo, operations, commit_message=f"Add ONNX models of {cfg.run_id} and model card"
    )
    deploy = yaml.safe_load(DEPLOY.read_text())
    deploy |= {
        "web_model_repo": cfg.hub_repo,
        "web_model_file": f"{folder}/best.onnx",
        "web_model_revision": commit.oid,
        "web_model_sha256": variants["fp32"]["sha256"],
    }
    text = DEPLOY.read_text().split("\nexp_id:")[0]  # keep the header comment
    DEPLOY.write_text(text + "\n" + yaml.safe_dump(deploy, sort_keys=False))
    print(f"commit {commit.oid}; configs/deploy.yaml updated")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
