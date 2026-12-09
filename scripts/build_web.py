"""Assemble the static Hugging Face Space: web/ + config.json + examples + Space README (ADR-017).

Usage: uv run python scripts/build_web.py [--out dist/space] [--model-url URL] [--onnx PATH]

config.json carries everything the page shows or needs, generated rather than typed: the model
URL (the public model repo at a pinned commit, from configs/deploy.yaml), the class names per model
index (read from the ONNX metadata through build_class_map, so COCO-spelled E6 names map to VOC),
the default threshold (val F1-optimal) and the val/test mAP50 (from results/). --model-url
overrides the URL, e.g. a local file for scripts/web_parity.py.
"""

import argparse
import ast
import json
import shutil
import sys
from pathlib import Path

from vocdet.config import DeployConfig, load_job_config
from vocdet.constants import VOC_CLASSES
from vocdet.eval.predict import build_class_map

REPO_ROOT = Path(__file__).resolve().parents[1]
HUB = "https://huggingface.co"
SPACE_README = """---
title: VOC object detector
emoji: 🔎
colorFrom: red
colorTo: gray
sdk: static
app_file: index.html
license: agpl-3.0
# Cross-origin isolation (COOP + COEP) enables SharedArrayBuffer, so ONNX Runtime Web runs WASM on
# several threads. The model (huggingface.co) and onnxruntime-web (jsDelivr) send CORS headers, so
# they still load under require-corp. Measured 2026-12-10: the page is isolated both on the direct
# *.static.hf.space URL and inside the huggingface.co Space iframe.
custom_headers:
  cross-origin-embedder-policy: require-corp
  cross-origin-opener-policy: same-origin
  cross-origin-resource-policy: cross-origin
short_description: YOLO26s on Pascal VOC, in the browser (ONNX Runtime Web)
---

# Pascal VOC object detector

YOLO26s fine-tuned on Pascal VOC 2012 (20 classes), running entirely in the browser with ONNX
Runtime Web (WebGPU, with a WASM fallback). Images never leave the device. The model loads from
[{repo}]({hub}/{repo}) at commit `{revision}`.

Source: https://github.com/NikaAtanelishvili/voc-object-detection. The model derives from
Ultralytics YOLO26 (AGPL-3.0). Example images: PASCAL VOC 2012 (Flickr; see examples/NOTICE.md).
"""


def model_labels(onnx_path: Path) -> list[str]:
    """VOC class name for each model class index, from the names Ultralytics stores in the graph."""
    import onnxruntime as ort

    session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    names = ast.literal_eval(session.get_modelmeta().custom_metadata_map["names"])
    class_map = build_class_map(names)
    return [VOC_CLASSES[class_map[i]] for i in range(len(names))]


def fp16_url(cfg: DeployConfig) -> str | None:
    """The pinned FP16 file for the WebGPU path, if configs/deploy.yaml names one."""
    if not (cfg.web_model_fp16_file and cfg.web_model_revision):
        return None
    repo = cfg.web_model_repo or cfg.hub_repo
    return f"{HUB}/{repo}/resolve/{cfg.web_model_revision}/{cfg.web_model_fp16_file}"


def build(
    out: Path, model_url: str, onnx_path: Path, cfg: DeployConfig, model_url_fp16: str | None = None
) -> Path:
    run_dir = REPO_ROOT / "results" / "runs" / cfg.run_id
    threshold = json.loads((run_dir / "operating_threshold.json").read_text())
    val = json.loads((run_dir / "metrics.json").read_text())
    test = json.loads((run_dir / "metrics_test.json").read_text())
    if out.exists():
        shutil.rmtree(out)
    (out / "examples").mkdir(parents=True)
    for name in ("index.html", "detector.js"):
        shutil.copyfile(REPO_ROOT / "web" / name, out / name)
    examples = sorted((REPO_ROOT / "app" / "examples").glob("*.jpg"))
    for path in [*examples, REPO_ROOT / "app" / "examples" / "NOTICE.md"]:
        shutil.copyfile(path, out / "examples" / path.name)
    config = {
        "imgsz": cfg.imgsz,
        "threshold": threshold["operating_threshold"]["threshold"],
        "labels": model_labels(onnx_path),
        "metrics": {"val_map50": val["map50"], "test_map50": test["map50"]},
        "model": {"url": model_url, "url_fp16": model_url_fp16, "run_id": cfg.run_id},
        "examples": [f"examples/{p.name}" for p in examples],
    }
    (out / "config.json").write_text(json.dumps(config, indent=2) + "\n")
    repo, revision = cfg.web_model_repo or cfg.hub_repo, cfg.web_model_revision or "unpublished"
    (out / "README.md").write_text(SPACE_README.format(repo=repo, revision=revision, hub=HUB))
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, default=REPO_ROOT / "dist" / "space")
    parser.add_argument(
        "--model-url", help="Default: the pinned Hub file from configs/deploy.yaml."
    )
    parser.add_argument("--onnx", type=Path, help="Local copy of the model, to read class names.")
    args = parser.parse_args()

    cfg = load_job_config(REPO_ROOT / "configs" / "deploy.yaml", DeployConfig)
    onnx_path = args.onnx or REPO_ROOT / "runs" / cfg.run_id / "weights" / "best.onnx"
    if args.model_url:
        model_url = args.model_url
    elif cfg.web_model_revision and cfg.web_model_file:
        repo = cfg.web_model_repo or cfg.hub_repo
        model_url = f"{HUB}/{repo}/resolve/{cfg.web_model_revision}/{cfg.web_model_file}"
    else:
        sys.exit(
            "configs/deploy.yaml has no web_model_revision/web_model_file yet; pass --model-url"
        )
    model_url_fp16 = None if args.model_url else fp16_url(cfg)
    print(build(args.out, model_url, onnx_path, cfg, model_url_fp16))  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
