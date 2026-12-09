"""Publish the static demo to the Hugging Face Space (ADR-017, replaces the Docker deploy of P7.7).

Usage: uv run python scripts/deploy_space.py [--space nikaata007/vocdet-demo] [--dry-run]

Builds dist/space with scripts/build_web.py (model URL pinned in configs/deploy.yaml), checks that
the pinned model files (FP32, and FP16 for WebGPU) download without a token and match their sha256
(the page loads them anonymously from visitors' browsers), then uploads the folder to the Space in
one commit. The Space must exist already, with SDK "static".
"""

import argparse
import hashlib
import os
import sys
import urllib.request
from pathlib import Path

from build_web import HUB, build, fp16_url
from vocdet.config import DeployConfig, load_job_config

REPO_ROOT = Path(__file__).resolve().parents[1]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--space", default="nikaata007/vocdet-demo")
    parser.add_argument("--dry-run", action="store_true", help="Build and check, upload nothing.")
    args = parser.parse_args()

    cfg = load_job_config(REPO_ROOT / "configs" / "deploy.yaml", DeployConfig)
    if not (cfg.web_model_revision and cfg.web_model_file and cfg.web_model_sha256):
        sys.exit("configs/deploy.yaml has no web_model_*; run scripts/upload_weights.py first")
    repo = cfg.web_model_repo or cfg.hub_repo
    url = f"{HUB}/{repo}/resolve/{cfg.web_model_revision}/{cfg.web_model_file}"
    url16 = fp16_url(cfg)
    checks = (
        [(url, cfg.web_model_sha256), (url16, cfg.web_model_fp16_sha256)]
        if url16
        else [(url, cfg.web_model_sha256)]
    )
    for model_url, expected in checks:
        with urllib.request.urlopen(
            model_url, timeout=300
        ) as response:  # anonymous, like a visitor
            digest = hashlib.sha256(response.read()).hexdigest()
        if digest != expected:
            sys.exit(f"{model_url} has sha256 {digest}, expected {expected}")
    onnx = REPO_ROOT / "runs" / cfg.run_id / "weights" / "best.onnx"
    site = build(REPO_ROOT / "dist" / "space", url, onnx, cfg, url16)
    print(f"built {site}; {len(checks)} model file(s) download anonymously, sha256 verified")  # noqa: T201
    if args.dry_run:
        return 0

    from huggingface_hub import HfApi

    api = HfApi(token=os.environ["HF_TOKEN"])
    sdk = api.space_info(args.space).sdk
    if sdk != "static":
        sys.exit(f"{args.space} has SDK {sdk!r}; the demo needs a static Space")
    commit = api.upload_folder(
        repo_id=args.space,
        repo_type="space",
        folder_path=str(site),
        commit_message=f"Deploy web demo ({cfg.run_id}, model {cfg.web_model_revision[:7]})",
    )
    print(f"https://huggingface.co/spaces/{args.space} updated: {commit.oid}")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
