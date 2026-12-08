"""Download the pinned checkpoint at Docker build time and verify it (P7.4, ADR-016).

Usage: python app/download_weights.py configs/deploy.yaml /models/best.pt [--token-file PATH]

The URL is built from configs/deploy.yaml: <repo>/resolve/<commit>/<file> on the Hugging Face Hub, a
fixed commit, never a branch. A token file is only needed while the model repo is private (a Docker
build secret, so the token never lands in an image layer). The file is accepted only if its sha256
equals weights_sha256; otherwise the build fails.
"""

import argparse
import hashlib
import sys
import urllib.request
from pathlib import Path

import yaml

HUB = "https://huggingface.co"


def weights_url(cfg: dict) -> str:
    return f"{HUB}/{cfg['hub_repo']}/resolve/{cfg['hub_revision']}/{cfg['hub_filename']}"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("config", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--token-file", type=Path, help="Hub token, for a private repo only.")
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text())
    request = urllib.request.Request(weights_url(cfg))
    token = (
        args.token_file.read_text().strip() if args.token_file and args.token_file.exists() else ""
    )
    if token:
        request.add_header("Authorization", f"Bearer {token}")
    with urllib.request.urlopen(request, timeout=300) as response:
        data = response.read()
    digest = hashlib.sha256(data).hexdigest()
    if digest != cfg["weights_sha256"]:
        sys.exit(f"sha256 {digest} does not match the pinned {cfg['weights_sha256']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_bytes(data)
    print(f"{args.out}: {len(data)} bytes, sha256 verified")  # noqa: T201  (build log)
    return 0


if __name__ == "__main__":
    sys.exit(main())
