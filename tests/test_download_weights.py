"""app/download_weights.py: the URL pins a Hub commit taken from configs/deploy.yaml."""

from pathlib import Path

import yaml
from app.download_weights import weights_url

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_url_uses_the_pinned_commit_not_a_branch() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "deploy.yaml").read_text())
    url = weights_url(cfg)
    assert url == (
        f"https://huggingface.co/{cfg['hub_repo']}/resolve/{cfg['hub_revision']}/{cfg['hub_filename']}"
    )
    assert "/resolve/main/" not in url and len(cfg["hub_revision"]) == 40
