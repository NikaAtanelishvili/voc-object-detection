"""app/download_weights.py: the URL pins a Hub commit taken from configs/deploy.yaml."""

from pathlib import Path

import yaml
from app.download_weights import weights_url

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_urls_use_the_pinned_commits_not_a_branch() -> None:
    cfg = yaml.safe_load((REPO_ROOT / "configs" / "deploy.yaml").read_text())
    url, sha = weights_url(cfg, "pytorch")
    assert url == (
        f"https://huggingface.co/{cfg['hub_repo']}/resolve/{cfg['hub_revision']}/{cfg['hub_filename']}"
    )
    assert sha == cfg["weights_sha256"]
    url, sha = weights_url(cfg, "onnx")
    assert url.endswith(f"/resolve/{cfg['web_model_revision']}/{cfg['web_model_file']}")
    assert sha == cfg["web_model_sha256"]
    for revision in (cfg["hub_revision"], cfg["web_model_revision"]):
        assert len(revision) == 40
