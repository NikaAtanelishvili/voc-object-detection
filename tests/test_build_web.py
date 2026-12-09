"""build_web.py: the site config is generated from results/ and the model's own class names."""

import json
from pathlib import Path

from build_web import build
from test_onnx_backend import raw_output, tiny_model
from vocdet.config import DeployConfig, load_job_config
from vocdet.constants import VOC_CLASSES

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_site_config_comes_from_results_and_model_metadata(tmp_path: Path) -> None:
    cfg = load_job_config(REPO_ROOT / "configs" / "deploy.yaml", DeployConfig)
    model = tiny_model(tmp_path / "tiny.onnx", raw_output([(320, 320, 10, 10, 0, 0.9)]))
    site = build(tmp_path / "site", "model.onnx", model, cfg)

    config = json.loads((site / "config.json").read_text())
    run_dir = REPO_ROOT / "results" / "runs" / cfg.run_id
    threshold = json.loads((run_dir / "operating_threshold.json").read_text())
    assert config["threshold"] == threshold["operating_threshold"]["threshold"]
    assert config["labels"] == list(VOC_CLASSES)
    assert config["model"] == {"url": "model.onnx", "url_fp16": None, "run_id": cfg.run_id}
    assert {"index.html", "detector.js", "config.json", "README.md"} <= {
        p.name for p in site.iterdir()
    }
    assert len(config["examples"]) == 6 and (site / "examples" / "NOTICE.md").exists()
    assert "sdk: static" in (site / "README.md").read_text()
