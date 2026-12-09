"""Recorded browser checks (scripts/web_parity.py output in results/): what CI can verify without a
browser or GPU. FP32 parity stays strict; FP16 per-box parity is a known, recorded failure; FP16 is
accepted on val-mAP equivalence (ADR-017, DEVIATIONS 2026-12-10). No tolerance is loosened: each
record must carry exactly the tolerances defined in web_parity.py.
"""

import json
from pathlib import Path

import pytest

from vocdet.config import DeployConfig, load_job_config
from web_parity import TOLERANCES, VAL_MAP_EQUIVALENCE

REPO_ROOT = Path(__file__).resolve().parents[1]
CFG = load_job_config(REPO_ROOT / "configs" / "deploy.yaml", DeployConfig)
RUN = REPO_ROOT / "results" / "runs" / CFG.run_id
PARITY = {
    ("wasm", "fp32"): "web_parity.json",
    ("webgpu", "fp32"): "web_parity_webgpu_fp32.json",
    ("webgpu", "fp16"): "web_parity_webgpu_fp16.json",
}


def record(name: str) -> dict:
    return json.loads((RUN / name).read_text())


@pytest.mark.parametrize("path", list(PARITY))
def test_records_use_the_defined_tolerances(path: tuple[str, str]) -> None:
    box, score = TOLERANCES[path]
    assert record(PARITY[path])["tolerances"] == {"box_px": box, "score": score, "margin": 0.02}
    assert record(PARITY[path])["images"] == 20


@pytest.mark.parametrize("path", [("wasm", "fp32"), ("webgpu", "fp32")])
def test_fp32_parity_is_strict(path: tuple[str, str]) -> None:
    r = record(PARITY[path])
    assert r["all_ok"] and r["detections_python"] == r["detections_js"]
    assert (
        r["max_box_diff_px"] <= TOLERANCES[path][0] and r["max_score_diff"] <= TOLERANCES[path][1]
    )


@pytest.mark.xfail(
    strict=True,
    reason="WebGPU FP16 computes in half precision on the GPU; the CPU FP16 reference upcasts most "
    "of the graph, so boxes move up to ~4 px (13/20 images within 1.0 px). Accepted on val mAP "
    "instead (test_browser_val_map_is_equivalent_to_the_evaluated_model). strict=True flags it "
    "if it ever starts passing.",
)
def test_fp16_per_box_parity() -> None:
    assert record(PARITY[("webgpu", "fp16")])["all_ok"]


@pytest.mark.parametrize("variant", ["fp16", "fp32"])
def test_browser_val_map_is_equivalent_to_the_evaluated_model(variant: str) -> None:
    r = record(f"web_val_map_webgpu_{variant}.json")
    assert r["images"] == 572  # all of val
    assert abs(r["delta_map50_vs_evaluated"]) <= VAL_MAP_EQUIVALENCE
    assert abs(r["delta_map50_95_vs_evaluated"]) <= VAL_MAP_EQUIVALENCE


def test_fp16_val_map_record() -> None:
    """The number the reports quote: FP16 on WebGPU is +0.0005 mAP50 vs the evaluated model."""
    r = record("web_val_map_webgpu_fp16.json")
    assert r["delta_map50_vs_evaluated"] == pytest.approx(0.0005, abs=5e-5)
    assert r["browser"].endswith("(webgpu fp16)")
