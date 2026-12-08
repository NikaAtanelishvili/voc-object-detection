"""F1-optimal operating threshold of a run on val (PLAN.md §4, ADR-009).

Usage: uv run python scripts/operating_threshold.py <exp_id> [<exp_id> ...]

mAP is computed at confidence 0.001, but the demo and the error analysis need one confidence above
which a detection is shown. For each threshold on a 0.01 grid, the TIDE-lite matching
(eval/error_analysis.py) counts TP, false positives (Cls, Loc, Both, Dupe, Bkg; Ignored
detections on difficult objects count as neither) and misses. The threshold with the highest
F1 = 2TP / (2TP + FP + FN) is chosen.
Writes results/runs/<run_id>/operating_threshold.json. Val only.
"""

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from collect_results import MANIFEST, load_manifest
from vocdet.data.splits import load_splits
from vocdet.eval.error_analysis import analyze, summarize
from vocdet.eval.schema import ground_truth_from_annotations, read_predictions

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID = np.round(np.arange(0.05, 0.951, 0.01), 2)
FALSE_POSITIVES = ("Cls", "Loc", "Both", "Dupe", "Bkg")


def f1_at(counts: dict) -> tuple[float, float, float]:
    """(precision, recall, F1) from TIDE-lite overall counts."""
    tp, fn = counts["TP"], counts["Miss"]
    fp = sum(counts[name] for name in FALSE_POSITIVES)
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else 0.0
    return precision, recall, f1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("exp_ids", nargs="+")
    parser.add_argument("--data-dir", type=Path, default=REPO_ROOT / "data" / "voc_prepared")
    args = parser.parse_args()

    ids = load_splits(REPO_ROOT / "splits")["val"]
    gt = ground_truth_from_annotations(pd.read_parquet(args.data_dir / "annotations.parquet"), ids)
    manifest = load_manifest(MANIFEST)
    for exp_id in args.exp_ids:
        run_id = manifest[exp_id]
        predictions = read_predictions(REPO_ROOT / "runs" / run_id / "predictions_val.json")
        curve = []
        for t in GRID:
            precision, recall, f1 = f1_at(summarize(analyze(predictions, gt, float(t)))["overall"])
            curve.append(
                {"threshold": float(t), "precision": precision, "recall": recall, "f1": f1}
            )
        best = max(curve, key=lambda row: row["f1"])
        result = {"run_id": run_id, "split": "val", "operating_threshold": best, "curve": curve}
        out = REPO_ROOT / "results" / "runs" / run_id / "operating_threshold.json"
        out.write_text(json.dumps(result, indent=2) + "\n")
        print(f"{exp_id}: threshold {best['threshold']:.2f}, F1 {best['f1']:.4f}")  # noqa: T201
    return 0


if __name__ == "__main__":
    sys.exit(main())
