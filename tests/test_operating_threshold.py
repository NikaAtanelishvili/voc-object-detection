"""operating_threshold.py: F1 from TIDE-lite counts, with Ignored counting as neither TP nor FP."""

import pytest

from operating_threshold import f1_at


def counts(**kw: int) -> dict:
    base = dict.fromkeys(("TP", "Cls", "Loc", "Both", "Dupe", "Bkg", "Ignored", "Miss"), 0)
    return base | kw


def test_f1_from_counts() -> None:
    precision, recall, f1 = f1_at(counts(TP=6, Loc=1, Bkg=1, Miss=2, Ignored=5))
    assert precision == pytest.approx(6 / 8) and recall == pytest.approx(6 / 8)
    assert f1 == pytest.approx(12 / 16)


def test_no_detections_and_no_objects_gives_zero() -> None:
    assert f1_at(counts()) == (0.0, 0.0, 0.0)
