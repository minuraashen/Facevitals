"""Paired HR metrics against a hand-computed fixture."""

import numpy as np
import pytest

from facevitals.evaluation import clip_estimate, paired_metrics, subject_level


def test_hand_computed_fixture():
    # d = pred - ref = [-2, 2, -5]; the 4th clip has no prediction (coverage 75 %)
    m = paired_metrics([70, 82, 95, np.nan], [72, 80, 100, 60])
    assert (m["n"], m["n_total"], m["coverage_pct"]) == (3, 4, 75.0)
    assert m["mae"] == pytest.approx(3.0)
    assert m["rmse"] == pytest.approx(np.sqrt(11.0))
    assert m["bias"] == pytest.approx(-5 / 3)
    assert m["sd"] == pytest.approx(np.sqrt(74 / 3 / 2))  # sum of squared deviations 74/3, N-1 = 2
    assert m["loa_low"] == pytest.approx(-5 / 3 - 1.96 * np.sqrt(37 / 3))
    assert m["loa_high"] == pytest.approx(-5 / 3 + 1.96 * np.sqrt(37 / 3))
    assert m["pearson_r"] == pytest.approx(352 / np.sqrt((938 / 3) * 416))
    assert m["acc_5bpm_pct"] == 100.0  # |d| = 5 counts as within 5 bpm


def test_within_5_bpm_boundary_and_tolerance():
    m = paired_metrics([80, 85.01, 60], [80, 80, 66])
    assert m["acc_5bpm_pct"] == pytest.approx(100 / 3)
    assert paired_metrics([80, 85.01, 60], [80, 80, 66], tol_bpm=10)["acc_10bpm_pct"] == 100.0


def test_degenerate_cases():
    m = paired_metrics([np.nan, np.nan], [70, 80])
    assert m["n"] == 0 and m["coverage_pct"] == 0 and np.isnan(m["mae"])
    m = paired_metrics([70, 75], [72, 80])
    assert np.isnan(m["pearson_r"]) and m["mae"] == pytest.approx(3.5)  # r needs 3 pairs
    with pytest.raises(ValueError):
        paired_metrics([70], [np.nan])


def test_clip_estimate_and_subject_level():
    assert clip_estimate([None, 70, 72, 90]) == 72
    assert np.isnan(clip_estimate([None, None]))
    ids, p, r = subject_level(["a", "a", "b", "c"], [70, np.nan, 80, np.nan], [72, 90, 78, 60])
    assert ids == ["a", "b", "c"]
    np.testing.assert_allclose(p, [70, 80, np.nan])
    np.testing.assert_allclose(r, [72, 78, 60])  # subject a: reference over its scored clip only
