"""Config overrides, subject bootstrap and the sweep decision rule (synthetic numbers only)."""

import numpy as np
import pytest

from facevitals.benchmarks.round1.hr_sweep import decide, parse_variant
from facevitals.evaluation import bootstrap_ci, bootstrap_diff_ci
from facevitals.runtime import apply_overrides


def test_overrides_copy_parse_and_reject_unknown_keys():
    cfg = {"buffer": {"observation_window_s": 20, "max_gap_s": 0.5}, "rppg": {"methods": ["pos"]}}
    out = apply_overrides(cfg, ["buffer.observation_window_s=10", "rppg.methods=[green, chrom]"])
    assert out["buffer"]["observation_window_s"] == 10 and out["rppg"]["methods"] == ["green", "chrom"]
    assert cfg["buffer"]["observation_window_s"] == 20  # original untouched
    for bad in ["buffer.windw=10", "nosection.x=1", "buffer.observation_window_s", "=3"]:
        with pytest.raises((KeyError, ValueError)):
            apply_overrides(cfg, [bad])


def _data(n_subj=40, clips=3, seed=0):
    rng = np.random.default_rng(seed)
    subj = np.repeat([f"s{i}" for i in range(n_subj)], clips)
    ref = rng.uniform(60, 110, subj.size)
    return subj, ref, rng


def test_bootstrap_ci_contains_point_and_identical_predictions_have_zero_difference():
    subj, ref, rng = _data()
    pred = ref + rng.normal(0, 6, ref.size)
    lo, hi = bootstrap_ci(subj, pred, ref, "mae", n_boot=300)
    point = np.mean(np.abs(pred - ref))
    assert lo < point < hi
    d, dlo, dhi = bootstrap_diff_ci(subj, pred, pred.copy(), ref, "mae", n_boot=200)
    assert d == dlo == dhi == 0.0


def test_bootstrap_difference_detects_a_clear_gap_and_uses_common_clips_only():
    subj, ref, rng = _data()
    good = ref + rng.normal(0, 2, ref.size)
    bad = ref + rng.normal(0, 15, ref.size)
    d, _, hi = bootstrap_diff_ci(subj, good, bad, ref, "mae", n_boot=300)
    assert d < 0 and hi < 0  # clearly better (lower MAE): CI excludes 0
    bad_missing = bad.copy()
    bad_missing[:30] = np.nan
    d2, *_ = bootstrap_diff_ci(subj, good, bad_missing, ref, "mae", n_boot=50)
    keep = np.isfinite(bad_missing)
    assert d2 == pytest.approx(np.mean(np.abs(good - ref)[keep]) - np.mean(np.abs(bad - ref)[keep]))


def _row(m, v, mae, r, dmae=(0.0, 0.0), dr=(0.0, 0.0)):
    """Comparison row with MAE / r and the CIs of their differences to the reference."""
    return {"method": m, "value": v, "scoring": "common_all", "mae": mae, "pearson_r": r,
            "diff_mae_ci_low": dmae[0], "diff_mae_ci_high": dmae[1],
            "diff_pearson_r_ci_low": dr[0], "diff_pearson_r_ci_high": dr[1]}


def test_rule_lower_mae_wins_unless_r_is_significantly_lower():
    vals = ["none", "a", "b", "c"]
    rows = [_row("pos", "none", 15, 0.20),
            _row("pos", "a", 14, 0.22, dmae=(-1.6, -0.2)),                 # better MAE, r same
            _row("pos", "b", 13, 0.10, dmae=(-3.0, -1.0), dr=(-0.2, -0.01)),  # better MAE but r worse
            _row("pos", "c", 14.5, 0.21, dmae=(-1.0, 0.1))]                # not significant
    d = decide(rows, vals, ["pos"])
    assert d["pos"]["chosen"] == "a" and d["pos"]["lower_mae"] == ["a"]
    assert d["all_methods"] == "a"  # b is significantly worse on r, so never the pipeline value


def test_rule_higher_r_then_reference():
    vals = ["ref", "x"]
    up = [_row("g", "ref", 20, 0.1), _row("g", "x", 20.3, 0.3, dmae=(-0.5, 0.9), dr=(0.05, 0.3))]
    assert decide(up, vals, ["g"])["g"]["chosen"] == "x"  # r significantly higher, MAE not worse
    flat = [_row("g", "ref", 20, 0.1), _row("g", "x", 19.8, 0.12, dmae=(-0.9, 0.4), dr=(-0.05, 0.1))]
    assert decide(flat, vals, ["g"])["g"]["chosen"] == "ref"


def test_pipeline_value_by_votes_excluding_values_worse_for_any_method():
    vals = ["ref", "x", "y"]
    rows = [_row("chrom", "ref", 13, 0.2), _row("chrom", "x", 12, 0.2, dmae=(-1, -0.1)), _row("chrom", "y", 12.5, 0.2),
            _row("pos", "ref", 15, 0.2), _row("pos", "x", 14, 0.2, dmae=(-2, -0.2)), _row("pos", "y", 15, 0.2),
            _row("green", "ref", 21, 0.0), _row("green", "x", 22, 0.0, dmae=(0.2, 1.5)),  # x worse for GREEN
            _row("green", "y", 20, 0.0, dmae=(-2, -0.1))]
    d = decide(rows, vals, ["chrom", "pos", "green"])
    assert (d["chrom"]["chosen"], d["pos"]["chosen"], d["green"]["chosen"]) == ("x", "x", "y")
    assert d["all_methods"] == "y"  # x wins two methods but is significantly worse for GREEN


def test_variant_parsing():
    assert parse_variant("sp0.3:rppg.detrend=smoothness_priors; rppg.detrend_cutoff_hz=0.3") == (
        "sp0.3", ["rppg.detrend=smoothness_priors", "rppg.detrend_cutoff_hz=0.3"])
    for bad in ["nocolon", ":a=1", "x:"]:
        with pytest.raises(ValueError):
            parse_variant(bad)


def test_status_separates_better_worse_and_inconclusive():
    vals = ["ref", "up", "down", "flat"]
    rows = [_row("g", "ref", 14, 0.4), _row("g", "up", 12, 0.4, dmae=(-3, -0.5), dr=(-0.1, 0.1)),
            _row("g", "down", 20, 0.3, dmae=(1, 9), dr=(-0.4, 0.2)), _row("g", "flat", 15, 0.35, dmae=(-1, 3), dr=(-0.5, 0.2))]
    d = decide(rows, vals, ["g"])["g"]
    assert d["status"] == {"up": "significantly better", "down": "significantly worse", "flat": "inconclusive"}
    worse_only = decide([rows[0], rows[2]], ["ref", "down"], ["g"])["g"]
    assert worse_only["chosen"] == "ref" and "significantly worse" in worse_only["why"]
    flat_only = decide([rows[0], rows[3]], ["ref", "flat"], ["g"])["g"]
    assert "inconclusive" in flat_only["why"]
