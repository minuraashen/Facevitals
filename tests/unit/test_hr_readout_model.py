"""Experiment 4 helpers (synthetic data only; not evidence about real HR)."""

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1 import hr_readout_model as H


def test_clip_features_thirds_spread_and_valid_fraction():
    rows = []
    for t in range(30):  # 30 updates over 0..30 s; values 100 early, 90 middle, 80 late
        v = 100.0 if t < 10 else 90.0 if t < 20 else 80.0
        rows.append({"t_mid": t + 0.5, "method": "chrom", "value": v, "conc": 0.5, "ready": True})
        rows.append({"t_mid": t + 0.5, "method": "pos", "value": v + 4 if t % 2 else None, "conc": 0.4,
                     "ready": True})
    f = H.clip_features(rows, 0.0, 30.0, "R0")
    assert (f["R0_chrom_early"], f["R0_chrom_middle"], f["R0_chrom_late"]) == (100.0, 90.0, 80.0)
    assert f["R0_chrom_valid"] == 1.0 and f["R0_pos_valid"] == 0.5
    assert f["R0_disagree"] == 4.0 and f["R0_chrom_iqr"] == 20.0
    assert set(f) == set(H.feature_names("R0"))


def test_concentration_is_high_for_a_pure_tone():
    fs = 30.0
    t = np.arange(300) / fs
    x = np.sin(2 * np.pi * 1.2 * t)
    rng = np.random.default_rng(0)
    assert H.concentration(x, fs, (0.7, 3.0), 1.2) > 0.6
    assert H.concentration(rng.normal(size=300), fs, (0.7, 3.0), 1.2) < 0.3


def test_cross_validation_is_grouped_and_learns_an_informative_feature(monkeypatch):
    monkeypatch.setattr(H, "N_REPEATS", 2)
    rng = np.random.default_rng(1)
    n = 60
    y = rng.uniform(60, 110, n)
    feat = pd.DataFrame({"clip_id": [f"c{i}" for i in range(n)], "subject_id": [f"s{i // 2}" for i in range(n)],
                         "group_id": [f"g{i // 2}" for i in range(n)], "ref": y})
    for rep in ("R0", "V4"):
        for c in H.feature_names(rep):
            feat[c] = rng.normal(size=n)
    feat["V4_chrom_median"] = y + rng.normal(0, 2, n)  # informative only in V4
    oof, alphas, _ = H.cross_validate(feat, 2027)
    mae = {k: np.mean(np.abs(oof[k] - y)) for k in ("constant", "ridge_R0", "ridge_V4")}
    assert mae["ridge_V4"] < 4 < mae["constant"] and mae["ridge_R0"] > mae["ridge_V4"]
    assert len(alphas) == 2 * H.N_FOLDS * 3
