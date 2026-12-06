"""Numerical equivalence of the shared-graph estimator with the repository estimator (all ten variants)."""
import glob
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import hr as H
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from spectraphys.fastrepo import estimate_variants
from tools.v4_estimators import ESTIMATORS


@pytest.mark.parametrize("vid", ["S_N1_Resting", "S_N12_Resting", "S_AB60_Resting", "S_N54_Med_Task1"])
def test_equivalent_to_repository_estimator(vid):
    p = REPO / f"cache/traces/base/{vid}.npz"
    if not p.exists():
        pytest.skip("cache missing")
    tr = load_traces(str(p)); cfg, _, _ = load_frozen()
    fast = estimate_variants(tr, cfg.back, ESTIMATORS)
    for name, ov in ESTIMATORS.items():
        r = H.estimate(tr, replace(cfg.back, **ov), keep_bvp=False)
        f = fast[name]
        assert f["E"].shape == r.window_spectra.shape, (name, f["E"].shape, r.window_spectra.shape)
        assert np.abs(f["E"] - r.window_spectra).max() < 1e-7, (name, np.abs(f["E"] - r.window_spectra).max())
        assert abs(f["raw"] - r.clip_hr_raw) < 1e-6, (name, f["raw"], r.clip_hr_raw)
