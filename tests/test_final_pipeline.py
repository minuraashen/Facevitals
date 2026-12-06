import sys, glob
from pathlib import Path
import numpy as np, pytest
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from facevitals import hr as H
from facevitals.extract import load_traces
from facevitals.pipeline import finalise, load_frozen
from spectraphys.final_pipeline import FinalEstimator

@pytest.mark.parametrize("vid", ["S_N1_Resting", "S_AB60_Resting", "S_N54_Med_Task1", "S_N12_Resting"])
def test_final_equals_repository_finalise(vid):
    p = REPO / f"cache/traces/base/{vid}.npz"
    if not p.exists(): pytest.skip()
    tr = load_traces(str(p)); cfg, cal, g = load_frozen()
    ref = finalise(H.estimate(tr, cfg.back, keep_bvp=False), cfg, cal, g)
    out = FinalEstimator()(tr)
    assert abs(out["hr"] - ref.clip_hr) < 1e-6 and abs(out["hr_raw"] - ref.clip_hr_raw) < 1e-6 and abs(out["confidence"] - ref.confidence) < 1e-6
