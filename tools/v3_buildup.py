#!/usr/bin/env python3
"""V3 Phase 2: additive build-up from the minimal single-ROI POS chain (26 BPM) to the full repository pipeline (11.93 BPM).
Each row adds ONE stage using the repository's own estimator with BackEndConfig overrides (238 recordings, raw physics)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev
from facevitals import metrics
from tools.freeze_round1 import BACKEND

STEPS = [
    ("S0 minimal: POS, skin ROI, no regression, sum fusion, band 0.65-3.0, 8 s windows, mean spectrum",
     dict(win_s=8.0, methods=("pos",), method_weights=(1.0,), rois=("skin",), regress=(), fusion="sum", band_lo_hz=0.65, band_hi_hz=3.0, skin_floor=0.7, clip_estimator="posterior", gop_comb="off")),
    ("S1 + CHROM/POS blend (0.7/0.3)", dict(methods=("chrom", "pos"), method_weights=(0.7, 0.3))),
    ("S2 + artefact regression (background + motion references, ridge 0.05)", dict(regress=("bg", "motion"), regress_ridge=0.05)),
    ("S3 + five ROIs (skin + forehead + cheeks) with skin floor 0.7", dict(rois=("skin", "lfh", "ufh", "rmal", "lmal"))),
    ("S4 + geometric fusion across ROIs/methods", dict(fusion="geo")),
    ("S5 + filter edges 0.5-3.3 Hz", dict(band_lo_hz=0.5, band_hi_hz=3.3)),
    ("S6 + Viterbi track-median clip estimate (= frozen raw pipeline)", dict(clip_estimator="track_median")),
]


def main():
    m = ev.load_table("base", include_test=False)
    cum, rows = {}, []
    for name, upd in STEPS:
        cum.update(upd)
        df, _ = ev.run_all(m, dict(cum), workers=12)
        e = df.hr_raw - df.pr_bpm
        s = metrics.summary(df.hr_raw, df.pr_bpm)
        rows.append(dict(step=name, n=int(e.notna().sum()), mae=float(e.abs().mean()), rmse=s["rmse"], r=s["r"], bias=float(e.mean()), within5=s["within5"]))
        print(f"{name[:70]:70s} MAE {rows[-1]['mae']:.2f}  r {s['r']:.2f}  bias {rows[-1]['bias']:+.1f}", flush=True)
    pd.DataFrame(rows).round(3).to_csv(REPO / "results" / "SpectraPhys_V3" / "phase2_buildup.csv", index=False)


if __name__ == "__main__":
    main()
