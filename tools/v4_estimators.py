#!/usr/bin/env python3
"""V4: run several variants of the repository's (unmodified) classical estimator on every cached recording and cache
per-window spectra, clip spectra, motion spectra and motion-signal coherence. Label-free."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import coherence, welch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev
from facevitals import hr as H
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen

OUT = REPO / "cache" / "RepPhys_V4" / "estimators"
ESTIMATORS = {
    "base8": {}, "w10": dict(win_s=10.0), "w15": dict(win_s=15.0), "w20": dict(win_s=20.0), "w30": dict(win_s=30.0),
    "chrom": dict(methods=("chrom",), method_weights=(1.0,)), "pos": dict(methods=("pos",), method_weights=(1.0,)),
    "forehead": dict(rois=("lfh", "ufh")), "cheeks": dict(rois=("rmal", "lmal")), "skin": dict(rois=("skin",)),
}


def _job(args):
    vid, path = args
    out = OUT / f"{vid}.npz"
    if out.exists():
        return vid, "cached"
    cfg0, _, _ = load_frozen()
    tr = load_traces(path)
    res = {}
    grid = None
    for name, ov in ESTIMATORS.items():
        try:
            r = H.estimate(tr, replace(cfg0.back, **ov), keep_bvp=False)
        except Exception:
            r = None
        if r is None:
            continue
        P = r.window_spectra.astype(np.float32)
        if P.shape[1] != len(r.grid):
            P = P.T
        grid = r.grid
        res[f"{name}__spec"] = P
        res[f"{name}__raw"] = np.float32(r.clip_hr_raw)
        res[f"{name}__track"] = r.hr.astype(np.float32)
    if grid is None:
        return vid, "no signal"
    # motion spectra and skin-G / motion coherence on the grid (frequency in Hz = grid/60)
    prep = H.prepare(tr, cfg0.back)
    if prep is not None:
        fs, tu, R, Mo, valid, info = prep
        g = R[:, H.IDX["skin"], 1]
        g = (g - np.convolve(g, np.ones(int(2 * fs)) / int(2 * fs), "same"))
        sc = np.maximum(Mo[:, 2], 1.0)
        mv = np.stack([np.gradient(Mo[:, 0]) * fs / sc, np.gradient(Mo[:, 1]) * fs / sc, np.gradient(Mo[:, 3]) * fs, np.gradient(Mo[:, 2]) * fs / sc], 1)
        nper = int(min(len(g), 8 * fs))
        coh = np.zeros((4, len(grid)))
        mps = np.zeros((4, len(grid)))
        for j in range(4):
            f, c = coherence(g, mv[:, j], fs=fs, nperseg=nper)
            coh[j] = np.interp(grid / 60.0, f, c)
            f, p = welch(mv[:, j], fs=fs, nperseg=nper)
            p = np.interp(grid / 60.0, f, p)
            mps[j] = p / (p.sum() + 1e-12)
        res["coherence"] = coh.astype(np.float32)
        res["motion_spec"] = mps.astype(np.float32)
        res["motion_speed"] = np.float32(np.nanmean(np.hypot(mv[:, 0], mv[:, 1])))
        res["valid_frac"] = np.float32(valid.mean())
    np.savez_compressed(out.with_suffix(".tmp.npz"), grid=grid, **res)
    out.with_suffix(".tmp.npz").rename(out)
    return vid, "ok"


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    m = ev.load_table("base", include_test=True)
    jobs = [(r.video_id, str(Path(r.trace).resolve())) for r in m.itertuples()]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(_job, jobs))
    print(pd.Series([s for _, s in res]).value_counts().to_dict())


if __name__ == "__main__":
    main()
