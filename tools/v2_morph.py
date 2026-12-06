#!/usr/bin/env python3
"""Swap ONE stage at a time between the repository DSP and SpectraPhys on the repo full-skin trace (238 recordings)."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import dsp as D
from facevitals import evaluation as ev
from facevitals import hr as H
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from spectraphys.pipeline import bandpass_batch, detrend, projections, resample_box

GRID = D.bpm_grid(42, 180, 0.5)


def hr_from(sig, fs, win=8.0, hop=1.0):
    n = min(int(win * fs), len(sig))
    sp = np.mean([D.window_spectrum(sig[s:s + n], fs, GRID) for s in range(0, max(len(sig) - n, 0) + 1, int(hop * fs))], 0)
    return GRID[sp.argmax()]


def job(args):
    vid, path = args
    tr = load_traces(path); cfg, _, _ = load_frozen()
    out = {"video_id": vid}
    fs, tu, R, Mo, valid, info = H.prepare(tr, cfg.back)
    X = R[:, H.IDX["skin"]]                                                # repo-conditioned skin RGB, uniform fs
    t, rgb = tr["t"].astype(float), tr["rgb"][:, 0].astype(float)
    ok = np.isfinite(rgb[:, 0])
    Y, _ = resample_box(t, rgb, ok.astype(np.float32), fs)                 # my resampling, same fs
    lo, hi = cfg.back.band_lo_hz, cfg.back.band_hi_hz
    rb = lambda x: D.bandpass(x, fs, lo, hi)
    mb = lambda x: bandpass_batch(detrend(x[None], int(1.6 * fs)), fs, lo, hi, 4)[0]
    mpos = lambda x: projections(x[None], int(np.ceil(1.6 * fs)), ("pos",))["pos"][0]
    out["M0_all_repo (prepare, dsp.pos, dsp.bandpass)"] = hr_from(rb(D.pos(X, fs, 1.6)), fs)
    out["M1_my_resample (resample_box -> repo pos, bandpass)"] = hr_from(rb(D.pos(Y, fs, 1.6)), fs)
    out["M2_my_projection (repo prep -> my POS -> repo bandpass)"] = hr_from(rb(mpos(X)), fs)
    out["M3_my_bandpass (repo prep, repo POS -> my detrend+bandpass)"] = hr_from(mb(D.pos(X, fs, 1.6)), fs)
    out["M4_my_resample+projection (-> repo bandpass)"] = hr_from(rb(mpos(Y)), fs)
    out["M5_all_mine (resample, POS, bandpass)"] = hr_from(mb(mpos(Y)), fs)
    out["M6_repo POS + NO bandpass (detrend only)"] = hr_from(D.pos(X, fs, 1.6) - np.convolve(D.pos(X, fs, 1.6), np.ones(int(1.6 * fs)) / int(1.6 * fs), "same"), fs)
    return out


def main():
    m = ev.load_table("base", include_test=False)
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(job, [(r.video_id, str(Path(r.trace).resolve())) for r in m.itertuples()]))
    d = pd.DataFrame(rows).merge(m[["video_id", "pr_bpm"]], on="video_id")
    S = pd.DataFrame([dict(stage=c, mae=(d[c] - d.pr_bpm).abs().mean(), bias=(d[c] - d.pr_bpm).mean(), est_median=d[c].median())
                      for c in d.columns if c[0] == "M" and c[1].isdigit()]).round(2)
    S.to_csv(REPO / "results" / "SpectraPhys_V2" / "phase1_stage_swap.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_colwidth", 80)
    print(S.to_string(index=False))


if __name__ == "__main__":
    main()
