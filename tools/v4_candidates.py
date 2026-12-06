#!/usr/bin/env python3
"""V4 step: cache per-window spectra of the existing (frozen) classical pipeline and compute the candidate-oracle bound.

The oracle picks, per recording, the candidate frequency closest to the reference HR. It is a DIAGNOSTIC upper
bound for a candidate-ranking estimator and is not deployable. Uses train + validation recordings only (the test
split is never touched here)."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev
from facevitals.extract import load_traces
from facevitals.hr import estimate
from facevitals.pipeline import load_frozen

OUT = REPO / "cache" / "RepPhys_V4"
RES = REPO / "results" / "RepPhys_V4"


def _job(path):
    cfg, _, _ = load_frozen()
    r = estimate(load_traces(path), cfg.back, keep_bvp=False)
    if r is None:
        return None
    return dict(spec=r.window_spectra.astype(np.float32), grid=r.grid, raw=r.clip_hr_raw, track=r.hr)


def top_peaks(p: np.ndarray, grid: np.ndarray, k: int, min_sep_bpm: float = 6.0) -> np.ndarray:
    step = grid[1] - grid[0]
    idx, _ = find_peaks(p, distance=max(int(min_sep_bpm / step), 1))
    if len(idx) == 0:
        idx = np.array([int(np.argmax(p))])
    idx = idx[np.argsort(-p[idx])][:k]
    return grid[idx]


def main():
    OUT.mkdir(parents=True, exist_ok=True); RES.mkdir(parents=True, exist_ok=True)
    m = ev.load_table("base", include_test=False)          # train split only (238 recordings, folds 0-4)
    with ProcessPoolExecutor(12) as ex:
        outs = list(ex.map(_job, m.trace))
    spec, rows = {}, []
    for r, o in zip(m.itertuples(), outs):
        if o is None:
            continue
        spec[r.video_id] = o["spec"]
        grid = o["grid"]
        P = o["spec"]
        if P.shape[1] != len(grid):
            P = P.T
        clip = (P / P.sum(1, keepdims=True)).mean(0)
        row = dict(video_id=r.video_id, ref=r.pr_bpm, fold=r.fold, group=r.group, raw=o["raw"])
        for k in (1, 2, 3, 5, 8):
            c = top_peaks(clip, grid, k)
            row[f"oracle_k{k}"] = float(np.abs(c - r.pr_bpm).min())
        c3 = top_peaks(clip, grid, 3)
        row["cand"] = ";".join(f"{x:.1f}" for x in c3)
        row["half_err"] = bool(abs(o["raw"] * 2 - r.pr_bpm) < 6 and abs(o["raw"] - r.pr_bpm) > 8)      # estimate ~ half of ref
        row["double_err"] = bool(abs(o["raw"] / 2 - r.pr_bpm) < 6 and abs(o["raw"] - r.pr_bpm) > 8)     # estimate ~ twice ref
        row["abs_err_raw"] = abs(o["raw"] - r.pr_bpm)
        rows.append(row)
    np.savez_compressed(OUT / "frozen_window_spectra.npz", **{k: v for k, v in spec.items()}, grid=grid)
    d = pd.DataFrame(rows)
    d.to_csv(RES / "candidate_oracle_frozen.csv", index=False)
    print(f"n={len(d)}  raw MAE {d.abs_err_raw.mean():.2f}")
    for k in (1, 2, 3, 5, 8):
        print(f"oracle top-{k} MAE {d[f'oracle_k{k}'].mean():.2f}   within5 {100*(d[f'oracle_k{k}']<=5).mean():.0f}%")
    print(f"half-frequency errors {100*d.half_err.mean():.1f}%  double-frequency errors {100*d.double_err.mean():.1f}%")
    hi = d[d.ref >= 100]
    print(f"refs >=100 bpm: n={len(hi)}  raw MAE {hi.abs_err_raw.mean():.1f}  oracle-top5 MAE {hi.oracle_k5.mean():.1f}  half-errors {100*hi.half_err.mean():.0f}%")


if __name__ == "__main__":
    main()
