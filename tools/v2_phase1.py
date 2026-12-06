#!/usr/bin/env python3
"""SpectraPhys V2 Phase 1: controlled 2x2 (ROI x DSP) on the 238 train+validation recordings, plus a stage-wise
morph of the SpectraPhys DSP towards the repository DSP to find the cause of the ~30 BPM single-estimator error."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev
from facevitals import hr as H
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from spectraphys.pipeline import SPConfig, bandpass_batch, detrend, projections, resample_box

FS = 20.0
RES = REPO / "results" / "SpectraPhys_V2"


def spec_clip(sig, fs, win_s, hop_s, nfft=2048, lo=42, hi=180):
    """Mean of per-window normalised Hann periodograms (repo-style when win_s=8,hop_s=1)."""
    n = min(int(win_s * fs), len(sig)); st = np.arange(0, len(sig) - n + 1, max(int(hop_s * fs), 1))
    S = np.stack([sig[s:s + n] for s in st]); S = (S - S.mean(1, keepdims=True)) * np.hanning(n)
    P = np.abs(np.fft.rfft(S, nfft, axis=1)) ** 2; f = np.fft.rfftfreq(nfft, 1 / fs) * 60; b = (f >= lo) & (f <= hi)
    P = P[:, b]; P /= P.sum(1, keepdims=True)
    return f[b], P.mean(0)


def job(args):
    vid, path = args
    z = np.load(path); tr = load_traces(path)
    t = z["t"]; cfg, _, _ = load_frozen()
    out = {"video_id": vid}
    # ---------- A: repo ROI + repo DSP (raw physics estimate)
    # (taken from the frozen reproduction file, filled in main)
    # ---------- C: my ROI + repo DSP : replace the five ROI columns by aggregates of my 8 subregions
    r = np.load(REPO / "cache" / "SpectraPhys_Lite" / "regions" / f"{vid}.npz")
    m, c = r["reg_mean"].astype(float), r["reg_cnt"].astype(float)
    def agg(idx):
        w = c[:, idx] * np.isfinite(m[:, idx, 0]); num = (np.nan_to_num(m[:, idx]) * w[..., None]).sum(1)
        return num / np.maximum(w.sum(1, keepdims=True), 1e-9), w.sum(1)
    tr2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tr.items()}
    for col, idx in ((0, list(range(8))), (1, [2, 3]), (2, [0, 1]), (3, [4, 5]), (4, [6, 7])):
        mm, cc = agg(idx); bad = cc < 6
        mm[bad] = np.nan; tr2["rgb"][:, col] = mm; tr2["cnt"][:, col] = cc
    try:
        res = H.estimate(tr2, cfg.back, keep_bvp=False); out["C_myROI_repoDSP"] = res.clip_hr_raw if res else np.nan
    except Exception:
        out["C_myROI_repoDSP"] = np.nan
    # ---------- B / stage-wise: repo ROI (cache rgb) through the SpectraPhys DSP and its morphs
    rgb = z["rgb"][:, :5].astype(float)                                   # skin, lfh, ufh, rmal, lmal
    ok = np.isfinite(rgb[..., 0]) & (z["cnt"][:, :5] > 0)
    Ys = []
    for k in range(5):
        y, _ = resample_box(t, rgb[:, k], ok[:, k].astype(np.float32), FS); Ys.append(y)
    C = np.stack(Ys)                                                       # [5,N,3]
    L = int(1.6 * FS)
    for meth in ("pos", "chrom"):
        sig = projections(C, L, (meth,))[meth]                              # [5,N]
        sig = bandpass_batch(detrend(sig, 32), FS, 0.65, 3.0, 4)
        for tag, (w, h) in {"welch10_5": (10, 5), "win8_1": (8, 1)}.items():
            for roi, rk in (("skin", [0]), ("fivefold", [0, 1, 2, 3, 4])):
                P = np.mean([spec_clip(sig[k], FS, w, h)[1] for k in rk], 0); f = spec_clip(sig[0], FS, w, h)[0]
                out[f"B_repoROI_{meth}_{tag}_{roi}"] = f[P.argmax()]
    return out


def main():
    RES.mkdir(parents=True, exist_ok=True)
    m = ev.load_table("base", include_test=False)
    froz = pd.read_csv(REPO / "outputs" / "eval" / "frozen_base.csv").set_index("video_id")
    with ProcessPoolExecutor(12) as ex:
        rows = list(ex.map(job, [(r.video_id, str(Path(r.trace).resolve())) for r in m.itertuples()]))
    d = pd.DataFrame(rows).merge(m[["video_id", "pr_bpm", "fold", "split_group", "group"]], on="video_id")
    d["A_repoROI_repoDSP"] = froz.loc[d.video_id, "hr_raw"].values
    feat = pd.read_pickle if False else None
    import pickle
    sp = pickle.load(open(REPO / "cache" / "SpectraPhys_Lite" / "features.pkl", "rb"))["rec"]
    d["D_myROI_myDSP_multi"] = [sp[v]["hr_est"]["multi"] if v in sp else np.nan for v in d.video_id]
    d.to_csv(RES / "phase1_2x2_per_recording.csv", index=False)
    rows = []
    for c in [c for c in d.columns if c[:2] in ("A_", "B_", "C_", "D_")]:
        e = (d[c] - d.pr_bpm)
        rows.append(dict(config=c, n=int(e.notna().sum()), mae=e.abs().mean(), bias=e.mean(), est_median=d[c].median(), within5=(e.abs() <= 5).mean() * 100,
                         pearson=np.corrcoef(d[c].fillna(d[c].median()), d.pr_bpm)[0, 1]))
    S = pd.DataFrame(rows).round(2).sort_values("mae"); S.to_csv(RES / "phase1_2x2_summary.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 100)
    print(S.to_string(index=False)); print("reference median", d.pr_bpm.median())


if __name__ == "__main__":
    main()
