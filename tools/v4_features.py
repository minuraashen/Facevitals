#!/usr/bin/env python3
"""V4: candidate generation (union of top peaks of all estimators) + physics-guided candidate features.

Features use only spectra, motion, tracking coverage and temporal stability (no demographics, no reference HR)."""
from __future__ import annotations

import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev

EST = REPO / "cache" / "RepPhys_V4" / "estimators"
RES = REPO / "results" / "RepPhys_V4"
NAMES = ["base8", "w10", "w15", "w20", "w30", "chrom", "pos", "forehead", "cheeks", "skin"]
FEATS = [f"rel_{n}" for n in NAMES] + [f"frac_{n}" for n in NAMES] + [
    "n_agree", "persist", "win_power", "stability", "harm2", "sub_half", "coh_max", "motion_pow", "sharp", "rank", "valid_frac", "log_motion"]


def clip_spec(P: np.ndarray) -> np.ndarray:
    P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
    s = P.mean(0)
    return s / max(s.sum(), 1e-12)


def peaks(s: np.ndarray, grid: np.ndarray, k: int, sep: float = 6.0):
    idx, _ = find_peaks(s, distance=max(int(sep / (grid[1] - grid[0])), 1))
    if len(idx) == 0:
        idx = np.array([int(np.argmax(s))])
    idx = idx[np.argsort(-s[idx])][:k]
    return grid[idx], s[idx]


def local_max(s, grid, f, w):
    m = (grid >= f - w) & (grid <= f + w)
    return float(s[m].max()) if m.any() else 0.0


def build_one(vid: str, k_each: int = 3, max_cand: int = 14):
    z = np.load(EST / f"{vid}.npz")
    grid = z["grid"]
    S, W, top3 = {}, {}, {}
    for n in NAMES:
        if f"{n}__spec" in z.files:
            P = z[f"{n}__spec"]
            S[n] = clip_spec(P); W[n] = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
            top3[n] = peaks(S[n], grid, 3)[0]
    if not S:
        return None
    # ---- candidate union (merge within 4 bpm, score = sum of relative heights over estimators)
    cand = []
    for n, s in S.items():
        f, v = peaks(s, grid, k_each)
        for fi, vi in zip(f, v):
            cand.append((fi, vi / s.max()))
    cand.sort(key=lambda x: -x[1])
    merged = []
    for f, v in cand:
        for m in merged:
            if abs(m[0] - f) <= 4:
                m[1] += v; m[2] = (m[2] * m[3] + f) / (m[3] + 1); m[3] += 1
                break
        else:
            merged.append([f, v, f, 1])
    merged.sort(key=lambda m: -m[1])
    merged = merged[:max_cand]
    freqs = np.array([m[2] for m in merged])
    base = S.get("base8", next(iter(S.values())))
    Wb = W.get("base8", next(iter(W.values())))
    top_w = grid[np.argmax(Wb, 1)]
    coh = z["coherence"].max(0) if "coherence" in z.files else np.zeros(len(grid))
    mp = z["motion_spec"].mean(0) * len(grid) if "motion_spec" in z.files else np.ones(len(grid))
    vf = float(z["valid_frac"]) if "valid_frac" in z.files else 1.0
    lm = float(np.log1p(z["motion_speed"])) if "motion_speed" in z.files else 0.0
    rows = []
    for rank, f in enumerate(freqs):
        r = {}
        for n in NAMES:
            if n in S:
                r[f"rel_{n}"] = local_max(S[n], grid, f, 3) / S[n].max()
                r[f"frac_{n}"] = float(S[n][(grid >= f - 5) & (grid <= f + 5)].sum())
            else:
                r[f"rel_{n}"] = r[f"frac_{n}"] = 0.0
        r["n_agree"] = float(sum(np.any(np.abs(t - f) <= 4) for t in top3.values())) / max(len(top3), 1)
        near = np.abs(top_w - f) <= 4
        r["persist"] = float(near.mean())
        r["win_power"] = float(np.mean([Wb[i][(grid >= f - 3) & (grid <= f + 3)].max() for i in range(len(Wb))]) * len(grid) ** 0.5)
        sel = np.abs(top_w - f) <= 8
        r["stability"] = float(1 - min(np.std(top_w[sel]) / 8, 1)) if sel.sum() >= 2 else 0.0
        r["harm2"] = local_max(base, grid, 2 * f, 4) / base.max() if 2 * f <= grid[-1] else 0.0
        r["sub_half"] = local_max(base, grid, f / 2, 3) / base.max() if f / 2 >= grid[0] else 0.0
        r["coh_max"] = float(coh[(grid >= f - 3) & (grid <= f + 3)].mean())
        r["motion_pow"] = float(np.log1p(mp[(grid >= f - 3) & (grid <= f + 3)].mean()))
        r["sharp"] = float(base[np.abs(grid - f) <= 2].mean() / (base[np.abs(grid - f) <= 15].mean() + 1e-12))
        r["rank"] = rank / max(max_cand - 1, 1)
        r["valid_frac"], r["log_motion"] = vf, lm
        rows.append([r[k] for k in FEATS])
    return dict(freqs=freqs, X=np.array(rows, np.float32), base_raw=float(z["base8__raw"]) if "base8__raw" in z.files else np.nan)


def main():
    m = ev.load_table("base", include_test=True)
    rec = {}
    for r in m.itertuples():
        o = build_one(r.video_id)
        if o is None:
            continue
        o.update(ref=float(r.pr_bpm), split=r.split, fold=r.fold, group_id=r.split_group, cohort=r.group, video_id=r.video_id,
                 duration=float(r.duration_s))
        rec[r.video_id] = o
    pickle.dump(dict(feats=FEATS, rec=rec), open(REPO / "cache" / "RepPhys_V4" / "candidates.pkl", "wb"))
    tr = [v for v in rec.values() if v["split"] == "train"]       # train split = train + validation folds (test untouched)
    print(f"recordings with candidates: {len(rec)} (train-split {len(tr)}); mean candidates {np.mean([len(v['freqs']) for v in tr]):.1f}")
    ref = np.array([v["ref"] for v in tr])
    orc = np.array([np.abs(v["freqs"] - v["ref"]).min() for v in tr])
    print(f"UNION candidate oracle MAE {orc.mean():.2f}  within5 {100*(orc<=5).mean():.0f}%  within10 {100*(orc<=10).mean():.0f}%")
    for lo, hi in ((0, 70), (70, 85), (85, 100), (100, 120), (120, 200)):
        s = (ref >= lo) & (ref < hi)
        print(f"  ref {lo}-{hi}: n={s.sum()} oracle {orc[s].mean():.2f}")
    k5 = np.array([np.abs(v["freqs"][:5] - v["ref"]).min() for v in tr]); print(f"  top-5 of union (by score) oracle {k5.mean():.2f}")
    fr = np.array([abs(v["freqs"][0] - v["ref"]) for v in tr]); print(f"  top-1 of union (score) MAE {fr.mean():.2f}")
    pd.DataFrame(dict(video_id=[v["video_id"] for v in tr], ref=ref, oracle=orc)).to_csv(RES / "candidate_oracle_union.csv", index=False)


if __name__ == "__main__":
    main()
