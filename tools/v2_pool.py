#!/usr/bin/env python3
"""SpectraPhys V2 candidate pool: SpectraPhys candidates + repository-estimator candidates (HR_base always included),
with SpectraPhys features, repository-spectrum features and baseline-relative features computed at every candidate.
Label-free. Output: cache/SpectraPhys_V2/pool.pkl"""
from __future__ import annotations

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from spectraphys.analysis import FEAT_NAMES, analyze
from spectraphys.pipeline import SPConfig
from tools.v4_features import NAMES as EN, clip_spec, local_max, peaks

EST = REPO / "cache" / "RepPhys_V4" / "estimators"
REG = REPO / "cache" / "SpectraPhys_Lite" / "regions"
REPO_FEATS = [f"rel_{n}" for n in EN] + [f"frac_{n}" for n in EN] + ["n_agree_repo", "persist", "win_power", "stability", "harm2_repo", "sub_half_repo",
                                                                  "coh_repo", "motion_pow", "sharp", "valid_frac", "log_motion"]
BASE_FEATS = ["dist_base", "is_base", "base_peak_mass", "base_rank_frac"]
ALL_FEATS = FEAT_NAMES + REPO_FEATS + BASE_FEATS


def repo_feats(vid: str, cf: np.ndarray, base_hr: float):
    z = np.load(EST / f"{vid}.npz")
    grid = z["grid"]
    S, W, top3 = {}, {}, {}
    for n in EN:
        if f"{n}__spec" in z.files:
            P = z[f"{n}__spec"]; S[n] = clip_spec(P); W[n] = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
            top3[n] = peaks(S[n], grid, 3)[0]
    base = S["base8"]; Wb = W["base8"]
    top_w = grid[np.argmax(Wb, 1)]
    coh = z["coherence"].max(0) if "coherence" in z.files else np.zeros(len(grid))
    mp = z["motion_spec"].mean(0) * len(grid) if "motion_spec" in z.files else np.ones(len(grid))
    vf = float(z["valid_frac"]) if "valid_frac" in z.files else 1.0
    lm = float(np.log1p(z["motion_speed"])) if "motion_speed" in z.files else 0.0
    base_idx = int(base.argmax())
    rows = []
    for f in cf:
        r = []
        for n in EN:
            r.append(local_max(S[n], grid, f, 3) / S[n].max() if n in S else 0.0)
        for n in EN:
            r.append(float(S[n][(grid >= f - 5) & (grid <= f + 5)].sum()) if n in S else 0.0)
        r.append(float(sum(np.any(np.abs(t - f) <= 4) for t in top3.values())) / max(len(top3), 1))
        r.append(float((np.abs(top_w - f) <= 4).mean()))
        r.append(float(np.mean([Wb[i][(grid >= f - 3) & (grid <= f + 3)].max() for i in range(len(Wb))]) * len(grid) ** 0.5))
        sel = np.abs(top_w - f) <= 8
        r.append(float(1 - min(np.std(top_w[sel]) / 8, 1)) if sel.sum() >= 2 else 0.0)
        r.append(local_max(base, grid, 2 * f, 4) / base.max() if 2 * f <= grid[-1] else 0.0)
        r.append(local_max(base, grid, f / 2, 3) / base.max() if f / 2 >= grid[0] else 0.0)
        r.append(float(coh[(grid >= f - 3) & (grid <= f + 3)].mean()))
        r.append(float(np.log1p(mp[(grid >= f - 3) & (grid <= f + 3)].mean())))
        r.append(float(base[np.abs(grid - f) <= 2].mean() / (base[np.abs(grid - f) <= 15].mean() + 1e-12)))
        r += [vf, lm]
        rows.append(r)
    pk_mass = float(base[np.abs(grid - base_hr) <= 5].sum())
    base_rank = (np.argsort(-base).tolist().index(int(np.argmin(np.abs(grid - base_hr)))) / len(grid))
    return np.array(rows, np.float32), pk_mass, base_rank, {n: S[n] for n in S}, grid


def job(args):
    vid, meta, v4 = args
    d = np.load(REG / f"{vid}.npz"); rec = {k: d[k] for k in d.files}
    base_hr = v4["base_raw"]
    extra = np.concatenate([v4["freqs"], [base_hr]])
    o = analyze(rec, SPConfig(), extra_freqs=extra)
    if o is None:
        # explicit fallback keeps 100 % coverage: the repository estimate is the only candidate
        o = dict(freqs=np.array([base_hr]), X=np.zeros((1, len(FEAT_NAMES)), np.float32), src=np.ones(1, np.int8), hr_est={})
    cf = o["freqs"]
    Xr, pk_mass, base_rank, _, _ = repo_feats(vid, cf, base_hr)
    nb = int(np.argmin(np.abs(cf - base_hr)))
    base_f = np.zeros((len(cf), 4), np.float32)
    base_f[:, 0] = np.abs(cf - base_hr) / 10.0
    base_f[nb, 1] = 1.0
    base_f[:, 2], base_f[:, 3] = pk_mass, base_rank
    # the base candidate is pinned to the repository estimate itself
    cf = cf.copy(); cf[nb] = base_hr
    X = np.concatenate([o["X"], Xr, base_f], 1)
    return vid, dict(freqs=cf, X=X, base_idx=nb, base_hr=float(base_hr), n_sp=int((o["src"] == 0).sum()), hr_est=o.get("hr_est", {}))


def main():
    from datasets.metadata import build_split_table, load_manifest
    meta = build_split_table(load_manifest())
    v4 = pickle.load(open(REPO / "cache" / "RepPhys_V4" / "candidates.pkl", "rb"))["rec"]
    meta = meta[meta.video_id.isin(v4.keys())]
    with ProcessPoolExecutor(12) as ex:
        res = dict(ex.map(job, [(r.video_id, None, v4[r.video_id]) for r in meta.itertuples()]))
    rec = {}
    for r in meta.itertuples():
        o = res[r.video_id]
        o.update(ref=float(r.pr_bpm), split=r.split, fold=int(r.fold) if r.split != "test" else -1, group_id=r.split_group, cohort=r.group, video_id=r.video_id,
                 skin_tone=r.skin_tone, age=r.age, sex=r.sex, light=r.light, condition=r.condition, task=r.task)
        rec[r.video_id] = o
    out = REPO / "cache" / "SpectraPhys_V2"; out.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(feats=ALL_FEATS, rec=rec), open(out / "pool.pkl", "wb"))
    tr = [v for v in rec.values() if v["split"] != "test"]
    orc = np.array([np.abs(v["freqs"] - v["ref"]).min() for v in tr]); base = np.array([abs(v["base_hr"] - v["ref"]) for v in tr])
    print(f"pool: {len(rec)} recordings ({len(tr)} train-split), features {len(ALL_FEATS)}, mean candidates {np.mean([len(v['freqs']) for v in tr]):.1f}")
    print(f"baseline (repo raw) MAE {base.mean():.2f} | pool oracle MAE {orc.mean():.2f}  recall3 {100*(orc<=3).mean():.0f}% recall5 {100*(orc<=5).mean():.0f}% recall10 {100*(orc<=10).mean():.0f}%")
    import pandas as pd
    ref = np.array([v["ref"] for v in tr])
    rows = []
    for lo, hi in ((0, 70), (70, 85), (85, 100), (100, 120), (120, 200)):
        s = (ref >= lo) & (ref < hi); rows.append(dict(group=f"ref {lo}-{hi}", n=int(s.sum()), oracle=orc[s].mean(), base_mae=base[s].mean()))
    pd.DataFrame(rows).round(2).to_csv(REPO / "results" / "SpectraPhys_V2" / "pool_oracle_by_hr.csv", index=False)
    print(pd.DataFrame(rows).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
