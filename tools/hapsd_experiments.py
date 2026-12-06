#!/usr/bin/env python3
"""HAPSD E0-E6 on cached traces (238 development recordings, patient-grouped nested CV). Parameters of every variant family are chosen on
training folds only (minimum raw MAE); each variant has its own calibrator fitted on its training folds; test folds are never used."""
from __future__ import annotations

import itertools
import json
import sys
import time
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from datasets.metadata import build_split_table, load_manifest
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from facevitals.quality import fit as fit_cal
from spectraphys import hapsd as HP
from utils.metrics import hr_metrics, paired_mae_difference

RES = REPO / "results" / "HAPSD_Final"
CALF = ("peak_mass_raw", "win_consistency", "motion_s")
BINS = [("<60", -1, 60), ("60-80", 60, 80), ("80-100", 80, 100), ("100-120", 100, 120), (">=120", 120, 999)]
E2GRID = list(itertools.product((0.0, 0.3, 0.6), (0.0, 0.3), (0.0, 0.5, 1.0)))
E3GRID = (0.03, 0.3, 3.0)
E4GRID = (0.0, 0.5, 1.0, 2.0)


def feats_of(S, E, hr):
    grid = S["grid"]; Eu = E[S["use"]]; mean = (Eu / Eu.sum(1, keepdims=True)).mean(0)
    wpk = grid[np.argmax(Eu, 1)]; Mo, fs = S["Mo"], S["fs"]
    return (float(hr), float(mean[np.abs(grid - hr) <= 5].sum()), float(np.mean(np.abs(wpk - hr) <= 5)),
            float(np.median(np.abs(np.diff(Mo[:, :2], axis=0)).sum(1)) / (np.nanmedian(Mo[:, 2]) + 1e-9) * fs))


def job(vid):
    cfg, _, _ = load_frozen()
    S = HP.stack(load_traces(str(REPO / f"cache/traces/base/{vid}.npz")), cfg.back)
    out = {}
    if S is None:
        return vid, out
    grid = S["grid"]
    sp = HP.spectra_from_windows(S, HP.regressed(S))
    E = HP.fuse_geo(S, sp)
    hr, _ = HP.clip_from_E(S, E); out["V0 baseline (geometric fusion + Viterbi median)"] = feats_of(S, E, hr)
    for how, name in (("peak_median", "E6 median of per-window peaks"), ("fb_map_median", "E6 forward-backward MAP-median"), ("fb_post_median", "E6 forward-backward posterior median")):
        h, _ = HP.clip_from_E(S, E, how); out[name] = feats_of(S, E, h)
    for p in E2GRID:
        E2 = HP.harmonic_score(E, grid, *p); h, _ = HP.clip_from_E(S, E2); out[f"E2|{p}"] = feats_of(S, E2, h)
    for lam in E3GRID:
        spc = HP.conditional_spectra(S, lam); Ec = HP.fuse_geo(S, spc); h, _ = HP.clip_from_E(S, Ec); out[f"E3|{lam}"] = feats_of(S, Ec, h)
    spc = HP.conditional_spectra(S, 0.3, use_regressed=True); Ec = HP.fuse_geo(S, spc); h, _ = HP.clip_from_E(S, Ec); out["E3h hybrid (time-domain ridge, then conditional spectrum)"] = feats_of(S, Ec, h)
    Xw = HP.regressed(S)
    Ee = HP.eigenmode_spectrum(S, Xw); h, _ = HP.clip_from_E(S, Ee); out["E5 dominant cross-spectral eigenmode"] = feats_of(S, Ee, h)
    for g in E4GRID:
        E4 = HP.coherence_fusion(S, Xw, sp, g); h, _ = HP.clip_from_E(S, E4); out[f"E4|{g}"] = feats_of(S, E4, h)
    return vid, out


def final_oof(raw, pm, wc, ms, ref, fold, mu_by_fold):
    final = np.zeros(len(ref))
    for of in sorted(set(fold)):
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]; mu = float(ref[tr].mean())
        f = lambda idx: [dict(peak_mass_raw=pm[i], win_consistency=wc[i], motion_s=ms[i]) for i in idx]
        cal = fit_cal(f(tr), np.abs(raw[tr] - ref[tr]) <= 10, l2=1.0, tol_bpm=10.0, features=CALF)
        c = np.asarray(cal.predict(f(te))).reshape(-1)
        final[te] = c * raw[te] + (1 - c) * mu
    return final


def main():
    t0 = time.time(); RES.mkdir(parents=True, exist_ok=True)
    t = build_split_table(load_manifest()); t = t[t.split != "test"].reset_index(drop=True)
    vids = t.video_id.tolist(); ref = t.pr_bpm.values.astype(float); fold = t.fold.values; groups = t.split_group.values
    with ProcessPoolExecutor(4) as ex:
        res = dict(ex.map(job, vids))
    miss = [v for v in vids if not res[v]]
    print(f"computed {len(vids) - len(miss)} / {len(vids)} recordings; failures {miss}", flush=True)
    names = list(res[vids[0]].keys())
    A = {n: np.array([res[v].get(n, (np.nan,) * 4) for v in vids]) for n in names}                       # [n,4]: raw, pm, wc, ms
    families = {"E2 harmonic-aware scoring (params from training folds)": [n for n in names if n.startswith("E2|")],
                "E3 frequency-selective conditional spectrum (lambda from training folds)": [n for n in names if n.startswith("E3|")],
                "E4 coherence-conditioned fusion (gamma from training folds; gamma=0 is arithmetic fusion)": [n for n in names if n.startswith("E4|")]}
    chosen, out = {}, {}
    base = A["V0 baseline (geometric fusion + Viterbi median)"]
    singles = [n for n in names if not n.startswith(("E2|", "E3|", "E4|"))]
    for n in singles:
        out[n] = A[n]
    for fam, members in families.items():
        sel = np.full((len(vids), 4), np.nan); ch = {}
        for of in sorted(set(fold)):
            tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
            best = min(members, key=lambda m: np.nanmean(np.abs(A[m][tr, 0] - ref[tr]) + (0 if True else 0)))
            sel[te] = A[best][te]; ch[int(of)] = best
        out[fam] = sel; chosen[fam] = ch
    rows, preds = [], []
    ref_final = None
    for name, a in out.items():
        raw = np.where(np.isfinite(a[:, 0]), a[:, 0], np.nanmean(ref)); pm, wc, ms = np.nan_to_num(a[:, 1]), np.nan_to_num(a[:, 2]), np.nan_to_num(a[:, 3])
        fin = final_oof(raw, pm, wc, ms, ref, fold, None)
        if name.startswith("V0"):
            ref_final = fin
        out[name] = (raw, fin)
    for name, (raw, fin) in out.items():
        mr, mf = hr_metrics(raw, ref, groups=groups, n_boot=1500), hr_metrics(fin, ref, groups=groups, n_boot=1500)
        d = paired_mae_difference(np.abs(ref_final - ref), np.abs(fin - ref), groups, n_boot=1500)
        dr = paired_mae_difference(np.abs(out["V0 baseline (geometric fusion + Viterbi median)"][0] - ref), np.abs(raw - ref), groups, n_boot=1500)
        r = dict(variant=name, mae_raw=mr["mae"], raw_lo=mr["mae_ci_lo"], raw_hi=mr["mae_ci_hi"], pearson_raw=mr["pearson"], mae_final=mf["mae"], final_lo=mf["mae_ci_lo"], final_hi=mf["mae_ci_hi"],
                 rmse_final=mf["rmse"], pearson_final=mf["pearson"], raw_gain_vs_V0=dr["diff"], raw_gain_lo=dr["ci_lo"], raw_gain_hi=dr["ci_hi"], final_gain_vs_V0=d["diff"], final_gain_lo=d["ci_lo"], final_gain_hi=d["ci_hi"])
        for lab, lo, hi in BINS:
            s = (ref >= lo) & (ref < hi); r[f"raw_{lab}"] = np.abs(raw - ref)[s].mean(); r[f"final_{lab}"] = np.abs(fin - ref)[s].mean()
        rows.append(r)
        preds += [dict(variant=name, video_id=vids[i], subject=groups[i], fold=int(fold[i]), ref=ref[i], raw=raw[i], final=fin[i]) for i in range(len(vids))]
    S = pd.DataFrame(rows).round(3); S.to_csv(RES / "ablation_results.csv", index=False); pd.DataFrame(preds).to_csv(RES / "predictions.csv", index=False)
    json.dump(chosen, open(RES / "fold_selected_parameters.json", "w"), indent=1)
    pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 80)
    print(S[["variant", "mae_raw", "raw_gain_vs_V0", "raw_gain_lo", "raw_gain_hi", "mae_final", "final_lo", "final_hi", "pearson_final", "final_gain_vs_V0", "final_gain_lo", "final_gain_hi"]].to_string(index=False))
    print(S[["variant"] + [f"raw_{l}" for l, _, _ in BINS] + [f"final_{l}" for l, _, _ in BINS]].to_string(index=False))
    print(json.dumps(chosen, indent=0)[:900]); print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
