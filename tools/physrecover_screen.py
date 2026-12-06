#!/usr/bin/env python3
"""PhysRecover screening on cached traces, 238 development recordings, patient-grouped nested CV (parameters from training folds only).
A temporal aggregation | D pulse-preserving regression | E adaptive CHROM/POS | F adaptive window duration | G power-mean fusion.
Raw physiological MAE is the primary screen; the calibrated final estimate (fold-fitted calibrator + prior) is reported second."""
from __future__ import annotations

import json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from datasets.metadata import build_split_table, load_manifest
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from spectraphys import hapsd as HP, physrecover as PR
from tools.hapsd_experiments import BINS, feats_of, final_oof
from utils.metrics import hr_metrics, paired_mae_difference
RES = REPO / "results" / "PhysRecover"
PGRID, BGRID, KGRID, WGRID = (0.0, 0.25, 0.5, 1.0), (0.0, 0.1, 0.2, 0.4), (2.0, 5.0), (6.0, 8.0, 10.0, 12.0, 16.0)


def job(vid):
    cfg, _, _ = load_frozen(); tr = load_traces(str(REPO / f"cache/traces/base/{vid}.npz")); b = cfg.back
    S = HP.stack(tr, b); out = {}; diag = {}
    if S is None:
        return vid, out, diag
    sp = HP.spectra_from_windows(S, HP.regressed(S)); E0 = HP.fuse_geo(S, sp); h0, _ = HP.clip_from_E(S, E0); out["V0 baseline"] = feats_of(S, E0, h0)
    # A: aggregation of the baseline track
    aggs, diag = PR.aggregations(S, E0)
    for k, h in aggs.items():
        out[f"A|{k}"] = feats_of(S, E0, h)
    # G: power-mean fusion, E: adaptive chrominance weights
    for p in PGRID:
        E = PR.fuse_power(S, sp, p, 0.0); h, _ = HP.clip_from_E(S, E); out[f"G|{p}"] = feats_of(S, E, h)
    for be in BGRID[1:]:
        E = PR.fuse_power(S, sp, 0.0, be); h, _ = HP.clip_from_E(S, E); out[f"E|{be}"] = feats_of(S, E, h)
    # D: regression variants
    for mode, ks in (("protected", (0,)), ("huber", (0,)), ("qridge", KGRID)):
        for kap in ks:
            Xw = PR.regress_variant(S, mode, kappa=kap); E = HP.fuse_geo(S, HP.spectra_from_windows(S, Xw)); h, _ = HP.clip_from_E(S, E); out[f"D|{mode}|{kap}"] = feats_of(S, E, h)
    # F: window duration; adaptive = highest peak mass among durations (inference-time evidence) or mean spectrum over durations
    pmv, hv, Es = {}, {}, {}
    for d in WGRID:
        Sd = S if d == 8.0 else HP.stack(tr, replace(b, win_s=d))
        if Sd is None: continue
        sd_ = HP.spectra_from_windows(Sd, HP.regressed(Sd)); Ed = HP.fuse_geo(Sd, sd_) if d != 8.0 else E0
        h, Eu = HP.clip_from_E(Sd, Ed); out[f"F|{d}"] = feats_of(Sd, Ed, h); hv[d] = h
        ms = (Eu / Eu.sum(1, keepdims=True)).mean(0); Es[d] = ms; pmv[d] = float(ms[np.abs(Sd["grid"] - h) <= 5].sum())
    if pmv:
        bd = max(pmv, key=pmv.get); out["F|adaptive: max peak mass over durations"] = out[f"F|{bd}"]
        m = np.mean([Es[d] for d in Es], 0); h = float(S["grid"][np.argmax(m)])
        out["F|mean spectrum over durations"] = (h, float(m[np.abs(S["grid"] - h) <= 5].sum()), out["V0 baseline"][2], out["V0 baseline"][3])
    return vid, out, diag


def main():
    t0 = time.time(); RES.mkdir(parents=True, exist_ok=True)
    t = build_split_table(load_manifest()); t = t[t.split != "test"].reset_index(drop=True)
    vids = t.video_id.tolist(); ref = t.pr_bpm.values.astype(float); fold = t.fold.values; groups = t.split_group.values
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(job, vids))
    A = {}
    for v, o, d in res:
        for k, a in o.items(): A.setdefault(k, {})[v] = a
    arr = {k: np.array([A[k].get(v, (np.nan,) * 4) for v in vids]) for k in A}
    dg = pd.DataFrame([dict(video_id=v, **d) for v, o, d in res if d]); dg = dg.set_index("video_id").loc[vids]
    print(f"computed {sum(1 for v,o,d in res if o)}/{len(vids)} recordings in {time.time() - t0:.0f}s", flush=True)
    fam = {"A temporal aggregation (strategy from training folds)": [k for k in arr if k.startswith("A|")],
           "G generalised power-mean fusion (p from training folds)": [k for k in arr if k.startswith("G|")],
           "E evidence-adaptive CHROM/POS weights (beta from training folds; beta=0 = baseline)": ["G|0.0"] + [k for k in arr if k.startswith("E|")],
           "D regression variants (variant from training folds, incl. baseline ridge)": ["V0 baseline"] + [k for k in arr if k.startswith("D|")],
           "F window duration (choice from training folds)": [k for k in arr if k.startswith("F|") and "adaptive" not in k and "mean spectrum" not in k]}
    out, chosen = {"V0 baseline": arr["V0 baseline"]}, {}
    for k in ("F|adaptive: max peak mass over durations", "F|mean spectrum over durations"):
        out[k] = arr[k]
    for k in [k for k in arr if k.startswith("D|")] + [k for k in arr if k.startswith("A|") and "baseline" not in k] + [k for k in arr if k.startswith("G|") or k.startswith("E|")] + [k for k in arr if k.startswith("F|") and "adaptive" not in k and "mean spectrum" not in k]:
        out[f"[single] {k}"] = arr[k]
    for name, mem in fam.items():
        sel = np.full((len(vids), 4), np.nan); ch = {}
        for of in sorted(set(fold)):
            tr_, te_ = np.where(fold != of)[0], np.where(fold == of)[0]
            best = min(mem, key=lambda m: np.nanmean(np.abs(arr[m][tr_, 0] - ref[tr_]))); sel[te_] = arr[best][te_]; ch[int(of)] = best
        out[name] = sel; chosen[name] = ch
    base_final = None; rows, fins = [], {}
    for name, a in out.items():
        raw = np.where(np.isfinite(a[:, 0]), a[:, 0], np.nanmean(ref)); fin = final_oof(raw, np.nan_to_num(a[:, 1]), np.nan_to_num(a[:, 2]), np.nan_to_num(a[:, 3]), ref, fold, None)
        fins[name] = (raw, fin)
    base_raw, base_fin = fins["V0 baseline"]
    for name, (raw, fin) in fins.items():
        mr, mf = hr_metrics(raw, ref, groups=groups, n_boot=1000), hr_metrics(fin, ref, groups=groups, n_boot=1000)
        dr = paired_mae_difference(np.abs(base_raw - ref), np.abs(raw - ref), groups, n_boot=1000); df = paired_mae_difference(np.abs(base_fin - ref), np.abs(fin - ref), groups, n_boot=1000)
        r = dict(variant=name, mae_raw=mr["mae"], pearson_raw=mr["pearson"], mae_final=mf["mae"], pearson_final=mf["pearson"], raw_gain=dr["diff"], raw_gain_lo=dr["ci_lo"], raw_gain_hi=dr["ci_hi"], final_gain=df["diff"], final_gain_lo=df["ci_lo"], final_gain_hi=df["ci_hi"])
        for lab, lo, hi in BINS:
            s = (ref >= lo) & (ref < hi); r[f"raw_{lab}"] = np.abs(raw - ref)[s].mean(); r[f"final_{lab}"] = np.abs(fin - ref)[s].mean()
        rows.append(r)
    S = pd.DataFrame(rows).round(3); S.to_csv(RES / "screen_results.csv", index=False); json.dump(chosen, open(RES / "screen_fold_choices.json", "w"), indent=1)
    # A diagnostics (labels for DIAGNOSIS only): which part of the clip is the reference closest to?
    meta = pd.read_csv(REPO / "outputs/eval/cv_round1_clips.csv").set_index("video_id").loc[vids]
    D = dg.copy(); D["ref"] = ref; D["task"] = meta.task.values; D["group"] = t.group.values
    D["err_first"], D["err_last"], D["err_mid"] = D["first"] - D.ref, D["last"] - D.ref, D["mid"] - D.ref
    D["exercise"] = np.where(D.task == "Resting", "Resting", "Exercise"); D.to_csv(RES / "timing_diagnostic.csv")
    TD = D.groupby("exercise").agg(n=("ref", "size"), mae_first=("err_first", lambda x: x.abs().mean()), mae_mid=("err_mid", lambda x: x.abs().mean()), mae_last=("err_last", lambda x: x.abs().mean()),
                                   bias_first=("err_first", "mean"), bias_mid=("err_mid", "mean"), bias_last=("err_last", "mean"), median_slope_bpm_per_s=("slope", "median"), median_abs_slope=("slope", lambda x: x.abs().median())).round(2)
    TD.to_csv(RES / "timing_diagnostic_summary.csv"); pd.set_option("display.width", 260); pd.set_option("display.max_colwidth", 80)
    print(S[["variant", "mae_raw", "raw_gain", "raw_gain_lo", "raw_gain_hi", "mae_final", "final_gain", "final_gain_lo", "final_gain_hi"]].round(2).to_string(index=False))
    print(S[S.variant.str.contains(r"^[ADEFG] ")][["variant"] + [f"raw_{l}" for l, _, _ in BINS]].round(1).to_string(index=False))
    print(TD.to_string()); print(json.dumps(chosen)[:700]); print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
