#!/usr/bin/env python3
"""HAPSD second batch (cached traces, 238 development recordings, nested patient-grouped CV):
E7 regularised GEVD subspace, E8 phase-consistent coherent integration, and diagnostics at the REFERENCE frequency
(is the cardiac frequency present-but-weak or absent?). Labels are used only to fit on training folds / for diagnosis."""
from __future__ import annotations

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
from spectraphys import hapsd as HP
from tools.hapsd_experiments import BINS, feats_of, final_oof
from utils.metrics import hr_metrics, paired_mae_difference

RES = REPO / "results" / "HAPSD_Final"
GEVD_LAM = (0.05, 0.3, 1.0)


def job(vid):
    cfg, _, _ = load_frozen()
    S = HP.stack(load_traces(str(REPO / f"cache/traces/base/{vid}.npz")), cfg.back)
    out, diag = {}, None
    if S is None:
        return vid, out, diag
    sp = HP.spectra_from_windows(S, HP.regressed(S)); E0 = HP.fuse_geo(S, sp); h, _ = HP.clip_from_E(S, E0); out["V0"] = feats_of(S, E0, h)
    for lam in GEVD_LAM:
        E = HP.gevd_spectrum(S, lam); h, _ = HP.clip_from_E(S, E); out[f"E7|{lam}"] = feats_of(S, E, h)
    E = HP.coherent_spectrum(S); h, _ = HP.clip_from_E(S, E); out["E8 phase-consistent coherent integration"] = feats_of(S, E, h)
    grid, E_mean, roi_mean, coh_roi, coh_mot = HP.diag_recording(S)
    diag = dict(grid=grid, E_mean=E_mean, roi_mean=roi_mean, coh_roi=coh_roi, coh_mot=coh_mot)
    return vid, out, diag


def main():
    t0 = time.time(); RES.mkdir(parents=True, exist_ok=True)
    t = build_split_table(load_manifest()); t = t[t.split != "test"].reset_index(drop=True)
    vids = t.video_id.tolist(); ref = t.pr_bpm.values.astype(float); fold = t.fold.values; groups = t.split_group.values
    with ProcessPoolExecutor(3) as ex:
        res = list(ex.map(job, vids))
    A = {}
    for v, o, d in res:
        for k, a in o.items():
            A.setdefault(k, {})[v] = a
    arr = {k: np.array([A[k].get(v, (np.nan,) * 4) for v in vids]) for k in A}
    # nested selection of the GEVD regularisation on training folds
    sel = np.full((len(vids), 4), np.nan); ch = {}
    mem = [k for k in arr if k.startswith("E7|")]
    for of in sorted(set(fold)):
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
        best = min(mem, key=lambda m: np.nanmean(np.abs(arr[m][tr, 0] - ref[tr]))); sel[te] = arr[best][te]; ch[int(of)] = best
    cand = {"V0 baseline": arr["V0"], "E7 regularised GEVD subspace (lambda from training folds)": sel, "E8 phase-consistent coherent integration": arr["E8 phase-consistent coherent integration"]}
    rows, outs = [], {}
    for name, a in cand.items():
        raw = np.where(np.isfinite(a[:, 0]), a[:, 0], np.nanmean(ref)); fin = final_oof(raw, np.nan_to_num(a[:, 1]), np.nan_to_num(a[:, 2]), np.nan_to_num(a[:, 3]), ref, fold, None)
        outs[name] = (raw, fin)
    for name, (raw, fin) in outs.items():
        mr, mf = hr_metrics(raw, ref, groups=groups, n_boot=1500), hr_metrics(fin, ref, groups=groups, n_boot=1500)
        d = paired_mae_difference(np.abs(outs["V0 baseline"][1] - ref), np.abs(fin - ref), groups, n_boot=1500)
        r = dict(variant=name, mae_raw=mr["mae"], pearson_raw=mr["pearson"], mae_final=mf["mae"], final_lo=mf["mae_ci_lo"], final_hi=mf["mae_ci_hi"], pearson_final=mf["pearson"], final_gain_vs_V0=d["diff"], gain_lo=d["ci_lo"], gain_hi=d["ci_hi"])
        for lab, lo, hi in BINS:
            s = (ref >= lo) & (ref < hi); r[f"raw_{lab}"] = np.abs(raw - ref)[s].mean()
        rows.append(r)
    S = pd.DataFrame(rows).round(3); S.to_csv(RES / "ablation_results_batch2.csv", index=False)
    json.dump(ch, open(RES / "fold_selected_parameters_batch2.json", "w"))
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(S.round(2).to_string(index=False))
    # ------------------------------------------------ diagnostics at the reference frequency vs a permutation null
    dg = {v: d for v, o, d in res if d is not None}
    rows = []; rng = np.random.default_rng(0)
    stats = {v: HP.stats_at(ref[i], dg[v]["grid"], dg[v]["E_mean"], dg[v]["roi_mean"], dg[v]["coh_roi"], dg[v]["coh_mot"]) for i, v in enumerate(vids) if v in dg}
    null = {k: [] for k in ("conc5", "enrich", "peakiness", "coh_roi", "coh_motion")}
    for i, v in enumerate(vids):
        if v not in dg: continue
        for fk in rng.choice(ref, 40, replace=False):                                 # references of OTHER recordings as null frequencies
            s = HP.stats_at(fk, dg[v]["grid"], dg[v]["E_mean"], dg[v]["roi_mean"], dg[v]["coh_roi"], dg[v]["coh_mot"])
            for k in null: null[k].append(s[k])
    thr = {k: float(np.percentile(null[k], 95)) for k in ("enrich", "peakiness", "coh_roi")}
    D = pd.DataFrame([dict(video_id=v, ref=ref[i], **stats[v]) for i, v in enumerate(vids) if v in stats])
    meta = pd.read_csv(REPO / "outputs" / "eval" / "cv_round1_clips.csv").set_index("video_id")
    D["device"] = meta.loc[D.video_id, "device"].values; D["task"] = meta.loc[D.video_id, "task"].values; D["hr_bin"] = pd.cut(D.ref, [0, 60, 80, 100, 120, 999], labels=[b[0] for b in BINS], right=False)
    D["detect_enrich"] = D.enrich > thr["enrich"]; D["detect_peak"] = D.peakiness > thr["peakiness"]; D["coh_above"] = D.coh_roi > thr["coh_roi"]
    D.to_csv(RES / "reference_frequency_diagnostics.csv", index=False)
    nul = {k: float(np.median(null[k])) for k in ("enrich", "peakiness", "coh_roi", "coh_motion")}
    print("\nnull (references of other recordings) medians:", {k: round(v, 3) for k, v in nul.items()}, "| 95th percentile thresholds:", {k: round(v, 3) for k, v in thr.items()})
    def summ(g):
        return pd.Series(dict(n=len(g), enrichment_median=g.enrich.median(), peakiness_median=g.peakiness.median(), detect_enrich_pct=100 * g.detect_enrich.mean(), detect_peakiness_pct=100 * g.detect_peak.mean(),
                              coh_roi_median=g.coh_roi.median(), coh_roi_above_null_pct=100 * g.coh_above.mean(), coh_motion_median=g.coh_motion.median()))
    out = pd.concat([summ(D).to_frame("ALL").T, D.groupby("device").apply(summ), D.groupby("hr_bin").apply(summ), D.groupby(D.task.map(lambda x: "Resting" if x == "Resting" else "Exercise")).apply(summ)]).round(2)
    out.to_csv(RES / "reference_frequency_diagnostics_summary.csv")
    print(out.to_string())
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
