#!/usr/bin/env python3
"""Round 1 robustness evaluation of the FINAL pipeline on degraded traces (simulated low light, VGA, QVGA, 500 kbps / 10 fps).

The deployed calibrator and prior are fitted on the BASE-condition training folds only (patient-grouped, 5 folds) and then applied
unchanged to the degraded traces of the held-out fold: the deployed system does not know which condition it is in.
The low-light condition is simulated brightness attenuation + Poisson-Gaussian noise (repository model), NOT measured lux.
Recordings whose degraded trace is unusable get the prior-only fallback (flagged, counted, never dropped)."""
from __future__ import annotations

import json
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import hr as H
from facevitals.extract import load_traces
from facevitals.pipeline import clip_shrink, load_frozen
from facevitals.quality import fit as fit_cal
from spectraphys.fastrepo import estimate_variants
from utils.metrics import age_group, hr_metrics, paired_mae_difference
from datasets.metadata import build_split_table, load_manifest

RES = REPO / "results" / "SpectraPhys_Final"
TR = REPO / "cache" / "SpectraPhys_Final" / "traces"
CALF = ("peak_mass_raw", "win_consistency", "motion_s")
CONDS = {"c1_50": ("C1", "simulated low light (<=50 lux model)"), "c4_640x480": ("C4", "VGA 640x480"), "c4_320x240": ("C4", "QVGA 320x240"),
         "c5": ("C5", "500 kbps, 10 fps stream"), "c5_ondevice": ("C5", "on-device traces, 10 Hz, 13.4 kbps payload")}


def raw_feats(tr, b):
    prep = H.prepare(tr, b)
    if prep is None:
        return None
    fs, tu, R, Mo, valid, info = prep
    o = estimate_variants(tr, b, {"base8": {}}, prep)["base8"]
    E, grid, raw = o["E"], o["grid"], o["raw"]
    mean_raw = E.mean(0)
    wpeak = grid[np.argmax(E, 1)]
    return raw, dict(peak_mass_raw=float(mean_raw[np.abs(grid - raw) <= 5].sum()), win_consistency=float(np.mean(np.abs(wpeak - raw) <= 5)),
                     motion_s=float(np.median(np.abs(np.diff(Mo[:, :2], axis=0)).sum(1)) / (np.nanmedian(Mo[:, 2]) + 1e-9) * fs))


def main(conds=None):
    RES.mkdir(parents=True, exist_ok=True)
    cfg, _, _ = load_frozen(); b = cfg.back
    t = build_split_table(load_manifest()); t = t[t.split != "test"].reset_index(drop=True)
    conds = [c for c in (conds or CONDS) if (TR / c).exists()]
    have = {c: {p.stem for p in (TR / c).glob("*.npz")} for c in conds}
    ids = [v for v in t.video_id if all(v in have[c] for c in conds)]
    t = t[t.video_id.isin(ids)].reset_index(drop=True)
    print(f"recordings available for all conditions {conds}: {len(t)} / 238")
    ref = t.pr_bpm.values; fold = t.fold.values; groups = t.split_group.values
    base_tr = {v: load_traces(str(REPO / f"cache/traces/base/{v}.npz")) for v in t.video_id}
    def extract(trs):
        raw, feats, flag = np.zeros(len(t)), [], np.zeros(len(t), bool)
        for i, v in enumerate(t.video_id):
            r = raw_feats(trs[v], b)
            if r is None:
                raw[i], flag[i] = np.nan, True; feats.append(dict(peak_mass_raw=0.0, win_consistency=0.0, motion_s=0.0))
            else:
                raw[i] = r[0]; feats.append(r[1])
        return raw, feats, flag
    raw0, f0, fl0 = extract(base_tr)
    sets = {"base": (raw0, f0, fl0)}
    for c in conds:
        sets[c] = extract({v: load_traces(str(TR / c / f"{v}.npz")) for v in t.video_id})
    rows, per = [], []
    for name, (raw, feats, flag) in sets.items():
        final, rawf = np.zeros(len(t)), raw.copy()
        for of in sorted(set(fold)):
            tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
            mu = float(ref[tr].mean())
            ok = np.isfinite(raw0[tr]) & (np.abs(raw0[tr] - ref[tr]) <= 10)
            cal = fit_cal([f0[i] for i in tr], ok, l2=1.0, tol_bpm=10.0, features=CALF)       # base-condition calibrator, training folds only
            for i in te:
                if not np.isfinite(raw[i]):
                    final[i] = mu; continue                                                    # prior-only fallback: flagged
                c = float(cal.predict([feats[i]])[0])
                final[i] = clip_shrink(raw[i], c, mu, b.shrink_k, b.shrink_keep)
        rawf[~np.isfinite(rawf)] = np.nan
        m = hr_metrics(final, ref, groups=groups, n_boot=2000)
        mr = hr_metrics(np.where(np.isfinite(raw), raw, np.nanmean(ref)), ref, groups=groups, n_boot=500)
        base_e = np.abs(sets["base"][0] - ref); 
        rows.append(dict(condition=name, constraint=CONDS.get(name, ("None", "baseline"))[0], description=CONDS.get(name, ("None", "undegraded"))[1], n=len(t), coverage=m["coverage"], prior_only_fallbacks=int(flag.sum()),
                         mae_final=m["mae"], mae_lo=m["mae_ci_lo"], mae_hi=m["mae_ci_hi"], rmse=m["rmse"], pearson=m["pearson"], bias=m["bias"], loa_lo=m["loa_lo"], loa_hi=m["loa_hi"],
                         within5=m["within5_pct"], within10=m["within10_pct"], mae_raw=mr["mae"], r_raw=mr["pearson"]))
        for i in range(len(t)):
            per.append(dict(condition=name, video_id=t.video_id[i], subject=groups[i], skin_tone=t.skin_tone[i], age=t.age[i], cohort=t.group[i], light=t.light[i], ref=ref[i], raw=raw[i], final=final[i]))
    R = pd.DataFrame(rows).round(3); R.to_csv(RES / "robustness_results.csv", index=False)
    P = pd.DataFrame(per); P.to_csv(RES / "robustness_predictions.csv", index=False)
    # paired patient-bootstrap against the undegraded baseline on identical recordings
    pb = P[P.condition == "base"].set_index("video_id")
    D = []
    fillv = float(np.nanmean(ref))
    for c in conds:
        pc = P[P.condition == c].set_index("video_id").loc[pb.index]
        row = dict(condition=c)
        for est in ("final", "raw"):
            ea = np.abs(pc[est].fillna(fillv) - pc.ref).values; eb = np.abs(pb[est].fillna(fillv) - pb.ref).values
            d = paired_mae_difference(ea, eb, pb.subject.values, n_boot=2000)          # diff = mean(err_degraded - err_baseline) = delta MAE (positive = degradation)
            row.update({f"delta_mae_{est}": d["diff"], f"delta_mae_{est}_lo": d["ci_lo"], f"delta_mae_{est}_hi": d["ci_hi"]})
        D.append(row)
    pd.DataFrame(D).round(3).to_csv(RES / "robustness_paired_vs_base.csv", index=False)
    # subgroups: skin tone (C2 reporting), age >= 60 (C6 reporting), cohort
    P["elderly"] = np.where(P.age >= 60, "60+", "<60")
    S = []
    for c in ["base"] + conds:
        for var in ("skin_tone", "elderly", "cohort"):
            for lvl, g in P[P.condition == c].groupby(var):
                S.append(dict(condition=c, variable=var, level=lvl, n=len(g), mae=float(np.abs(g.final - g.ref).mean())))
    pd.DataFrame(S).round(2).to_csv(RES / "robustness_subgroups.csv", index=False)
    pd.set_option("display.width", 220)
    print(R[["condition", "constraint", "n", "coverage", "prior_only_fallbacks", "mae_final", "mae_lo", "mae_hi", "rmse", "pearson", "bias", "loa_lo", "loa_hi", "within5", "mae_raw"]].to_string(index=False))
    print(pd.DataFrame(D).round(2).to_string(index=False))


if __name__ == "__main__":
    main(sys.argv[1:] or None)
