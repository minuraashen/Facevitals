#!/usr/bin/env python3
"""ONE-SHOT historical evaluation of the frozen final estimator on the 55 held-out recordings (already inspected in earlier development;
not an independent benchmark). No parameter is changed after this run."""
import sys, json, warnings
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from datasets.metadata import build_split_table, load_manifest
from facevitals.extract import load_traces
from spectraphys.final_pipeline import FinalEstimator
from utils.metrics import hr_metrics, subgroup_metrics, age_group
t = build_split_table(load_manifest()); dev = t[t.split != "test"]; te = t[t.split == "test"].reset_index(drop=True)
fe = FinalEstimator(); mu = float(dev.pr_bpm.mean())
rows = []
for r in te.itertuples():
    o = fe(load_traces(str(REPO / f"cache/traces/base/{r.video_id}.npz")))
    rows.append(dict(video_id=r.video_id, subject=r.split_group, ref=r.pr_bpm, raw=o["hr_raw"], final=o["hr"], confidence=o["confidence"], cohort=r.group, skin_tone=r.skin_tone, age=r.age, condition=r.condition, task=r.task, flags="|".join(o["flags"])))
D = pd.DataFrame(rows); D["mean_pred"] = mu
out = REPO / "results" / "SpectraPhys_Final"; D.to_csv(out / "historical_test_55_predictions.csv", index=False)
res = []
for name in ("final", "raw", "mean_pred"):
    est = D[name].fillna(mu).values; m = hr_metrics(est, D.ref.values, groups=D.subject.values, n_boot=2000)
    r = dict(estimator=name, n=len(D), coverage=m["coverage"], mae=m["mae"], lo=m["mae_ci_lo"], hi=m["mae_ci_hi"], rmse=m["rmse"], pearson=m["pearson"], spearman=m["spearman"], mape=m["mape_pct"], bias=m["bias"], sd=m["error_sd"], loa_lo=m["loa_lo"], loa_hi=m["loa_hi"], w3=m["within3_pct"], w5=m["within5_pct"], w10=m["within10_pct"])
    e = np.abs(est - D.ref.values)
    for lab, lo, hi in (("<60", -1, 60), ("60-80", 60, 80), ("80-100", 80, 100), ("100-120", 100, 120), (">=120", 120, 999)):
        s = (D.ref >= lo) & (D.ref < hi); r[f"mae_{lab}"] = e[s].mean() if s.any() else np.nan; r[f"n_{lab}"] = int(s.sum())
    res.append(r)
R = pd.DataFrame(res).round(2); R.to_csv(out / "historical_test_55_metrics.csv", index=False)
pd.set_option("display.width", 220); print(R.T.to_string())
print("fallbacks (prior-only):", int((D.flags.str.contains("NO_SIGNAL")).sum()), "| low-confidence flags:", int(D.flags.str.contains("LOW_CONF").sum()))
D["abs"] = (D.final - D.ref).abs()
for v in ("cohort", "skin_tone"): print(D.groupby(v)["abs"].agg(["count", "mean"]).round(2).T.to_string())
