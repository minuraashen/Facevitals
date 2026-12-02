"""Benchmark: our pipeline vs textbook rPPG methods and trivial baselines on the SAME recordings.

Methods (all on our cached base traces, so the face/ROI front end is identical):
  plain GREEN / POS / CHROM - one projection on the face-skin mask, rule-book band 0.7-3 Hz, no artefact
                              regression, no ROI fusion, clip HR = peak of the window-averaged spectrum
                              (the classical evaluation of rPPG-Toolbox, docs/13 §6)
  ours (raw)                - frozen back end, no prior
  ours (final)              - frozen back end + confidence-gated prior (config/round1_frozen.json)
  mean predictor            - the train mean PR for every clip
Train rows: the final estimator and mean predictor are out-of-fold (tools/freeze_round1.py output).
Test rows (--report-test, run once): everything fitted on train only.
Usage: python tools/benchmark_round1.py [--report-test]
Writes outputs/eval/benchmark_comparison[_test].csv
"""
from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev, metrics  # noqa: E402

_spec = importlib.util.spec_from_file_location("sweep", REPO / "tools" / "sweep_backend.py")
_sweep = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(_sweep)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--report-test", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    split = "test" if a.report_test else "train"
    m = ev.load_table("base", include_test=a.report_test)
    m = m[m.split == split].reset_index(drop=True)
    est = pd.DataFrame({"video_id": m.video_id, "pr_bpm": m.pr_bpm, "group": m.group, "device": ev.device(m)})
    for name in ("plain_green", "plain_pos", "plain_chrom"):
        df, _ = ev.run_all(m, _sweep.VARIANTS[name], a.workers)
        est[name] = df.hr_raw.values
    fz = pd.read_csv(REPO / "outputs" / "eval" / f"frozen_base{'_withtest' if a.report_test else ''}.csv")
    fz = fz[fz.split == split].set_index("video_id")
    est["ours_raw"] = fz.loc[est.video_id, "hr_raw"].values
    if a.report_test:
        est["ours_final"] = fz.loc[est.video_id, "hr_final"].values
        train = pd.read_csv(REPO / "outputs" / "eval" / "frozen_base_withtest.csv")
        est["mean_predictor"] = train[train.split == "train"].pr_bpm.mean()
    else:                                                    # out-of-fold values from the freeze step
        cv = pd.read_csv(REPO / "outputs" / "eval" / "cv_round1_clips.csv").set_index("video_id")
        est["ours_final"] = cv.loc[est.video_id, "hr_final_oof"].values
        est["mean_predictor"] = cv.loc[est.video_id, "mean_pred_oof"].values
    rows = []
    labels = {"mean_predictor": "Mean predictor (train mean)", "plain_green": "GREEN (textbook)",
              "plain_pos": "POS (textbook)", "plain_chrom": "CHROM (textbook)",
              "ours_raw": "Ours, raw physics", "ours_final": "Ours, final (gated)"}
    strata = [("all", est)] + [(f"group={k}", g) for k, g in est.groupby("group")] + \
             [(f"device={k}", g) for k, g in est.groupby("device")]
    for stratum, g in strata:
        for col, lab in labels.items():
            s = metrics.summary(g[col], g.pr_bpm)
            rows.append(dict(split=split, stratum=stratum, method=lab, **{k: s.get(k) for k in
                             ("n", "mae", "rmse", "r", "bias", "within5", "within10")}))
    R = pd.DataFrame(rows)
    out = REPO / "outputs" / "eval" / f"benchmark_comparison{'_test' if a.report_test else ''}.csv"
    R.to_csv(out, index=False)
    est.to_csv(out.with_name(out.stem + "_clips.csv"), index=False)
    pd.set_option("display.width", 200)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
