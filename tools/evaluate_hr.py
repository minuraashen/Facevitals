"""Evaluate the HR back end on cached traces, subject-independently.

The test split is NOT reported unless --report-test is given (use it once, after the configuration is frozen).
Train results are out-of-fold: the only fitted quantities (prior mean/SD) come from the other folds.

Usage (repo root, .venv):
  python tools/evaluate_hr.py --condition base --tag default
  python tools/evaluate_hr.py --condition base --tag w15 --set win_s=15 "methods=('chrom',)" "method_weights=(1.0,)"
  python tools/evaluate_hr.py --condition base --tag final --report-test
Writes outputs/eval/<condition>__<tag>.csv (per video) and prints summary tables.
"""
from __future__ import annotations

import argparse
import ast
import sys
from dataclasses import fields
from pathlib import Path

import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev, metrics  # noqa: E402
from facevitals.config import BackEndConfig       # noqa: E402


def parse_overrides(items) -> dict:
    names = {f.name for f in fields(BackEndConfig)}
    out = {}
    for it in items or []:
        k, v = it.split("=", 1)
        if k not in names:
            raise SystemExit(f"unknown BackEndConfig field {k}")
        try:
            out[k] = ast.literal_eval(v)
        except (ValueError, SyntaxError):
            out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="base")
    ap.add_argument("--tag", default="default")
    ap.add_argument("--set", nargs="*", default=[])
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--report-test", action="store_true")
    ap.add_argument("--quiet", action="store_true")
    a = ap.parse_args()
    m = ev.load_table(a.condition, include_test=a.report_test)
    df, spectra = ev.run_all(m, parse_overrides(a.set), a.workers)
    for g in (0.5, 1.0):
        df[f"hr_prior{g:g}"] = ev.prior_estimates(df, spectra, g)
    df["hr_mean_pred"] = ev.mean_predictor(df)
    df["device"] = ev.device(df)
    out = REPO / "outputs" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    df.drop(columns=["trace"]).to_csv(out / f"{a.condition}__{a.tag}.csv", index=False)

    cols = ["hr_raw", "hr_track_median", "hr_prior0.5", "hr_prior1", "hr_mean_pred"]
    pd.set_option("display.width", 220)
    for split in (["train", "test"] if a.report_test else ["train"]):
        d = df[df.split == split]
        nerr = d["error"].notna().sum() if "error" in d else 0
        print(f"\n=== {a.condition} | {a.tag} | split={split} | videos={len(d)} | errors={nerr}")
        print(ev.table(d, cols).round(3).to_string(index=False))
        ch = metrics.shuffled_chance(d.hr_raw, d.pr_bpm)
        print("shuffled-label chance (hr_raw):", {k: round(v, 3) for k, v in ch.items()})
        if not a.quiet:
            for by in ("condition", "task", "device", "group"):
                print(ev.table(d, ["hr_raw", "hr_prior0.5"], by=by).round(2).to_string(index=False))


if __name__ == "__main__":
    main()
