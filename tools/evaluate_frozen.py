"""Evaluate the FROZEN Round 1 pipeline (config/round1_frozen.json) on cached traces of any condition.

Test-split rows are only computed and printed with --report-test (run once, at the end).
Usage: python tools/evaluate_frozen.py --conditions base c4_640x480 c4_320x240 c1_50 c1_50_auto c5 c5_bf
Writes outputs/eval/frozen_<condition>.csv and outputs/eval/frozen_summary[_test].csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev, metrics  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["base"])
    ap.add_argument("--report-test", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="", help="suffix of the output files (e.g. for a candidate configuration given by the environment variable FACEVITALS_FROZEN)")
    a = ap.parse_args()
    tag = f"_{a.tag}" if a.tag else ""
    out = REPO / "outputs" / "eval"
    out.mkdir(parents=True, exist_ok=True)
    rows = []
    for cond in a.conditions:
        df = ev.evaluate_frozen(cond, a.report_test, a.workers)
        if df.empty:
            print(cond, "no cached traces")
            continue
        df.drop(columns=["trace"]).to_csv(out / f"frozen_{cond}{tag}{'_withtest' if a.report_test else ''}.csv", index=False)
        for split in (["train", "test"] if a.report_test else ["train"]):
            d = df[df.split == split]
            mp = d.pr_bpm.mean() if split == "train" else df[df.split == "train"].pr_bpm.mean()
            for est in ("hr_raw", "hr_final"):
                strata = [("all", d)] + [(f"device={k}", g) for k, g in d.groupby("device")] +                          [(f"group={k}", g) for k, g in d.groupby("group")]
                for dev, g in strata:
                    s = metrics.summary(g[est], g.pr_bpm)
                    rows.append(dict(condition=cond, split=split, estimator=est, device=dev,
                                     mean_pred_mae=float(np.mean(np.abs(g.pr_bpm - mp))) if len(g) else np.nan,
                                     **{k: s.get(k) for k in ("n", "mae", "rmse", "r", "bias", "loa_lo", "loa_hi", "within5", "within10")}))
        print(f"done {cond}: {len(df)} videos, errors={df['error'].notna().sum() if 'error' in df else 0}", flush=True)
    S = pd.DataFrame(rows)
    S.to_csv(out / f"frozen_summary{tag}{'_test' if a.report_test else ''}.csv", index=False)
    pd.set_option("display.width", 220)
    print(S[S.device == "all"].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
