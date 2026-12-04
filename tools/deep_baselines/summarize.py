"""Table of the zero-shot deep baselines vs ours (docs/15). Runs in the main environment (.venv).

Reads outputs/eval/deep/deep_clips.csv (tools/deep_baselines/run_pretrained.py) and, for the same recordings:
v3 final / raw (train: out-of-fold cv_round1_clips.csv; test: frozen_base_withtest.csv), textbook CHROM and the
mean predictor (benchmark_comparison[_test]_clips.csv). Per split: MAE with 95 % CI (subject-group bootstrap),
RMSE, r, within 5 / 10 bpm, and the paired MAE difference vs v3 final.
Writes outputs/eval/deep/deep_results.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "tools"))
from final_results import group_ci  # noqa: E402

EV = REPO / "outputs" / "eval"


def ours(split: str) -> pd.DataFrame:
    if split == "train":
        o = pd.read_csv(EV / "cv_round1_clips.csv")[["video_id", "hr_raw", "hr_final_oof"]]
        b = pd.read_csv(EV / "benchmark_comparison_clips.csv")
    else:
        o = pd.read_csv(EV / "frozen_base_withtest.csv")
        o = o[o.split == "test"][["video_id", "hr_raw", "hr_final"]]
        b = pd.read_csv(EV / "benchmark_comparison_test_clips.csv")
    o.columns = ["video_id", "v3_raw", "v3_final"]
    return o.merge(b[["video_id", "plain_chrom", "mean_predictor"]], on="video_id")


def main():
    d = pd.read_csv(EV / "deep" / "deep_clips.csv").drop_duplicates(["video_id", "model", "trained_on"], keep="last")
    rows = []
    for split in ("train", "test"):
        ds = d[d.split == split]
        wide = ds.pivot_table(index=["video_id", "split_group", "pr_bpm"], columns=["trained_on", "model"], values="hr")
        wide.columns = [f"{m} ({t})" for t, m in wide.columns]
        wide = wide.reset_index().merge(ours(split), on="video_id")
        ref = wide.pr_bpm.values
        cols = ["mean_predictor", "plain_chrom"] + [c for c in wide.columns if "(" in c] + ["v3_raw", "v3_final"]
        for c in cols:
            e = wide[c].values - ref
            lo, hi = group_ci(wide, np.abs(e))
            dd = np.abs(e) - np.abs(wide.v3_final.values - ref)
            dlo, dhi = group_ci(wide, dd)
            rows.append(dict(split=split, method=c, n=len(wide), mae=np.mean(np.abs(e)), mae_lo=lo, mae_hi=hi,
                             rmse=np.sqrt(np.mean(e ** 2)),
                             r=np.nan if c == "mean_predictor" else np.corrcoef(wide[c], ref)[0, 1],
                             bias=e.mean(), within5=np.mean(np.abs(e) <= 5), within10=np.mean(np.abs(e) <= 10),
                             d_vs_v3=dd.mean(), d_lo=dlo, d_hi=dhi))
    R = pd.DataFrame(rows)
    R.to_csv(EV / "deep" / "deep_results.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
