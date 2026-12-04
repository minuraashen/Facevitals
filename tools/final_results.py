"""Main results table of the frozen Round 1 pipeline vs the baselines (docs/15).

Per split (train = out-of-fold validation, 238 recordings; test = held-out, 55 recordings), one row per method:
mean predictor, textbook GREEN / POS / CHROM (tools/benchmark_round1.py), ours v1, v2 and v3 (raw and final).
v2 and v3 share the raw physics estimate; they differ only in how the population prior is applied.
Columns: MAE with 95 % CI, RMSE, r, bias, within 5 / 10 bpm, shuffled-label chance; then paired MAE differences.
CIs resample subject groups (split_group), so repeated recordings of one person stay together.

Inputs: outputs/eval/benchmark_comparison[_test]_clips.csv (baselines; v1 on test), cv_round1_abl_v1_clips.csv (v1 train),
cv_round1_v2_clips.csv (v2 train OOF), v2_test/frozen_base_withtest.csv (v2 test), cv_round1_clips.csv (v3 train OOF),
frozen_base_withtest.csv (v3 test, from tools/evaluate_frozen.py --report-test).
Usage: python tools/final_results.py      Writes outputs/eval/final_results.csv, final_results_paired.csv
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import metrics  # noqa: E402

EV = REPO / "outputs" / "eval"
METHODS = [("mean_predictor", "Mean predictor (train mean)"), ("plain_green", "Textbook GREEN"),
           ("plain_pos", "Textbook POS"), ("plain_chrom", "Textbook CHROM"),
           ("v1_raw", "Ours v1, raw"), ("v1_final", "Ours v1, final"),
           ("v2_raw", "Ours v2 / v3, raw"), ("v2_final", "Ours v2, final"),
           ("v3_final", "Ours v3, final (submitted)")]
PAIRS = [("v3_final", "mean_predictor"), ("v2_raw", "plain_chrom"), ("v3_final", "plain_chrom"),
         ("v2_raw", "v1_raw"), ("v2_final", "v1_final"), ("v3_final", "v2_final"), ("v3_final", "v2_raw")]


def load(split: str) -> pd.DataFrame:
    groups = pd.read_csv(EV / "frozen_base_withtest.csv")[["video_id", "split_group"]]
    if split == "train":
        b = pd.read_csv(EV / "benchmark_comparison_clips.csv")
        v2 = pd.read_csv(EV / "cv_round1_v2_clips.csv")[["video_id", "hr_raw", "hr_final_oof"]]
        v3 = pd.read_csv(EV / "cv_round1_clips.csv")[["video_id", "hr_final_oof"]]
    else:
        b = pd.read_csv(EV / "benchmark_comparison_test_clips.csv")
        v2 = pd.read_csv(EV / "v2_test" / "frozen_base_withtest.csv")
        v2 = v2[v2.split == "test"][["video_id", "hr_raw", "hr_final"]]
        v3 = pd.read_csv(EV / "frozen_base_withtest.csv")
        v3 = v3[v3.split == "test"][["video_id", "hr_final"]]
    v2.columns = ["video_id", "v2_raw", "v2_final"]
    v3.columns = ["video_id", "v3_final"]
    if split == "train":       # the train benchmark file was refreshed with v2; v1 comes from tools/ablation_round1.py
        v1 = pd.read_csv(EV / "cv_round1_abl_v1_clips.csv")[["video_id", "hr_raw", "hr_final_oof"]]
        v1.columns = ["video_id", "v1_raw", "v1_final"]
        b = b.drop(columns=["ours_raw", "ours_final"]).merge(v1, on="video_id")
    else:                      # the test benchmark file holds the v1 run of 2 Dec 2026
        b = b.rename(columns={"ours_raw": "v1_raw", "ours_final": "v1_final"})
    return b.merge(v2, on="video_id").merge(v3, on="video_id").merge(groups, on="video_id")


def group_ci(d: pd.DataFrame, x: np.ndarray, n_boot: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    g = pd.DataFrame({"g": d.split_group.values, "x": x}).groupby("g").x.agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    rows, prow = [], []
    for split in ("train", "test"):
        d = load(split)
        ref = d.pr_bpm.values
        for col, name in METHODS:
            e = d[col].values - ref
            s = metrics.summary(d[col], d.pr_bpm)
            lo, hi = group_ci(d, np.abs(e))
            ch = metrics.shuffled_chance(d[col], d.pr_bpm) if col != "mean_predictor" else {}
            rows.append(dict(split=split, method=name, n=len(d), mae=np.mean(np.abs(e)), mae_lo=lo, mae_hi=hi,
                             rmse=np.sqrt(np.mean(e ** 2)),
                             r=np.nan if col == "mean_predictor" else np.corrcoef(d[col], ref)[0, 1],
                             bias=e.mean(), within5=np.mean(np.abs(e) <= 5), within10=np.mean(np.abs(e) <= 10),
                             chance_within5_p975=ch.get("chance_within5_p975", np.nan), loa_lo=s.get("loa_lo"),
                             loa_hi=s.get("loa_hi")))
        for a, b in PAIRS:
            dd = np.abs(d[a].values - ref) - np.abs(d[b].values - ref)
            lo, hi = group_ci(d, dd)
            prow.append(dict(split=split, comparison=f"{a} - {b}", delta_mae=dd.mean(), lo=lo, hi=hi))
    R, P = pd.DataFrame(rows), pd.DataFrame(prow)
    R.to_csv(EV / "final_results.csv", index=False)
    P.to_csv(EV / "final_results_paired.csv", index=False)
    pd.set_option("display.width", 250)
    print(R.round(2).to_string(index=False))
    print(P.round(2).to_string(index=False))


if __name__ == "__main__":
    main()
