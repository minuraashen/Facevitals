"""Paired constraint table: each condition vs the baseline on the SAME recordings (docs/14 §6.4).

Reads outputs/eval/frozen_<condition>[_withtest].csv written by tools/evaluate_frozen.py.
Usage: python tools/constraint_table.py [--split train|test] [--conditions ...]
Writes outputs/eval/constraints_table_<split>.csv
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import metrics  # noqa: E402

DEFAULT = ["c4_640x480", "c4_320x240", "c1_50", "c1_50_auto", "c1_333", "c1_333_auto", "c1_167", "c1_67", "c1_33",
           "c5", "c5_drop", "c5_bf", "c5_250k", "c5_150k", "c5_ondevice"]


def boot_ci(d: np.ndarray, n_boot: int = 4000, seed: int = 0):
    rng = np.random.default_rng(seed)
    bs = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n_boot)]
    return float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train", choices=["train", "test"])
    ap.add_argument("--conditions", nargs="+", default=DEFAULT)
    ap.add_argument("--tag", default="", help="read frozen_<condition>_<tag>.csv (candidate configuration)")
    a = ap.parse_args()
    suf = (f"_{a.tag}" if a.tag else "") + ("_withtest" if a.split == "test" else "")
    ev = REPO / "outputs" / "eval"
    base = pd.read_csv(ev / f"frozen_base{suf}.csv")
    base = base[(base.split == a.split) & base.pr_bpm.notna()]
    rows = []
    for c in a.conditions:
        f = ev / f"frozen_{c}{suf}.csv"
        if not f.exists():
            print("missing", f.name)
            continue
        d = pd.read_csv(f)
        d = d[(d.split == a.split) & d.pr_bpm.notna()]
        x = d.merge(base[["video_id", "hr_raw", "hr_final"]], on="video_id", suffixes=("", "_base"))
        for stratum, g in [("all", x)] + [(f"group={k}", gg) for k, gg in x.groupby("group")]:
            if len(g) < 3:
                continue
            row = dict(condition=c, stratum=stratum, n=len(g))
            for est in ("hr_raw", "hr_final"):
                s, sb = metrics.summary(g[est], g.pr_bpm), metrics.summary(g[est + "_base"], g.pr_bpm)
                dd = (np.abs(g[est] - g.pr_bpm) - np.abs(g[est + "_base"] - g.pr_bpm)).values
                lo, hi = boot_ci(dd)
                k = "raw" if est == "hr_raw" else "final"
                row.update({f"{k}_mae_base": sb["mae"], f"{k}_mae": s["mae"], f"{k}_r": s["r"],
                            f"{k}_within5": s["within5"], f"{k}_within10": s["within10"],
                            f"{k}_delta": dd.mean(), f"{k}_delta_lo": lo, f"{k}_delta_hi": hi,
                            f"{k}_agree5_with_base": float(np.mean(np.abs(g[est] - g[est + '_base']) <= 5))})
            rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(ev / f"constraints_table{'_' + a.tag if a.tag else ''}_{a.split}.csv", index=False)
    pd.set_option("display.width", 250)
    cols = ["condition", "stratum", "n", "raw_mae_base", "raw_mae", "raw_r", "raw_within5", "raw_delta",
            "raw_delta_lo", "raw_delta_hi", "final_mae", "final_r", "final_within10"]
    print(R[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
