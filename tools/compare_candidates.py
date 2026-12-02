"""Compare configuration candidates validated by tools/freeze_round1.py --cv-only --tag <tag> (train split, OOF).

For each tag: final MAE / r / within 5 / within 10, the change in MAE vs the reference tag with a 95 % bootstrap CI
that resamples subject groups, MAE by reference-HR band, and the N <-> AB transfer check (if run with --cross-group).
Usage: python tools/compare_candidates.py --ref v3c_v2_f1 --tags v3c_v2_f3 v3c_clip_f1_k1.0_keep1.01 ...
       (glob patterns allowed, e.g. --tags "v3c_*")
"""
from __future__ import annotations

import argparse
import fnmatch
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO / "tools"))
from ablation_round1 import group_boot  # noqa: E402

EV = REPO / "outputs" / "eval"


def load(tag: str) -> pd.DataFrame:
    d = pd.read_csv(EV / f"cv_round1_{tag}_clips.csv")
    assert (d.split == "train").all(), "validation files must hold train recordings only"
    return d[["video_id", "split_group", "pr_bpm", "hr_raw", "hr_final_oof", "conf_oof"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", required=True)
    ap.add_argument("--tags", nargs="+", required=True)
    ap.add_argument("--out", default="compare_candidates.csv")
    a = ap.parse_args()
    avail = sorted(p.name[len("cv_round1_"):-len("_clips.csv")] for p in EV.glob("cv_round1_*_clips.csv"))
    tags = [t for pat in a.tags for t in avail if fnmatch.fnmatch(t, pat)]
    ref = load(a.ref)
    rows = []
    for t in [a.ref] + [t for t in dict.fromkeys(tags) if t != a.ref]:
        d = load(t).merge(ref[["video_id", "hr_final_oof"]], on="video_id", suffixes=("", "_ref"))
        e = d.hr_final_oof - d.pr_bpm
        d["dd"] = e.abs() - (d.hr_final_oof_ref - d.pr_bpm).abs()
        m, lo, hi = group_boot(d, "dd")
        row = dict(tag=t, n=len(d), mae=e.abs().mean(), r=np.corrcoef(d.hr_final_oof, d.pr_bpm)[0, 1],
                   within5=(e.abs() <= 5).mean(), within10=(e.abs() <= 10).mean(), bias=e.mean(),
                   d_mae=m, d_lo=lo, d_hi=hi)
        for name, s in (("lt70", d.pr_bpm < 70), ("70_100", d.pr_bpm.between(70, 100)), ("gt100", d.pr_bpm > 100)):
            row[f"mae_{name}"] = e[s].abs().mean()
        x = EV / f"cv_round1_{t}_crossgroup.csv"
        if x.exists():
            X = pd.read_csv(x).set_index("fit_on")
            row.update(xg_N_to_AB=X.loc["N", "mae"], xg_AB_to_N=X.loc["AB", "mae"])
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(EV / a.out, index=False)
    pd.set_option("display.width", 300)
    print(R.round(3).to_string(index=False))


if __name__ == "__main__":
    main()
