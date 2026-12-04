"""Subject-independent splits for Round 1 (docs/13 §14; docs/14 §4).

Unit = split_group from Dataset/subjects_manifest.csv (subjects that look like the same person share one).
- test : ~20 % of groups, frozen; touched once, at the end (judging criterion 3).
- train: the rest, with 5 cross-validation folds (out-of-fold results = "validation", criterion 2).
Stratified by group (N/AB), majority condition and majority skin tone. Groups already present in
config/splits_round1.csv keep their assignment, so adding SRMC_AB later never moves an N subject.

Usage: python tools/make_splits.py            (writes config/splits_round1.csv)
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
OUT = REPO / "config" / "splits_round1.csv"
SEED = 2027
K = 5


def main():
    m = pd.read_csv(REPO / "Dataset" / "subjects_manifest.csv")
    m = m[(m.has_gt == 1)]
    g = (m.groupby("split_group")
          .agg(group=("group", "first"),
               condition=("condition", lambda s: s.mode().iloc[0]),
               skin=("skin_tone_subject", lambda s: s.mode().iloc[0]),
               n_rows=("video_id", "size"))
          .reset_index())
    old = pd.read_csv(OUT) if OUT.exists() else pd.DataFrame(columns=["split_group", "split", "fold"])
    new = g[~g.split_group.isin(old.split_group)].copy()
    if new.empty:
        print("no new groups; splits unchanged", OUT)
        return
    rng = np.random.default_rng(SEED + len(old))
    new["stratum"] = new.group + "|" + new.condition + "|" + new.skin
    new = new.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).sort_values("stratum", kind="stable")
    # deal groups round-robin over 5 bins inside each stratum: bin 0 -> test, bins 1-4 + a CV fold
    new["bin"] = new.groupby("stratum").cumcount() % 5
    offset = new.groupby("stratum").ngroup() % 5          # rotate so small strata don't all start in test
    new["bin"] = (new["bin"] + offset) % 5
    new["split"] = np.where(new["bin"] == 0, "test", "train")
    tr = new[new.split == "train"].copy()
    tr = tr.sample(frac=1.0, random_state=int(rng.integers(1 << 31))).sort_values("stratum", kind="stable")
    tr["fold"] = (tr.groupby("stratum").cumcount() + tr.groupby("stratum").ngroup()) % K
    new = new.merge(tr[["split_group", "fold"]], on="split_group", how="left")
    out = pd.concat([old, new[["split_group", "split", "fold"]]], ignore_index=True)
    out["fold"] = out["fold"].astype("Int64")
    OUT.parent.mkdir(exist_ok=True)
    out.sort_values("split_group").to_csv(OUT, index=False)
    full = g.merge(out, on="split_group")
    print(f"wrote {OUT} ({len(out)} groups; {len(new)} new)")
    print(full.groupby(["split"]).agg(groups=("split_group", "size"), videos=("n_rows", "sum")))
    print(pd.crosstab(full.condition, full.split))
    print(pd.crosstab(full.skin, full.split))
    print("train folds:", full[full.split == "train"].fold.value_counts().sort_index().to_dict())


if __name__ == "__main__":
    sys.exit(main())
