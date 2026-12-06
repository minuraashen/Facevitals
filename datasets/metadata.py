"""Manifest, label matching, patient-wise splits and leakage audits (no names or diagnoses ever enter here)."""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
SKIN_IDX = {"Fair": 0, "MediumFair": 1, "Dark": 2}
COHORT_IDX = {"N": 0, "AB": 1}
KEEP = ["video_id", "split_group", "subject_id", "group", "skin_tone", "sex", "age", "age_band", "condition", "light",
        "task", "pr_bpm", "duration_s", "fps", "width", "height", "path"]


def normalize_id(s: str) -> str:
    """Canonical recording id: basename without extension, whitespace removed (matches the ground-truth rows)."""
    return re.sub(r"\s+", "", Path(str(s)).stem)


def load_manifest(path: str | Path = REPO / "Dataset" / "subjects_manifest.csv") -> pd.DataFrame:
    m = pd.read_csv(path)
    m["video_id"] = m["video_id"].map(normalize_id)
    if m["video_id"].duplicated().any():
        raise ValueError("duplicate video ids in manifest")
    return m


def build_split_table(manifest: pd.DataFrame, splits_csv: str | Path = REPO / "config" / "splits_round1.csv",
                      val_fold: int = 0) -> pd.DataFrame:
    """Reuse the frozen subject-independent split: its held-out `test` groups stay test for every experiment;
    `train` groups of cross-validation fold `val_fold` become validation, the rest training.
    All recordings of one split_group (patient, incl. suspected duplicates) share one split."""
    sp = pd.read_csv(splits_csv)
    df = manifest[(manifest.has_video == 1) & (manifest.has_gt == 1)].drop(columns=["split"], errors="ignore").merge(sp, on="split_group", how="left")
    if df["split"].isna().any():
        raise ValueError(f"{df['split'].isna().sum()} recordings have no split assignment: "
                         f"{sorted(df.loc[df['split'].isna(), 'split_group'].unique())[:5]}")
    df["split"] = np.where(df["split"] == "test", "test", np.where(df["fold"] == val_fold, "val", "train"))
    df["skin_idx"] = df["skin_tone"].map(SKIN_IDX).fillna(1).astype(int)
    df["cohort_idx"] = df["group"].map(COHORT_IDX).astype(int)
    df["group_idx"] = df["cohort_idx"] * 3 + df["skin_idx"]
    return df[KEEP[:-1] + ["split", "fold", "skin_idx", "cohort_idx", "group_idx", "path"]].reset_index(drop=True)


def check_leakage(df: pd.DataFrame) -> None:
    n_split = df.groupby("split_group")["split"].nunique()
    bad = n_split[n_split > 1]
    if len(bad):
        raise AssertionError(f"patient leakage across splits: {list(bad.index)[:5]}")
    n_sub = df.groupby("subject_id")["split"].nunique()
    if (n_sub > 1).any():
        raise AssertionError("subject_id appears in more than one split")


def audit_labels(df: pd.DataFrame, lo: float = 42.0, hi: float = 180.0) -> dict:
    pr = df["pr_bpm"]
    return dict(n=int(len(df)), nan=int(pr.isna().sum()), below_band=int((pr < lo).sum()), above_band=int((pr > hi).sum()),
                min=float(pr.min()), max=float(pr.max()), mean=float(pr.mean()), sd=float(pr.std()))


def cohort_overlap(gt_csv_dir: str | Path = REPO / "Dataset") -> dict:
    """Count identical normalised name+age+sex between SRMC_N and SRMC_AB sheets (names are not printed or kept)."""
    d = Path(gt_csv_dir)
    keys = {}
    for g, f in (("N", "PatientDetails_Normal.xlsx - Normal.csv"), ("AB", "PatientDetails_Normal.xlsx - Abnormal.csv")):
        t = pd.read_csv(d / f, header=0)
        cols = {c.strip().lower(): c for c in t.columns}
        name_c, age_c = cols.get("name"), cols.get("age")
        sex_c = next((c for k, c in cols.items() if k in ("gender", "")), t.columns[3])
        k = (t[name_c].astype(str).str.lower().str.replace(r"[^a-z]", "", regex=True) + "|" +
             t[age_c].astype(str).str.extract(r"(\d+)")[0].fillna("") + "|" + t[sex_c].astype(str).str.lower().str[:1])
        keys[g] = set(k[t[name_c].notna()])
    both = keys["N"] & keys["AB"]
    return dict(n_N=len(keys["N"]), n_AB=len(keys["AB"]), n_shared_identity=len(both))


def write_subject_split(df: pd.DataFrame, path: str | Path) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    df[["video_id", "subject_id", "split_group", "group", "skin_tone", "age_band", "sex", "condition", "task",
        "split", "fold"]].to_csv(path, index=False)
