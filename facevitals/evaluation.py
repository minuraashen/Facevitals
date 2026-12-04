"""Shared evaluation core (used by tools/evaluate_hr.py and tools/sweep_backend.py)."""
from __future__ import annotations

import os
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd

from . import metrics
from .config import BackEndConfig, REPO


def load_table(condition: str, include_test: bool) -> pd.DataFrame:
    """Labelled videos that have cached traces for `condition`, joined with the frozen splits."""
    m = pd.read_csv(REPO / "Dataset" / "subjects_manifest.csv")
    sp = pd.read_csv(REPO / "config" / "splits_round1.csv")
    m = m[(m.has_video == 1) & (m.has_gt == 1)].drop(columns=["split"], errors="ignore")
    m = m.merge(sp, on="split_group", how="left")
    cache = REPO / "cache" / "traces" / condition
    m["trace"] = [str(cache / f"{v}.npz") for v in m.video_id]
    m = m[[os.path.exists(p) for p in m.trace]]
    if not include_test:
        m = m[m.split == "train"]
    return m.reset_index(drop=True)


def run_clip(path: str, overrides: dict):
    """Back end on one cached trace. Returns (row dict, (window_spectra, grid) or None)."""
    from .extract import load_traces
    from .hr import estimate
    cfg = replace(BackEndConfig(), **overrides)
    try:
        res = estimate(load_traces(path), cfg, keep_bvp=False)
    except Exception as e:                               # never lose the batch for one clip
        return dict(error=repr(e)), None
    if res is None:
        return dict(error="no signal"), None
    row = dict(hr_raw=res.clip_hr_raw, hr_track_median=float(np.median(res.hr)),
               hr_first=float(res.hr[0]), hr_last=float(res.hr[-1]), flags="|".join(res.flags), **res.features)
    return row, (res.window_spectra.astype(np.float32), res.grid)


def run_all(m: pd.DataFrame, overrides: dict, workers: int = 6):
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(workers) as ex:
        outs = list(ex.map(run_clip, m.trace, [overrides] * len(m)))
    rows, spectra = [], {}
    for vid, (row, spec) in zip(m.video_id, outs):
        rows.append(row)
        if spec is not None:
            spectra[vid] = spec
    return pd.concat([m.reset_index(drop=True), pd.DataFrame(rows)], axis=1), spectra


def _train_ref(df: pd.DataFrame, r) -> pd.Series:
    if r.split == "train":
        return df[(df.split == "train") & (df.fold != r.fold)].pr_bpm
    return df[df.split == "train"].pr_bpm


def prior_estimates(df: pd.DataFrame, spectra: dict, gamma: float) -> pd.Series:
    """Clip HR with a population prior fitted WITHOUT the clip's own fold (test: all train rows)."""
    from .hr import clip_from_spectra
    out = pd.Series(np.nan, index=df.index)
    for idx, r in df.iterrows():
        if r.video_id in spectra:
            ref = _train_ref(df, r)
            E, grid = spectra[r.video_id]
            out[idx] = clip_from_spectra(E, grid, ref.mean(), ref.std(), gamma)
    return out


def mean_predictor(df: pd.DataFrame) -> pd.Series:
    return pd.Series([_train_ref(df, r).mean() for r in df.itertuples()], index=df.index)


def table(df: pd.DataFrame, cols: list, by: str | None = None) -> pd.DataFrame:
    rows = []
    groups = [("all", df)] if by is None else list(df.groupby(by))
    for name, g in groups:
        for c in cols:
            s = metrics.summary(g[c], g.pr_bpm)
            rows.append(dict(group=name, estimator=c, **{k: s.get(k) for k in
                             ("n", "mae", "rmse", "r", "bias", "loa_lo", "loa_hi", "within5", "within10")}))
    return pd.DataFrame(rows)


def device(df: pd.DataFrame) -> pd.Series:
    """Recording type = codec x resolution class (the pulse visibility differs strongly between them, docs/14 §6.1)."""
    big = np.maximum(df.width, df.height) >= 1000
    codec = df.codec.astype(str).str.upper().str.replace("HEVC", "HEVC").str.replace("H264", "H264")
    return pd.Series(codec + np.where(big, ">=1080p", "<=848x480"), index=df.index)


# ------------------------------------------------------------------ frozen-pipeline evaluation
def run_clip_frozen(path: str):
    """Frozen Round 1 back end + confidence-gated prior on one cached trace."""
    from .extract import load_traces
    from .hr import estimate
    from .pipeline import finalise, load_frozen
    cfg, cal, gmax = load_frozen()
    try:
        res = finalise(estimate(load_traces(path), cfg.back, keep_bvp=False), cfg, cal, gmax)
    except Exception as e:
        return dict(error=repr(e))
    if res is None:
        return dict(error="no signal")
    return dict(hr_final=res.clip_hr, hr_raw=res.clip_hr_raw, confidence=res.confidence,
                flags="|".join(res.flags), **res.features)


def evaluate_frozen(condition: str, include_test: bool, workers: int = 6) -> pd.DataFrame:
    from concurrent.futures import ProcessPoolExecutor
    m = load_table(condition, include_test)
    with ProcessPoolExecutor(workers) as ex:
        rows = list(ex.map(run_clip_frozen, m.trace))
    df = pd.concat([m.reset_index(drop=True), pd.DataFrame(rows)], axis=1)
    df["device"] = device(df)
    df["condition_run"] = condition
    return df
