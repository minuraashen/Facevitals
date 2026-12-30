"""Benchmark one recording from its cached traces: our method vs textbook projections on the same front end,
against the contact reference, under the two protocols used in the literature.

Protocols:
  video  - one HR per recording (rPPG-Toolbox default; most published tables). Reference = toolbox FFT HR of
           the contact PPG over the analysed span. Ours = median of the per-second track (clip_hr_raw).
           Textbook baselines = toolbox FFT HR of the whole-span projection, as the toolbox computes them.
  window - per-second track vs the reference HR over the same window (our window length, centred on the
           same time). Stricter, and closer to monitoring use.

Everything here is label-free: nothing is fitted on any dataset.
"""
from __future__ import annotations

import numpy as np

from . import baselines, dsp
from .config import BackEndConfig
from .datasets.base import Reference
from .hr import IDX, estimate, prepare
from .reference import TOOLBOX_BAND, fft_hr, video_hr, window_hr

TEXTBOOK = ("green", "chrom", "pos")
# label-free baselines ported from origin/round1-setup-lahiru (facevitals/baselines.py)
EXTRA = ("omit", "asf_pos", "asf_chrom", "green_ssa", "2sr")
BASELINES = TEXTBOOK + EXTRA


def _uniform_corr(arrays: dict, fs: float) -> np.ndarray | None:
    """Skin-pixel correlation matrices on a uniform grid (gaps interpolated), or None if not in the traces."""
    c = arrays.get("skin_corr")
    t = np.asarray(arrays["t"], float)
    if c is None or len(c) != len(t):
        return None
    c = c.reshape(len(t), 9)
    ok = np.all(np.isfinite(c), axis=1)
    if ok.sum() < 3 * fs:
        return None
    first, last = np.flatnonzero(ok)[[0, -1]]
    tt = t[first:last + 1]
    cc = np.stack([np.interp(tt, t[ok], c[ok, j]) for j in range(9)], 1)
    _, cu = dsp.resample_uniform(tt, cc, fs)
    return cu.reshape(-1, 3, 3)


def textbook_hr(arrays: dict, cfg: BackEndConfig, method: str, band=TOOLBOX_BAND) -> float:
    """One method on the full-skin mask, no artefact regression or fusion, toolbox HR on the whole span."""
    prep = prepare({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in arrays.items()}, cfg)
    if prep is None:
        return float("nan")
    fs, _, R, _, _, _ = prep
    rgb = R[:, IDX["skin"]]
    if method == "green":
        x = dsp.green(rgb, fs)
    elif method == "chrom":
        x = dsp.chrom(rgb, fs, cfg.proj_win_s, band[0], band[1])
    elif method == "pos":
        x = dsp.pos(rgb, fs, cfg.proj_win_s)
    elif method == "omit":
        x = baselines.omit(rgb, fs)
    elif method == "asf_pos":
        x = baselines.asf_project(rgb, fs, lambda c, f: dsp.pos(c, f, cfg.proj_win_s))
    elif method == "asf_chrom":
        x = baselines.asf_project(rgb, fs, lambda c, f: dsp.chrom(c, f, cfg.proj_win_s, band[0], band[1]))
    elif method == "green_ssa":
        x = baselines.green_ssa(rgb, fs)
    elif method == "2sr":
        corr = _uniform_corr(arrays, fs)
        if corr is None:
            return float("nan")
        x = baselines.twosr(corr, fs)
    else:
        raise ValueError(method)
    if not np.any(x):
        return float("nan")
    return fft_hr(x, fs, band)


def evaluate(arrays: dict, ref: Reference, cfg: BackEndConfig, band=TOOLBOX_BAND) -> tuple[dict, dict]:
    """Returns (row, windows). row: video-level estimates and reference; windows: per-window arrays."""
    t = arrays["t"]
    span = float(t[-1]) if len(t) else 0.0
    row = dict(ref_hr=video_hr(ref, span, band=band), duration_s=span)
    res = estimate({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in arrays.items()}, cfg)
    if res is None:
        row.update(ours=np.nan, face_frac=0.0)
        windows = dict(t=np.zeros(0), est=np.zeros(0), ref=np.zeros(0))
    else:
        row.update(ours=res.clip_hr_raw, face_frac=res.features.get("face_frac", np.nan),
                   peak_mass=res.features.get("peak_mass_raw", np.nan),
                   win_consistency=res.features.get("win_consistency", np.nan),
                   motion_s=res.features.get("motion_s", np.nan))
        win = min(cfg.win_s, max(span - 1.0, 4.0))
        windows = dict(t=res.t, est=res.hr, ref=window_hr(ref, res.t, win, band=band))
    for m in BASELINES:
        row[m] = textbook_hr(arrays, cfg, m, band)
    return row, windows
