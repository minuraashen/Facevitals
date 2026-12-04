"""Artefact reference regression (P4-1, D76), reimplemented from the team's main pipeline
(``facevitals/roi.py`` RoiSampler / frame_mean / motion_features, ``facevitals/hr.py`` build_refs,
``facevitals/dsp.py`` regress_out on ``main``; frozen ``regress = (bg, motion)``, ridge 0.05).

Per frame (``reference_features``): mean RGB of two background patches beside the face and of the frame
outside the face box, plus four head-motion features from the 478 landmarks. Per window
(``reference_matrix``): background -> POS and normalised green; motion mean-removed; every column
detrended and band-passed exactly like the pulse. ``regress_out`` removes the ridge fit of the
standardised references from the pulse waveform. Causal: a window uses only its own samples.
"""

from __future__ import annotations

import numpy as np

from facevitals.roi.full_skin import FACE_OVAL
from facevitals.rppg.classical.pos import pos
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import bandpass

__all__ = ["BG", "MOTION", "N_FEATURES", "RIDGE", "reference_features", "reference_matrix", "regress_out"]

RIDGE = 0.05
EYE_R, EYE_L = 33, 263
BG = ("bg_l", "bg_r", "frame")  # 3 x RGB = columns 0..8
MOTION = ("cx", "cy", "scale", "roll")  # columns 9..12
N_FEATURES = 13
_OVAL = list(FACE_OVAL)


def reference_features(rgb: np.ndarray, landmarks: np.ndarray | None) -> np.ndarray:
    """13 per-frame reference values (NaN where unavailable): bg_l RGB, bg_r RGB, frame RGB, motion."""
    out = np.full(N_FEATURES, np.nan)
    if landmarks is None or landmarks.shape[0] < 468 or not np.all(np.isfinite(landmarks[_OVAL])):
        return out
    h, w = rgb.shape[:2]
    ov = landmarks[_OVAL]
    x0, y0 = (np.floor(ov.min(0)).astype(int) - 2).tolist()
    x1, y1 = (np.ceil(ov.max(0)).astype(int) + 2).tolist()
    x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, w), min(y1, h)
    fw, fh = x1 - x0, y1 - y0
    if fw <= 0 or fh <= 0:
        return out
    bw = int(0.35 * fw)
    by0 = y0 + fh // 4
    by1 = min(by0 + bw, h)
    for k, bx0 in ((0, x0 - int(1.2 * bw)), (1, x1 + int(0.2 * bw))):
        if bw >= 4 and bx0 >= 0 and bx0 + bw <= w and by1 - by0 >= 4:
            out[3 * k:3 * k + 3] = rgb[by0:by1, bx0:bx0 + bw].reshape(-1, 3).mean(0)
    small = rgb[::4, ::4]
    m = np.ones(small.shape[:2], bool)
    m[y0 // 4:(y1 + 3) // 4, x0 // 4:(x1 + 3) // 4] = False
    if m.sum() >= 16:
        out[6:9] = small[m].reshape(-1, 3).mean(0)
    c = ov.mean(0)
    v = landmarks[EYE_L] - landmarks[EYE_R]
    out[9:13] = [c[0], c[1], float(np.hypot(*v)), float(np.arctan2(v[1], v[0]))]
    return out


def _filt(x: np.ndarray, fs: float, detrend: str, cutoff: float, band, order: int) -> np.ndarray:
    return bandpass(detrend_signal(x, fs, detrend, cutoff), fs, band, order=order)


def reference_matrix(refs: np.ndarray, fs: float, *, groups=("bg", "motion"), detrend: str = "smoothness_priors",
                     detrend_cutoff_hz: float = 0.5, band=(0.7, 3.0), order: int = 2) -> np.ndarray:
    """(n x k) filtered reference columns for one window of per-sample features (n x 13)."""
    cols = []
    if "bg" in groups:
        for j in range(3):
            x = refs[:, 3 * j:3 * j + 3]
            if not np.all(np.isfinite(x)) or not np.all(x.mean(0) > 1.0) or np.ptp(x) <= 0:
                continue
            cols.append(_filt(pos(x, fs), fs, detrend, detrend_cutoff_hz, band, order))
            cols.append(_filt(x[:, 1] / x[:, 1].mean() - 1.0, fs, detrend, detrend_cutoff_hz, band, order))
    if "motion" in groups:
        for j in range(9, 13):
            x = refs[:, j]
            if np.all(np.isfinite(x)) and np.ptp(x) > 0:
                cols.append(_filt(x - x.mean(), fs, detrend, detrend_cutoff_hz, band, order))
    return np.column_stack(cols) if cols else np.zeros((refs.shape[0], 0))


def regress_out(s: np.ndarray, M: np.ndarray | None, ridge: float = RIDGE) -> np.ndarray:
    """Remove the ridge fit of the standardised references M (n x k) from s (n); as ``dsp.regress_out``."""
    if M is None or M.shape[1] == 0:
        return s
    M = M - M.mean(0)
    sd = M.std(0)
    keep = sd > 1e-12
    if not keep.any():
        return s
    Z = M[:, keep] / sd[keep]
    y = s - s.mean()
    if ridge > 0:
        beta = np.linalg.solve(Z.T @ Z + ridge * len(y) * np.eye(Z.shape[1]), Z.T @ y)
    else:
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return s - Z @ beta
