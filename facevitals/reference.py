"""Reference HR from a contact PPG waveform, using the rPPG-Toolbox convention so our numbers are comparable to
published benchmarks (Liu et al., NeurIPS 2023 D&B; evaluation/post_process.py, calculate_metric_per_video):
detrend (smoothness priors, lambda = 100) -> 1st-order Butterworth band-pass (filtfilt) -> periodogram with
next-power-of-2 FFT -> peak frequency in the band.

Band: the toolbox code default is 0.6-3.3 Hz. Its comments say 0.75-2.5 Hz reproduces the paper's tables.
We report with the code default (TOOLBOX_BAND) and keep the paper band (PAPER_BAND) as a sensitivity check.
"""
from __future__ import annotations

import numpy as np
from scipy import signal, sparse
from scipy.sparse.linalg import spsolve

from .datasets.base import Reference

TOOLBOX_BAND = (0.6, 3.3)
PAPER_BAND = (0.75, 2.5)


def detrend(x: np.ndarray, lam: float = 100.0) -> np.ndarray:
    """Smoothness-priors detrending (Tarvainen et al. 2002), the same operator as rPPG-Toolbox `_detrend`,
    solved sparsely: x - (I + lam^2 D'D)^-1 x."""
    x = np.asarray(x, float)
    n = len(x)
    if n < 3:
        return x - x.mean()
    D = sparse.diags([np.ones(n - 2), -2 * np.ones(n - 2), np.ones(n - 2)], [0, 1, 2], shape=(n - 2, n))
    A = (sparse.identity(n) + lam ** 2 * (D.T @ D)).tocsc()
    return x - spsolve(A, x)


def fft_hr(x: np.ndarray, fs: float, band=TOOLBOX_BAND, prefilter: bool = True, nfft_min: int = 0) -> float:
    """HR (bpm) of a pulse signal: toolbox detrend + band-pass + periodogram peak.
    nfft_min = 0 is the toolbox's next-power-of-2 FFT (bin = fs/nfft: ~1.8 bpm for 30 s, ~7 bpm for 8 s at 30 Hz).
    Short windows need zero-padding (nfft_min) or the reference is quantised to the FFT bins."""
    x = np.asarray(x, float)
    if len(x) < 8 or not np.all(np.isfinite(x)):
        return float("nan")
    lo, hi = band
    if prefilter:
        x = detrend(x, 100.0)
        b, a = signal.butter(1, [lo / fs * 2, hi / fs * 2], btype="bandpass")
        x = signal.filtfilt(b, a, x)
    nfft = max(1 << (len(x) - 1).bit_length(), nfft_min)
    f, p = signal.periodogram(x, fs=fs, nfft=nfft, detrend=False)
    m = (f >= lo) & (f <= hi)
    return float(f[m][np.argmax(p[m])] * 60.0)


def uniform_ppg(ref: Reference, fs: float = 30.0, t0: float | None = None, t1: float | None = None):
    """Reference PPG linearly resampled onto a uniform grid at fs over [t0, t1] (default: its full span)."""
    if ref.ppg is None or ref.t_ppg is None:
        raise ValueError("this reference has no PPG waveform")
    t0 = ref.t_ppg[0] if t0 is None else max(t0, ref.t_ppg[0])
    t1 = ref.t_ppg[-1] if t1 is None else min(t1, ref.t_ppg[-1])
    tu = np.arange(t0, t1, 1.0 / fs)
    return tu, np.interp(tu, ref.t_ppg, ref.ppg)


def video_hr(ref: Reference, t_end: float | None = None, fs: float = 30.0, band=TOOLBOX_BAND) -> float:
    """Whole-recording reference HR (the toolbox's default, video-level protocol), over [0, t_end]."""
    _, x = uniform_ppg(ref, fs, 0.0, t_end)
    return fft_hr(x, fs, band)


def window_hr(ref: Reference, centres: np.ndarray, win_s: float, fs: float = 30.0, band=TOOLBOX_BAND,
              nfft_min: int = 8192) -> np.ndarray:
    """Reference HR of each window [c - win_s/2, c + win_s/2]; NaN where the window is not fully covered.
    Zero-padded (nfft_min; 0.22 bpm bins at 30 Hz) so the reference is not quantised on short windows."""
    out = np.full(len(centres), np.nan)
    for i, c in enumerate(np.asarray(centres, float)):
        a, b = c - win_s / 2, c + win_s / 2
        if ref.t_ppg is None or a < ref.t_ppg[0] - 0.5 / fs or b > ref.t_ppg[-1] + 0.5 / fs:
            continue
        _, x = uniform_ppg(ref, fs, a, b)
        out[i] = fft_hr(x, fs, band, nfft_min=nfft_min)
    return out
