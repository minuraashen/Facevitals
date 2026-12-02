"""Detrending of a pulse waveform before band-pass and HR estimation (D25 comparison).

- ``none``: unchanged (only the mean is removed later by the band-pass);
- ``linear``: least-squares straight line removed;
- ``smoothness_priors``: Tarvainen, Ranta-aho & Karjalainen (IEEE TBME 2002; paper not in
  ``docs/references``): trend = (I + lambda^2 D2' D2)^-1 x, with D2 the second-difference
  matrix; output = x - trend.

lambda is not copied from other papers: it is derived from a cut-off frequency at the actual
sampling rate. Away from the ends the trend filter's frequency response is
1 / (1 + lambda^2 (2 - 2 cos w)^2) (w = 2 pi f / fs), which is 0.5 at the cut-off when
lambda = 1 / (2 - 2 cos w_c). The system is pentadiagonal and symmetric positive definite,
solved as a banded system (O(T)).
"""

from __future__ import annotations

import numpy as np
from scipy.linalg import solveh_banded
from scipy.signal import detrend as _scipy_detrend

__all__ = ["DETRENDS", "detrend_signal", "smoothness_priors_lambda"]

DETRENDS = ("none", "linear", "smoothness_priors")


def smoothness_priors_lambda(cutoff_hz: float, fs: float) -> float:
    """lambda giving a trend-filter gain of 0.5 at ``cutoff_hz`` (interior approximation)."""
    if not (0 < cutoff_hz < fs / 2):
        raise ValueError(f"cutoff {cutoff_hz} Hz must lie in (0, fs/2 = {fs / 2} Hz)")
    return float(1.0 / (2.0 - 2.0 * np.cos(2 * np.pi * cutoff_hz / fs)))


def _smoothness_priors_trend(x: np.ndarray, lam: float) -> np.ndarray:
    n = x.size
    if n < 3:
        return np.full_like(x, x.mean())
    # A = I + lam^2 D'D, D = second differences ((n-2) x n): D'D has the bands
    # main (1, 5, 6, ..., 6, 5, 1), first off (-2, -4, ..., -4, -2), second off all 1.
    w = np.array([1.0, -2.0, 1.0])
    diag = np.convolve(np.ones(n - 2), w * w)
    off1 = np.convolve(np.ones(n - 2), w[:-1] * w[1:])
    off2 = np.ones(n - 2)
    l2 = lam * lam
    ab = np.zeros((3, n))
    ab[2] = 1.0 + l2 * diag
    ab[1, 1:] = l2 * off1
    ab[0, 2:] = l2 * off2
    return solveh_banded(ab, x)


def detrend_signal(x: np.ndarray, fs: float, method: str = "none", cutoff_hz: float = 0.5) -> np.ndarray:
    """Detrended copy of the 1-D signal ``x`` (the input is never modified)."""
    x = np.asarray(x, dtype=np.float64)
    if method == "none" or x.size < 3:
        return x.copy()
    if method == "linear":
        return _scipy_detrend(x, type="linear")
    if method == "smoothness_priors":
        return x - _smoothness_priors_trend(x, smoothness_priors_lambda(cutoff_hz, fs))
    raise ValueError(f"unknown detrend {method!r}; choose from {DETRENDS}")
