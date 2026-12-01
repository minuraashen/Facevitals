"""Spectral peak search in the HR band.

One estimator for now: Hann-windowed periodogram, zero-padded for fine frequency steps,
peak restricted to the band. Welch and time-domain peak counting are planned comparisons
(``docs/ROUND1_WORKPLAN.md``, section 2). Zero-padding interpolates the spectrum; it does
not improve the true resolution, which is about 1 / window length.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import periodogram

from facevitals.signal.filters import HR_BAND_HZ

__all__ = ["dominant_frequency"]

_FLAT_STD = 1e-12


def dominant_frequency(
    x: np.ndarray,
    fs: float,
    band: tuple[float, float] = HR_BAND_HZ,
    min_nfft: int = 8192,
) -> float:
    """Frequency (Hz) of the largest periodogram peak inside ``band``.

    Returns NaN for flat, too-short or non-finite input, or if the band has no spectral bins.
    Whether a returned peak is trustworthy is decided by the quality/validity logic.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        return float("nan")
    x = x - x.mean()
    if not np.std(x) > _FLAT_STD:
        return float("nan")
    nfft = max(min_nfft, 1 << int(np.ceil(np.log2(x.size))))
    freqs, power = periodogram(x, fs=fs, window="hann", nfft=nfft, detrend=False)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    if not in_band.any() or not power[in_band].max() > 0:
        return float("nan")
    return float(freqs[in_band][np.argmax(power[in_band])])
