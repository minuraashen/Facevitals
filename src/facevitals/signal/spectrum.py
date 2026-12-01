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

__all__ = ["dominant_frequency", "spectral_snr_db"]

_FLAT_STD = 1e-12


def _band_power(x: np.ndarray, fs: float, band: tuple[float, float], min_nfft: int):
    """(freqs, power) of the Hann periodogram restricted to ``band``, or None if unusable."""
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)):
        return None
    x = x - x.mean()
    if not np.std(x) > _FLAT_STD:
        return None
    nfft = max(min_nfft, 1 << int(np.ceil(np.log2(x.size))))
    freqs, power = periodogram(x, fs=fs, window="hann", nfft=nfft, detrend=False)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    if not in_band.any() or not power[in_band].max() > 0:
        return None
    return freqs[in_band], power[in_band]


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
    fp = _band_power(x, fs, band, min_nfft)
    if fp is None:
        return float("nan")
    return float(fp[0][np.argmax(fp[1])])


def spectral_snr_db(
    x: np.ndarray,
    fs: float,
    f_hz: float,
    band: tuple[float, float] = HR_BAND_HZ,
    half_width_hz: float | None = None,
    min_nfft: int = 8192,
) -> float:
    """Spectral SNR in dB after de Haan & Jeanne 2013 (eq. 19, Fig. 3): power inside a binary
    template (+-``half_width_hz`` around ``f_hz``, twice as wide around ``2 f_hz``) over the
    power outside it. Differences from the paper: the template is centred on the estimated
    peak (no reference at run time), the sum runs over ``band`` (paper 30-240 bpm), and the
    width is set in Hz (paper: 5 bins of a 512-bin spectrum). By default the half-width is
    max(0.1 Hz, 2 / window length): never narrower than the Hann main lobe, otherwise a clean
    pulse in a short window would leak out of its own template.

    NaN when the input is unusable or no power is left outside the peaks. A quality feature
    only: thresholds are fitted on development data (quality step), not here.
    """
    fp = _band_power(x, fs, band, min_nfft)
    if fp is None or not np.isfinite(f_hz):
        return float("nan")
    f, p = fp
    if half_width_hz is None:
        half_width_hz = max(0.1, 2.0 * fs / np.asarray(x).size)
    sig = (np.abs(f - f_hz) <= half_width_hz) | (np.abs(f - 2 * f_hz) <= 2 * half_width_hz)
    s, n = p[sig].sum(), p[~sig].sum()
    if not (s > 0 and n > 0):
        return float("nan")
    return float(10 * np.log10(s / n))
