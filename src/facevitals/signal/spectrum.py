"""Spectral peak search in the HR band.

One estimator for now: Hann-windowed periodogram, zero-padded for fine frequency steps,
peak restricted to the band. Welch and time-domain peak counting are planned comparisons
(``docs/archive/round1/ROUND1_WORKPLAN.md``, section 2). Zero-padding interpolates the spectrum; it does
not improve the true resolution, which is about 1 / window length.
"""

from __future__ import annotations

import numpy as np
from scipy.signal import find_peaks, periodogram, welch

from facevitals.signal.filters import HR_BAND_HZ

__all__ = ["SPECTRAL_METHODS", "band_spectrum", "dominant_frequency", "estimate_frequency", "peak_count_frequency",
           "peak_dominance_db", "spectral_snr_db", "welch_frequency"]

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


def band_spectrum(x: np.ndarray, fs: float, band: tuple[float, float] = HR_BAND_HZ,
                  min_nfft: int = 8192) -> tuple[np.ndarray, np.ndarray] | None:
    """(freqs, power) of the Hann periodogram inside ``band``; None for unusable input."""
    return _band_power(x, fs, band, min_nfft)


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
    harmonic: bool = True,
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

    ``harmonic=False`` (D30): fundamental window only. With the harmonic window, the SNR is
    frequency-biased inside a 0.7-3 Hz band (the 2nd harmonic is in band only below 1.5 Hz),
    and per-ROI selection by it preferred wrong low peaks (D29).
    """
    fp = _band_power(x, fs, band, min_nfft)
    if fp is None or not np.isfinite(f_hz):
        return float("nan")
    f, p = fp
    if half_width_hz is None:
        half_width_hz = max(0.1, 2.0 * fs / np.asarray(x).size)
    sig = np.abs(f - f_hz) <= half_width_hz
    if harmonic:
        sig |= np.abs(f - 2 * f_hz) <= 2 * half_width_hz
    s, n = p[sig].sum(), p[~sig].sum()
    if not (s > 0 and n > 0):
        return float("nan")
    return float(10 * np.log10(s / n))


def peak_dominance_db(
    x: np.ndarray,
    fs: float,
    f_hz: float,
    band: tuple[float, float] = HR_BAND_HZ,
    half_width_hz: float | None = None,
    min_nfft: int = 8192,
) -> float:
    """How unambiguous the chosen peak is (D30): 10 log10 of the largest periodogram power
    within +-``half_width_hz`` of ``f_hz`` over the largest rival peak in ``band`` outside that
    window (local maxima, and the band-edge bins). Default half-width as ``spectral_snr_db``
    (covers the Hann main lobe). +inf when there is no rival; NaN for unusable input.
    """
    fp = _band_power(x, fs, band, min_nfft)
    if fp is None or not np.isfinite(f_hz):
        return float("nan")
    f, p = fp
    if half_width_hz is None:
        half_width_hz = max(0.1, 2.0 * fs / np.asarray(x).size)
    near = np.abs(f - f_hz) <= half_width_hz
    if not near.any():
        return float("nan")
    idx, _ = find_peaks(p)
    cand = np.concatenate([idx, [0, p.size - 1]])
    cand = cand[~near[cand]]
    main = p[near].max()
    if cand.size == 0 or not p[cand].max() > 0:
        return float("inf")
    return float(10 * np.log10(main / p[cand].max()))


SPECTRAL_METHODS = ("periodogram", "welch", "peak_count")


def welch_frequency(
    x: np.ndarray,
    fs: float,
    band: tuple[float, float] = HR_BAND_HZ,
    segment_s: float = 5.0,
    overlap: float = 0.5,
    min_nfft: int = 8192,
) -> float:
    """Largest peak in ``band`` of the Welch spectrum (Hann segments of ``segment_s``, averaged).

    Averaging lowers spectral noise but the true resolution is about 1 / ``segment_s``
    (zero-padding only interpolates). Falls back to one segment if ``x`` is shorter.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 2 or not np.all(np.isfinite(x)) or not np.std(x) > _FLAT_STD:
        return float("nan")
    nper = min(x.size, max(2, round(segment_s * fs)))
    nover = min(nper - 1, round(overlap * nper))
    nfft = max(min_nfft, 1 << int(np.ceil(np.log2(nper))))
    freqs, power = welch(x - x.mean(), fs=fs, window="hann", nperseg=nper, noverlap=nover, nfft=nfft, detrend=False)
    in_band = (freqs >= band[0]) & (freqs <= band[1])
    if not in_band.any() or not power[in_band].max() > 0:
        return float("nan")
    return float(freqs[in_band][np.argmax(power[in_band])])


def peak_count_frequency(x: np.ndarray, fs: float, band: tuple[float, float] = HR_BAND_HZ,
                         min_peaks: int = 3) -> float:
    """1 / median interval between waveform peaks (time domain, no spectrum).

    Peaks: local maxima above the mean, at least 1 / band[1] apart (no two beats faster than
    the top of the band). Sub-sample peak times by parabolic interpolation. NaN with fewer than
    ``min_peaks`` peaks or a result outside ``band``.
    """
    x = np.asarray(x, dtype=np.float64)
    if x.ndim != 1 or x.size < 3 or not np.all(np.isfinite(x)) or not np.std(x) > _FLAT_STD:
        return float("nan")
    x = x - x.mean()
    idx, _ = find_peaks(x, height=0.0, distance=max(1, int(np.floor(fs / band[1]))))
    if idx.size < min_peaks:
        return float("nan")
    inner = (idx > 0) & (idx < x.size - 1)
    t = idx.astype(float)
    a, b, c = x[idx[inner] - 1], x[idx[inner]], x[idx[inner] + 1]
    den = a - 2 * b + c
    t[inner] += np.where(den != 0, 0.5 * (a - c) / np.where(den != 0, den, 1.0), 0.0)
    f = float(fs / np.median(np.diff(t)))
    return f if band[0] <= f <= band[1] else float("nan")


def estimate_frequency(x: np.ndarray, fs: float, method: str = "periodogram",
                       band: tuple[float, float] = HR_BAND_HZ, welch_segment_s: float = 5.0,
                       welch_overlap: float = 0.5) -> float:
    """HR frequency (Hz) of a band-passed pulse waveform by the selected estimator."""
    if method == "periodogram":
        return dominant_frequency(x, fs, band)
    if method == "welch":
        return welch_frequency(x, fs, band, welch_segment_s, welch_overlap)
    if method == "peak_count":
        return peak_count_frequency(x, fs, band)
    raise ValueError(f"unknown spectral method {method!r}; choose from {SPECTRAL_METHODS}")
