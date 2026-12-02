"""GREEN, POS and CHROM, as their original papers define them.

Each takes a ``SignalWindow`` and one ROI, and returns a ``WaveformCandidate``.
Implementation details that are easy to get wrong, taken from the sources:

**GREEN** (Verkruysse et al. 2008). The green channel, detrended and
band-passed. Wang et al. (2017, Table I) measure it as the *worst* of eight
methods overall and negative on skin types IV-V, so it is here as the reference
implementation the field started from, not as a candidate.

**POS** (Wang et al. 2017, Algorithm 1). Normalise by the *temporal mean* over
the window, project with ``[[0,1,-1],[-2,1,1]]``, tune with
``h = S1 + (sigma(S1)/sigma(S2)) * S2`` -- a **plus** -- then overlap-add
``h - mean(h)``. The window slides one sample at a time, not by half. The paper
applies no band-pass inside the method: "even the commonly used band-pass
filtering is not used". Window length is 1.6 s, which is ``l = 32`` only
because their camera ran at 20 fps.

**CHROM** (de Haan & Jeanne 2013). Same temporal-mean normalisation, then
``Xs = 3Rn - 2Gn`` and ``Ys = 1.5Rn + Gn - 1.5Bn``, each band-passed *before*
the ratio, then ``S = Xf - alpha * Yf`` with ``alpha = sigma(Xf)/sigma(Yf)`` --
a **minus**, the opposite sign to POS. Hann-windowed, 50 % overlap-add.
"""

from __future__ import annotations

import numpy as np

from ...contracts import RoiId, SignalWindow, WaveformCandidate
from ...signal.preprocess import (
    bandpass,
    detrend,
    longest_valid_run,
    uniform_resample,
)

__all__ = ["chrom", "extract", "green", "pos"]

POS_PROJECTION = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])


def _prepare(
    window: SignalWindow, roi: RoiId, max_gap_s: float
) -> tuple[np.ndarray, np.ndarray, float]:
    """Longest valid run for one ROI, on a uniform time grid.

    Returns ``(timestamps, rgb, rate)``; an empty array when nothing usable
    remains, which the callers turn into an empty candidate rather than a
    fabricated waveform.
    """
    k = window.roi_index(roi)
    valid = window.valid[:, k]
    start, stop = longest_valid_run(valid, window.timestamps_s, max_gap_s)
    if stop - start < 4:
        return np.empty(0), np.empty((0, 3)), float("nan")
    t = window.timestamps_s[start:stop]
    rgb = window.mean_rgb[start:stop, k, :]
    return uniform_resample(t, rgb)


def _temporal_normalise(rgb: np.ndarray) -> np.ndarray:
    """Divide each channel by its own temporal mean.

    Both POS and CHROM specify this, and it is not a z-score: dividing keeps
    the channels' relative pulsatile amplitudes, which is the quantity the
    projections act on. Wang criticises ICA partly for destroying it.
    """
    mean = rgb.mean(axis=0, keepdims=True)
    safe = np.where(np.abs(mean) < 1e-9, 1.0, mean)
    return rgb / safe


def _candidate(
    window: SignalWindow,
    roi: RoiId,
    method: str,
    timestamps: np.ndarray,
    values: np.ndarray,
    metadata: dict,
) -> WaveformCandidate:
    return WaveformCandidate(
        target_id=window.target_id,
        method=method,
        roi_ids=(roi,),
        timestamps_s=timestamps,
        values=values,
        valid=np.ones(timestamps.shape, dtype=bool),
        metadata=metadata,
    )


def green(
    window: SignalWindow,
    roi: RoiId,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
    causal: bool = False,
    max_gap_s: float = 0.5,
) -> WaveformCandidate:
    """Verkruysse et al. 2008: the green channel, detrended and band-passed."""
    t, rgb, fs = _prepare(window, roi, max_gap_s)
    if t.size == 0:
        return _candidate(window, roi, "green", t, np.empty(0), {"reason": "no valid run"})
    value = bandpass(detrend(rgb[:, 1]), fs, low_hz, high_hz, causal=causal)
    return _candidate(window, roi, "green", t, value,
                      {"rate_hz": fs, "band_hz": (low_hz, high_hz), "causal": causal})


def pos(
    window: SignalWindow,
    roi: RoiId,
    window_s: float = 1.6,
    max_gap_s: float = 0.5,
) -> WaveformCandidate:
    """Wang et al. 2017, Algorithm 1. No band-pass: the paper applies none."""
    t, rgb, fs = _prepare(window, roi, max_gap_s)
    if t.size == 0:
        return _candidate(window, roi, "pos", t, np.empty(0), {"reason": "no valid run"})

    # Window length comes from the measured rate, never a constant: l = 32 is
    # 1.6 s only at the paper's 20 fps. At 10 fps (constraint C5) this is 16
    # samples, which is where the standard-deviation ratio starts to be noisy.
    length = max(round(window_s * fs), 3)
    n = t.size
    out = np.zeros(n)
    if n < length:
        return _candidate(window, roi, "pos", t, out,
                          {"rate_hz": fs, "window_samples": length,
                           "reason": "window shorter than l"})

    for end in range(length, n + 1):
        begin = end - length
        normalised = _temporal_normalise(rgb[begin:end])
        s = POS_PROJECTION @ normalised.T          # 2 x l
        sigma2 = s[1].std()
        ratio = 0.0 if sigma2 < 1e-12 else s[0].std() / sigma2
        h = s[0] + ratio * s[1]                    # plus, per the paper
        out[begin:end] += h - h.mean()             # overlap-add, stride 1

    return _candidate(window, roi, "pos", t, out,
                      {"rate_hz": fs, "window_samples": length, "stride": 1,
                       "bandpassed": False})


def chrom(
    window: SignalWindow,
    roi: RoiId,
    window_s: float = 1.6,
    low_hz: float = 0.666,
    high_hz: float = 4.0,
    causal: bool = False,
    max_gap_s: float = 0.5,
) -> WaveformCandidate:
    """de Haan & Jeanne 2013: chrominance projection, Hann-windowed overlap-add.

    The default band is the paper's 40-240 bpm.
    """
    t, rgb, fs = _prepare(window, roi, max_gap_s)
    if t.size == 0:
        return _candidate(window, roi, "chrom", t, np.empty(0), {"reason": "no valid run"})

    length = max(round(window_s * fs), 4)
    step = max(length // 2, 1)                     # 50 % overlap
    n = t.size
    out = np.zeros(n)
    if n < length:
        return _candidate(window, roi, "chrom", t, out,
                          {"rate_hz": fs, "window_samples": length,
                           "reason": "window shorter than interval"})

    hann = 0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(length) / length)
    for begin in range(0, n - length + 1, step):
        segment = _temporal_normalise(rgb[begin:begin + length])
        r, g, b = segment[:, 0], segment[:, 1], segment[:, 2]
        xs = 3.0 * r - 2.0 * g
        ys = 1.5 * r + g - 1.5 * b
        # Filter before the ratio: alpha is defined on the filtered signals.
        xf = bandpass(xs, fs, low_hz, high_hz, causal=causal)
        yf = bandpass(ys, fs, low_hz, high_hz, causal=causal)
        sigma_y = yf.std()
        alpha = 0.0 if sigma_y < 1e-12 else xf.std() / sigma_y
        s = xf - alpha * yf                        # minus, opposite to POS
        out[begin:begin + length] += hann * (s - s.mean())

    return _candidate(window, roi, "chrom", t, out,
                      {"rate_hz": fs, "window_samples": length, "overlap": 0.5,
                       "band_hz": (low_hz, high_hz), "causal": causal})


METHODS = {"green": green, "pos": pos, "chrom": chrom}


def extract(window: SignalWindow, roi: RoiId, method: str, **kwargs) -> WaveformCandidate:
    """Run one named method. Raises on an unknown name rather than guessing."""
    key = method.lower()
    if key not in METHODS:
        raise ValueError(f"unknown method {method!r}; have {sorted(METHODS)}")
    return METHODS[key](window, roi, **kwargs)
