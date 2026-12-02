"""Resampling, detrending and band-pass, shared by every rPPG method.

Three rules shape this module.

**Resample only inside a continuous valid run.** Camera timestamps are not
uniform, and POS and CHROM both assume they are. Interpolating across a gap
invents samples that were never captured, so a run is cut at the first gap
rather than bridged.

**Detrend before anything spectral.** On SRMC_N a forehead trace drifts several
times the pulse amplitude across thirty seconds. That drift sits at 0-0.5 Hz,
below the 0.7-3 Hz band, but it leaks upward through a finite window and
dominates the low end of any periodogram.

**Say which filter ran.** ``filtfilt`` is zero-phase and non-causal: it uses
future samples. Verkruysse used it, and it is right for offline work, but a
live run cannot. Both are available and every waveform records which it got,
so an offline result is never quietly compared against a live one.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sp

__all__ = [
    "bandpass",
    "detrend",
    "effective_rate",
    "longest_valid_run",
    "uniform_resample",
]


def effective_rate(timestamps: np.ndarray) -> float:
    """Sampling rate from the median interval. NaN with fewer than two samples."""
    t = np.asarray(timestamps, dtype=np.float64)
    if t.size < 2:
        return float("nan")
    step = float(np.median(np.diff(t)))
    return 1.0 / step if step > 0 else float("nan")


def longest_valid_run(
    valid: np.ndarray, timestamps: np.ndarray, max_gap_s: float
) -> tuple[int, int]:
    """Longest slice where samples are valid and no interval exceeds ``max_gap_s``.

    Returns ``(start, stop)`` as a half-open range, or ``(0, 0)`` if nothing
    qualifies. Length is measured in samples; two runs of equal length resolve
    to the earlier one.
    """
    valid = np.asarray(valid, dtype=bool)
    t = np.asarray(timestamps, dtype=np.float64)
    if valid.size == 0:
        return (0, 0)

    best = (0, 0)
    start = None
    for i in range(valid.size):
        broken = not valid[i] or (
            start is not None and i > 0 and t[i] - t[i - 1] > max_gap_s
        )
        if broken:
            if start is not None and i - start > best[1] - best[0]:
                best = (start, i)
            start = i if valid[i] else None
        elif start is None:
            start = i
    if start is not None and valid.size - start > best[1] - best[0]:
        best = (start, valid.size)
    return best


def uniform_resample(
    timestamps: np.ndarray, values: np.ndarray, rate: float | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Put an irregularly sampled run on a uniform grid.

    Linear interpolation is enough here: it is applied *within* a continuous
    run, over gaps of at most one or two frames, where a higher-order fit would
    add ringing without adding information.
    """
    t = np.asarray(timestamps, dtype=np.float64)
    v = np.asarray(values, dtype=np.float64)
    if t.ndim != 1 or v.shape[0] != t.shape[0]:
        raise ValueError("timestamps and values must share their first axis")
    if t.size < 2:
        return t, v, float("nan")

    fs = effective_rate(t) if rate is None else float(rate)
    if not np.isfinite(fs) or fs <= 0:
        raise ValueError(f"cannot resample at rate {fs}")

    # The epsilon matters: for an already-uniform input the product lands a
    # hair below the integer and floor would drop the last sample.
    n = int(np.floor((t[-1] - t[0]) * fs + 1e-9)) + 1
    grid = t[0] + np.arange(n) / fs
    if v.ndim == 1:
        out = np.interp(grid, t, v)
    else:
        out = np.column_stack([np.interp(grid, t, v[:, c]) for c in range(v.shape[1])])
    return grid, out, fs


def detrend(values: np.ndarray, order: int = 2) -> np.ndarray:
    """Remove a low-order polynomial trend, column-wise.

    A polynomial rather than a high-pass filter: it has no transient at the
    window edges, and the windows here are short enough that a quadratic
    captures illumination drift without touching the pulse band.
    """
    v = np.asarray(values, dtype=np.float64)
    n = v.shape[0]
    if n <= order + 1:
        return v - v.mean(axis=0, keepdims=True)
    x = np.arange(n, dtype=np.float64)
    if v.ndim == 1:
        return v - np.polyval(np.polyfit(x, v, order), x)
    return np.column_stack(
        [v[:, c] - np.polyval(np.polyfit(x, v[:, c], order), x) for c in range(v.shape[1])]
    )


def bandpass(
    values: np.ndarray,
    rate: float,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
    order: int = 4,
    causal: bool = False,
) -> np.ndarray:
    """Butterworth band-pass along the first axis.

    ``causal=False`` runs ``sosfiltfilt``: zero phase, and it uses future
    samples. ``causal=True`` runs ``sosfilt``, which a live pipeline can use
    but which delays and distorts phase. The caller records which one ran.
    """
    v = np.asarray(values, dtype=np.float64)
    nyquist = rate / 2.0
    if not np.isfinite(rate) or rate <= 0:
        raise ValueError(f"invalid sampling rate {rate}")
    if high_hz >= nyquist:
        # Nothing above Nyquist exists to remove, so the band becomes a
        # high-pass. Silently clipping would misreport what was applied.
        high_hz = nyquist * 0.99
    if low_hz >= high_hz:
        raise ValueError(f"empty band: {low_hz}-{high_hz} Hz at {rate} Hz")

    sos = sp.butter(order, [low_hz, high_hz], btype="band", fs=rate, output="sos")
    # filtfilt needs a few times the filter length; fall back rather than raise.
    if not causal and v.shape[0] > 3 * (2 * order + 1):
        return sp.sosfiltfilt(sos, v, axis=0)
    return sp.sosfilt(sos, v, axis=0)
