"""Run a classical rPPG method on one ROI of a ``SignalWindow``.

Steps: take the ROI's raw RGB means (read-only, never modified) -> linear resampling to a
uniform grid -> method -> common band-pass -> ``WaveformCandidate``.

Current scope: an ROI must be valid in every sample of the window; otherwise the candidate is
returned with all samples invalid (no value is invented). Handling partial windows and
combining ROIs are later tasks (buffer/validity and ROI-combination comparison).
A flat output (e.g. constant input) is returned with ``quality=0.0`` and ``metadata["flat"]``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from facevitals.contracts import RoiId, SignalWindow, WaveformCandidate
from facevitals.rppg.classical._common import MIN_STD
from facevitals.rppg.classical.chrom import chrom
from facevitals.rppg.classical.green import green
from facevitals.rppg.classical.pos import pos
from facevitals.signal.filters import HR_BAND_HZ, bandpass
from facevitals.signal.resample import resample_uniform

__all__ = ["METHODS", "extract_waveform"]

METHODS: dict[str, Callable[..., np.ndarray]] = {"green": green, "pos": pos, "chrom": chrom}


def extract_waveform(
    window: SignalWindow,
    method: str,
    roi: RoiId | str,
    *,
    band: tuple[float, float] = HR_BAND_HZ,
    fs: float | None = None,
    **method_kwargs: float,
) -> WaveformCandidate:
    """Pulse waveform for one method and one ROI, on a uniform time grid."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    roi = RoiId(roi)
    k = window.roi_index(roi)

    if window.n_samples < 2 or not bool(np.all(window.valid[:, k])):
        n = window.n_samples
        return WaveformCandidate(
            window.target_id, method, (roi,), window.timestamps_s,
            np.full(n, np.nan), np.zeros(n, dtype=bool),
            metadata={"reason": "roi_invalid_samples" if n >= 2 else "too_few_samples"},
        )

    grid, rgb, fs_used = resample_uniform(window.timestamps_s, window.mean_rgb[:, k, :], fs)
    raw = METHODS[method](rgb, fs_used, **method_kwargs)
    wave = bandpass(raw, fs_used, band)
    flat = not float(np.std(wave)) > MIN_STD
    return WaveformCandidate(
        window.target_id, method, (roi,), grid, wave, np.ones(grid.size, dtype=bool),
        quality=0.0 if flat else None,
        metadata={
            "fs_hz": fs_used,
            "band_hz": tuple(band),
            "resampling": "linear",
            "flat": flat,
            **{f"param_{name}": value for name, value in method_kwargs.items()},
        },
    )
