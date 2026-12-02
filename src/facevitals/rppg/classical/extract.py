"""Run a classical rPPG method on one ROI of a ``SignalWindow``.

Steps: take the ROI's raw RGB means (read-only, never modified) -> linear resampling to a
uniform grid -> method -> optional detrend (``signal.detrend``, default none) -> common
band-pass -> ``WaveformCandidate``.

Short gaps (D22): with ``max_gap_s`` / ``max_fill_frac`` > 0, interior holes up to
``max_gap_s`` covering at most ``max_fill_frac`` of the window are bridged linearly by the
resampling (only valid samples are passed in; raw values are never changed). The defaults (0)
keep the strict rule: one invalid sample makes the ROI unusable for the window. An unusable
ROI gives a candidate with all samples invalid (no value is invented). Combining ROIs is a
later task (ROI-combination comparison).
A flat output (e.g. constant input) is returned with ``quality=0.0`` and ``metadata["flat"]``.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np

from facevitals.contracts import RoiId, SignalWindow, WaveformCandidate
from facevitals.rppg.classical._common import MIN_STD
from facevitals.rppg.classical.chrom import chrom
from facevitals.rppg.classical.green import green
from facevitals.rppg.classical.omit import omit
from facevitals.rppg.classical.pos import pos
from facevitals.rppg.classical.ssa import green_ssa, green_ssa_select
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import HR_BAND_HZ, bandpass
from facevitals.signal.gaps import check_gaps
from facevitals.signal.resample import resample_uniform

__all__ = ["METHODS", "extract_waveform"]

METHODS: dict[str, Callable[..., np.ndarray]] = {"green": green, "pos": pos, "chrom": chrom, "omit": omit,
                                                 "green_ssa": green_ssa, "green_ssa_select": green_ssa_select}


def extract_waveform(
    window: SignalWindow,
    method: str,
    roi: RoiId | str,
    *,
    band: tuple[float, float] = HR_BAND_HZ,
    fs: float | None = None,
    max_gap_s: float = 0.0,
    max_fill_frac: float = 0.0,
    detrend: str = "none",
    detrend_cutoff_hz: float = 0.5,
    bandpass_order: int = 2,
    **method_kwargs: float,
) -> WaveformCandidate:
    """Pulse waveform for one method and one ROI, on a uniform time grid."""
    if method not in METHODS:
        raise ValueError(f"unknown method {method!r}; choose from {sorted(METHODS)}")
    roi = RoiId(roi)
    k = window.roi_index(roi)

    n = window.n_samples
    gaps = check_gaps(window.timestamps_s, window.valid[:, k], max_gap_s, max_fill_frac) if n >= 2 else None
    if gaps is None or not gaps.usable:
        reason = "too_few_samples" if gaps is None else (
            "roi_invalid_samples" if max_gap_s <= 0 and max_fill_frac <= 0 else gaps.reason)
        return WaveformCandidate(
            window.target_id, method, (roi,), window.timestamps_s,
            np.full(n, np.nan), np.zeros(n, dtype=bool), metadata={"reason": reason},
        )

    v = window.valid[:, k]
    if fs is None:
        fs = window.effective_fps  # the frame rate, not the (sparser) valid-sample rate
    grid, rgb, fs_used = resample_uniform(window.timestamps_s[v], window.mean_rgb[v, k, :], fs)
    raw = METHODS[method](rgb, fs_used, **method_kwargs)
    wave = bandpass(detrend_signal(raw, fs_used, detrend, detrend_cutoff_hz), fs_used, band, order=bandpass_order)
    flat = not float(np.std(wave)) > MIN_STD
    return WaveformCandidate(
        window.target_id, method, (roi,), grid, wave, np.ones(grid.size, dtype=bool),
        quality=0.0 if flat else None,
        metadata={
            "fs_hz": fs_used,
            "band_hz": tuple(band),
            "bandpass_order": bandpass_order,
            "resampling": "linear",
            "flat": flat,
            "filled_frac": gaps.filled_frac,
            "detrend": detrend if detrend == "none" else f"{detrend}@{detrend_cutoff_hz:g}Hz",
            "max_hole_s": gaps.max_hole_s,
            **{f"param_{name}": value for name, value in method_kwargs.items()},
        },
    )
