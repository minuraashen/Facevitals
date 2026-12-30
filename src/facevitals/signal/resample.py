"""Resampling of timestamped samples onto a uniform time grid.

Linear interpolation is the starting choice; raw-timestamp spectral analysis (Lomb-Scargle)
is a planned comparison (``docs/archive/round1/ROUND1_WORKPLAN.md``, section 1). Callers must not pass data
spanning an identity change or a long gap; that is the buffer's responsibility.
"""

from __future__ import annotations

import numpy as np

__all__ = ["resample_uniform"]


def resample_uniform(
    timestamps_s: np.ndarray, values: np.ndarray, fs: float | None = None
) -> tuple[np.ndarray, np.ndarray, float]:
    """Linearly resample ``values`` (T or T x ...) to a uniform grid starting at the first sample.

    ``fs`` defaults to 1 / median interval. Returns ``(grid_timestamps, grid_values, fs)``.
    The grid never extends past the last input sample (no extrapolation).
    """
    t = np.asarray(timestamps_s, dtype=np.float64)
    x = np.asarray(values, dtype=np.float64)
    if t.ndim != 1 or t.size < 2:
        raise ValueError("need at least 2 timestamps")
    if not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0):
        raise ValueError("timestamps must be finite and strictly increasing")
    if x.shape[0] != t.size:
        raise ValueError(f"values have {x.shape[0]} samples, timestamps {t.size}")
    if not np.all(np.isfinite(x)):
        raise ValueError("values must be finite")
    if fs is None:
        fs = float(1.0 / np.median(np.diff(t)))
    if not fs > 0:
        raise ValueError(f"fs must be positive, got {fs}")

    n = int(np.floor((t[-1] - t[0]) * fs + 1e-9)) + 1
    grid = t[0] + np.arange(n) / fs
    flat = x.reshape(t.size, -1)
    out = np.column_stack([np.interp(grid, t, flat[:, j]) for j in range(flat.shape[1])])
    return grid, out.reshape((n, *x.shape[1:])), float(fs)
