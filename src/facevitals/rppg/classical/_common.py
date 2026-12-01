"""Input checks shared by classical rPPG methods."""

from __future__ import annotations

import numpy as np

#: Channel means at or below this are treated as unusable (black/invalid) in a window.
MIN_MEAN = 1e-6
#: Standard deviations at or below this are treated as zero (guarded ratios).
MIN_STD = 1e-12


def check_rgb(rgb: np.ndarray) -> np.ndarray:
    """Return ``rgb`` as float64 T x 3 (R, G, B) after validation. Raw values are not modified."""
    arr = np.asarray(rgb, dtype=np.float64)
    if arr.ndim != 2 or arr.shape[1] != 3:
        raise ValueError(f"expected T x 3 RGB samples, got shape {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise ValueError("RGB samples must be finite")
    return arr


def window_length(window_s: float, fs: float) -> int:
    """Samples per method window (at least 2)."""
    if not window_s > 0 or not fs > 0:
        raise ValueError("window_s and fs must be positive")
    return max(2, int(np.ceil(window_s * fs - 1e-9)))
