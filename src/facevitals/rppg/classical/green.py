"""GREEN rPPG (Verkruysse, Svaasand & Nelson, Opt. Express 2008; local: nihms102601.pdf).

The green channel carries the strongest plethysmographic signal. Here: temporal normalization
(divide by the window mean, subtract 1). Band-pass is applied afterwards by the common
extraction step, as for every method.
"""

from __future__ import annotations

import numpy as np

from facevitals.rppg.classical._common import MIN_MEAN, check_rgb

__all__ = ["green"]


def green(rgb: np.ndarray, fs: float | None = None) -> np.ndarray:
    """Normalized green-channel signal (T,). ``fs`` is unused; kept for a uniform signature."""
    g = check_rgb(rgb)[:, 1]
    mean = g.mean()
    if not mean > MIN_MEAN:
        return np.zeros_like(g)
    return g / mean - 1.0
