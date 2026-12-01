"""POS: Plane-Orthogonal-to-Skin (Wang, den Brinker, Stuijk & de Haan, IEEE TBME 2017,
Algorithm 1; local: wang2017.pdf).

For every window of ``l`` samples ending at each frame (sliding by 1, as in the paper):
temporal normalization ``Cn = C / mean(C)``; projection ``S = P . Cn`` with
``P = [[0, 1, -1], [-2, 1, 1]]``; alpha-tuning ``h = S1 + (std(S1) / std(S2)) * S2``;
overlap-add ``H += h - mean(h)``. The paper uses ``l = 32`` at 20 fps (1.6 s) and no band-pass;
our common extraction step band-passes afterwards.

Guards (ours): windows with a non-positive channel mean are skipped; if ``std(S2)`` is ~0
the ratio is not computed and ``h = S1``. Constant input therefore gives an all-zero output.
"""

from __future__ import annotations

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from facevitals.rppg.classical._common import MIN_MEAN, MIN_STD, check_rgb, window_length

__all__ = ["POS_PROJECTION", "pos"]

POS_PROJECTION = np.array([[0.0, 1.0, -1.0], [-2.0, 1.0, 1.0]])


def pos(rgb: np.ndarray, fs: float, window_s: float = 1.6) -> np.ndarray:
    """POS pulse signal (T,). Returns zeros if the input is shorter than one window."""
    c = check_rgb(rgb)
    n = c.shape[0]
    length = window_length(window_s, fs)
    out = np.zeros(n)
    if n < length:
        return out

    windows = sliding_window_view(c, length, axis=0)  # (W, 3, l)
    means = windows.mean(axis=2, keepdims=True)  # (W, 3, 1)
    usable = np.all(means[:, :, 0] > MIN_MEAN, axis=1)  # (W,)
    cn = np.divide(windows, means, out=np.zeros_like(windows), where=means > MIN_MEAN)
    s = np.einsum("pc,wcl->wpl", POS_PROJECTION, cn)  # (W, 2, l)
    s1, s2 = s[:, 0, :], s[:, 1, :]
    sd1, sd2 = s1.std(axis=1), s2.std(axis=1)
    alpha = np.divide(sd1, sd2, out=np.zeros_like(sd1), where=sd2 > MIN_STD)
    h = s1 + alpha[:, None] * s2
    h = h - h.mean(axis=1, keepdims=True)
    h[~usable] = 0.0

    n_windows = h.shape[0]
    for j in range(length):  # overlap-add: window w covers samples w .. w + l - 1
        out[j : j + n_windows] += h[:, j]
    return out
