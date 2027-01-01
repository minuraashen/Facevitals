"""Small MLP for F1+: which heart rate explains both spectra of a window best?

Tested in place of the fixed 0.7 / 0.3 mix of F1+ v1.0 and not kept (D110, D111); now used by ``checker.py`` (D112).
For every possible heart rate the same small network looks
at the CHROM and the POS spectrum around that rate, and at half and double of it, and gives a score. The scores of one
window become a curve over heart rate that sums to 1, and the tracking of F1+ follows it unchanged.
Plain NumPy: PyTorch is only needed for training (``benchmarks/mcd_mlp.py``).
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import maximum_filter1d

from facevitals.methods.f1_plus.core import FLOOR, GRID

__all__ = ["INDEX", "inputs", "posterior", "wide"]

OFFSETS = (-20, -16, -12, -9, -6, -4, -2, 0, 2, 4, 6, 9, 12, 16, 20)  # bpm around the rate that is scored
NEAR = 3.0  # bpm; at half and double the rate, the highest value this near is used
K, STEP = GRID.size, float(GRID[1] - GRID[0])


def _index() -> np.ndarray:
    """For every rate, the places of its inputs in a row of ``wide``; the last place means outside 42-180 bpm."""
    def place(bpm: np.ndarray, start: int) -> np.ndarray:
        i = np.rint((bpm - GRID[0]) / STEP).astype(int)
        return np.where((i >= 0) & (i < K), start + i, 2 * K)

    return np.stack([*(place(GRID + o, 0) for o in OFFSETS), place(GRID / 2, K), place(GRID * 2, K)], axis=1)


INDEX = _index()


def wide(s: np.ndarray) -> np.ndarray:
    """(windows, 2, 277) unit-sum CHROM and POS spectra -> scaled log spectrum, its local maxima, and 'no power'."""
    x = np.log(s + FLOOR / K)
    top = x.max(-1, keepdims=True)
    near = maximum_filter1d(x, size=2 * round(NEAR / STEP) + 1, axis=-1, mode="nearest")
    return np.concatenate([x - top, near - top, np.log(FLOOR / K) - top], axis=-1) / 3 + 1


def inputs(s: np.ndarray, bpm: bool) -> np.ndarray:
    """(windows, 277 rates, 34 or 35 inputs); ``bpm``: also tell the network which rate it is scoring."""
    x = np.moveaxis(wide(s)[:, :, INDEX], 1, 2).reshape(len(s), K, -1)
    return np.concatenate([x, np.broadcast_to(((GRID - 100) / 40)[None, :, None], (len(s), K, 1))], -1) if bpm else x


def posterior(s: np.ndarray, layers: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """(windows, 277): share of every heart rate, each row sums to 1. ``layers``: (weights, bias) from input to score."""
    x = inputs(s, bpm=layers[0][0].shape[0] == 2 * INDEX.shape[1] + 1)
    for k, (w, b) in enumerate(layers):
        x = x @ w + b
        if k < len(layers) - 1:
            x = np.maximum(x, 0)
    z = x[..., 0]
    p = np.exp(z - z.max(-1, keepdims=True))
    return p / p.sum(-1, keepdims=True)
