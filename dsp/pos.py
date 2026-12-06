"""POS (Wang et al. 2017) plane-orthogonal-to-skin projection: offline and true causal streaming.

Per window of l = ceil(win_s*fs) samples (~1.6 s), with C the RGB trace:
    Cn = C / mean_window(C)                       (temporal normalisation)
    S1 = G - B,  S2 = G + B - 2R
    alpha = std(S1) / (std(S2) + eps),  h = S1 + alpha*S2,  h <- h - mean(h)

Offline (acausal, ``causal=False``): the classic overlap-add of all step-1 windows (reuses
``facevitals.dsp.pos``).

Causal (``causal=True`` and ``POSStream``): the output at time t is the LAST sample of the
mean-removed h of the single window ending at t, i.e. y[t] = h_{[t-l+1..t]}[l-1]. It depends only on
samples <= t (zero algorithmic look-ahead). Group delay is zero but the first l-1 outputs are 0
(warm-up: the window is not yet full); there is no overlap-add averaging, so it is noisier than the
offline version. ``pos_offline(..., causal=True)`` is bit-identical to the streaming class.
"""
from __future__ import annotations

from typing import Callable

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from facevitals.dsp import pos as _pos_ola

EPS = 1e-12


def _pos_h(win: np.ndarray) -> np.ndarray:
    """win [..., l, 3] raw RGB -> mean-removed POS signal [..., l]."""
    cn = win / (win.mean(axis=-2, keepdims=True) + EPS)
    r, g, b = cn[..., 0], cn[..., 1], cn[..., 2]
    s1 = g - b
    s2 = g + b - 2.0 * r
    h = s1 + (s1.std(axis=-1, keepdims=True) / (s2.std(axis=-1, keepdims=True) + EPS)) * s2
    return h - h.mean(axis=-1, keepdims=True)


def causal_projection(rgb: np.ndarray, l: int, h_fn: Callable[[np.ndarray], np.ndarray]) -> np.ndarray:
    """Newest-window-sample output of a per-window projection, vectorised. y[t<l-1] = 0."""
    rgb = np.asarray(rgb, dtype=np.float64)
    n = len(rgb)
    out = np.zeros(n)
    if n >= l:
        w = sliding_window_view(rgb, l, axis=0).transpose(0, 2, 1)   # (M, l, 3)
        out[l - 1:] = h_fn(w)[:, -1]
    return out


class WindowStream:
    """Sample-in / sample-out causal sliding-window projector (base of POSStream / CHROMStream)."""

    _h_fn: Callable[[np.ndarray], np.ndarray]

    def __init__(self, fs: float, win_s: float = 1.6):
        self.fs, self.win_s = float(fs), float(win_s)
        self.l = max(4, int(np.ceil(win_s * fs)))
        self.reset()

    def reset(self) -> None:
        self._buf = np.zeros((self.l, 3))
        self._n = 0

    def push(self, rgb_sample: np.ndarray) -> float:
        self._buf[:-1] = self._buf[1:]
        self._buf[-1] = np.asarray(rgb_sample, dtype=np.float64)
        self._n += 1
        if self._n < self.l:
            return 0.0
        return float(type(self)._h_fn(self._buf[None])[0, -1])


class POSStream(WindowStream):
    """Causal POS. ``push`` returns one float per input sample; see module docstring for latency."""
    _h_fn = staticmethod(_pos_h)


def pos_offline(rgb: np.ndarray, fs: float, win_s: float = 1.6, causal: bool = False) -> np.ndarray:
    """rgb [T,3] -> bvp [T]. causal=False: acausal overlap-add POS; causal=True: matches POSStream."""
    rgb = np.asarray(rgb, dtype=np.float64)
    if causal:
        return causal_projection(rgb, max(4, int(np.ceil(win_s * fs))), _pos_h)
    return _pos_ola(rgb, fs, win_s)
