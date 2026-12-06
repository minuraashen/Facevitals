"""CHROM (de Haan & Jeanne 2013) chrominance projection, offline and causal streaming, plus GREEN.

Per window: Cn = C/mean(C); X = 3R - 2G; Y = 1.5R + G - 1.5B; alpha = std(X)/std(Y); S = X - alpha*Y.
The causal / streaming form omits the in-window band-pass of the original paper (the caller applies
a causal band-pass afterwards) and outputs the newest-window last sample of the mean-removed S, so
y[t] depends only on samples <= t; first l-1 outputs are 0 (warm-up). ``chrom_offline(causal=True)``
equals ``CHROMStream`` exactly; ``causal=False`` reuses the acausal Hann overlap-add of
``facevitals.dsp.chrom`` (with in-window zero-phase filtering).
"""
from __future__ import annotations

import numpy as np

from facevitals.dsp import chrom as _chrom_ola
from dsp.pos import EPS, WindowStream, causal_projection


def _chrom_h(win: np.ndarray) -> np.ndarray:
    """win [..., l, 3] raw RGB -> mean-removed CHROM signal [..., l]."""
    cn = win / (win.mean(axis=-2, keepdims=True) + EPS)
    r, g, b = cn[..., 0], cn[..., 1], cn[..., 2]
    x = 3.0 * r - 2.0 * g
    y = 1.5 * r + g - 1.5 * b
    s = x - (x.std(axis=-1, keepdims=True) / (y.std(axis=-1, keepdims=True) + EPS)) * y
    return s - s.mean(axis=-1, keepdims=True)


class CHROMStream(WindowStream):
    """Causal CHROM; one float out per RGB sample in."""
    _h_fn = staticmethod(_chrom_h)


def chrom_offline(rgb: np.ndarray, fs: float, win_s: float = 1.6, causal: bool = False) -> np.ndarray:
    rgb = np.asarray(rgb, dtype=np.float64)
    if causal:
        return causal_projection(rgb, max(4, int(np.ceil(win_s * fs))), _chrom_h)
    return _chrom_ola(rgb, fs, win_s)


def green_offline(rgb: np.ndarray, fs: float) -> np.ndarray:
    """Plain green channel, normalised to relative change g/mean(g) - 1 (rgb [T,3] -> [T])."""
    g = np.asarray(rgb, dtype=np.float64)[:, 1]
    return g / (g.mean() + EPS) - 1.0
