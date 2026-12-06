"""OMIT (Casado 2022), LGI (Pilz 2018), PBV (de Haan & van Gastel 2014) pulse projections.

Written from the published algorithms (checked against the rPPG-Toolbox formulation): each acts on a window of
mean RGB, C [3,L]; sliding windows are combined by overlap-add like POS/CHROM. Input rgb is [T,3] RGB order."""
from __future__ import annotations

import numpy as np


def _omit(C: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(C)                       # C: 3 x L
    S = Q[:, 0:1]
    P = np.eye(3) - S @ S.T
    return (P @ C)[1]


def _lgi(C: np.ndarray) -> np.ndarray:
    U, _, _ = np.linalg.svd(C, full_matrices=False)
    S = U[:, 0:1]
    P = np.eye(3) - S @ S.T
    return (P @ C)[1]


def _pbv(C: np.ndarray) -> np.ndarray:
    Cn = C / (C.mean(1, keepdims=True) + 1e-9) - 1.0 + 1.0           # temporally normalised, as in the reference code
    sd = Cn.std(1)
    pbv = sd / (np.sqrt((sd ** 2).sum()) + 1e-12)
    Q = Cn @ Cn.T + 1e-9 * np.eye(3)
    W = np.linalg.solve(Q, pbv)
    return (Cn.T @ W) / (pbv @ W + 1e-12)


METHODS = {"omit": _omit, "lgi": _lgi, "pbv": _pbv}


def windowed(rgb: np.ndarray, fs: float, method: str, win_s: float = 1.6) -> np.ndarray:
    """Overlap-add of the per-window projections (each normalised to zero mean, unit std)."""
    fn = METHODS[method]
    T = len(rgb)
    L = max(int(round(win_s * fs)), 8)
    out, cnt = np.zeros(T), np.zeros(T)
    if T < L:
        return np.zeros(T)
    for s in range(0, T - L + 1):
        C = rgb[s:s + L].T.astype(np.float64)
        h = fn(C)
        h = (h - h.mean()) / (h.std() + 1e-9)
        out[s:s + L] += h
        cnt[s:s + L] += 1
    out /= np.maximum(cnt, 1)
    return out - out.mean()
