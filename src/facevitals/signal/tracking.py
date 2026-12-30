
"""Window spectrum and heart-rate tracking, shared by F1+ and HR v3 (moved out of HR v3 unchanged)."""

from __future__ import annotations

import numpy as np

__all__ = ["viterbi", "window_spectrum"]


def window_spectrum(x: np.ndarray, fs: float, grid: np.ndarray) -> np.ndarray:
    """Hann-windowed periodogram, zero-padded, interpolated onto the bpm grid, unit mass on the grid."""
    n = len(x)
    nfft = int(2 ** np.ceil(np.log2(max(n, 60.0 * fs / 0.5))))
    X = np.fft.rfft((x - x.mean()) * np.hanning(n), nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / fs) * 60.0
    p = np.interp(grid, f, np.abs(X) ** 2)
    return p / (p.sum() + 1e-30)


def viterbi(grid: np.ndarray, logE: np.ndarray, sigma_bpm: float, jump: float) -> np.ndarray:
    T, K = logE.shape
    step = grid[1] - grid[0]
    sig = sigma_bpm / step
    offs = np.arange(-int(4 * sig) - 1, int(4 * sig) + 2)
    logtr = np.log(np.exp(-0.5 * (offs / sig) ** 2) / (np.sqrt(2 * np.pi) * sig) + jump / K)
    logjump = np.log(jump / K)
    D = logE[0].copy()
    back = np.zeros((T, K), np.int32)
    for t in range(1, T):
        best = np.full(K, D.max() + logjump)            # a jump from the best state anywhere
        arg = np.full(K, int(D.argmax()))
        for o, lt in zip(offs, logtr):
            src = np.arange(K) - o
            ok = (src >= 0) & (src < K)
            cand = np.full(K, -np.inf)
            cand[ok] = D[src[ok]] + lt
            upd = cand > best
            best[upd], arg[upd] = cand[upd], src[upd]
        D = best + logE[t]
        back[t] = arg
    path = np.zeros(T, np.int32)
    path[-1] = int(D.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return grid[path]
