"""Spectral-domain quality features and fusion (waveforms are never averaged).

All spectra are non-negative, sum to 1 on a bpm grid. Feature convention for ``quality_score``:
every feature is in [0,1]; "good" features (higher = better) are concentration, harmonic, agreement,
coverage, neural_classical; "bad" ones (higher = worse) are entropy and motion. No reference HR is
used anywhere. Feature->quality maps and weights are heuristic, not fitted.
"""
from __future__ import annotations

import numpy as np

EPS = 1e-30


def normalized_spectrum(bvp_window: np.ndarray, fs: float, grid_bpm: np.ndarray,
                        method: str = "dft") -> np.ndarray:
    """Hann-windowed power spectrum on the bpm grid, sum 1. bvp_window [n] or [K,n] -> [bins] / [K,bins].
    method 'dft': exact DFT evaluated at the grid frequencies, P(f) = |sum_n x_n w_n e^{-2 pi i f n/fs}|^2
    (a Goertzel bank, no zero-padding interpolation); 'fft': zero-padded FFT interpolated to the grid."""
    x = np.asarray(bvp_window, dtype=np.float64)
    n = x.shape[-1]
    xw = (x - x.mean(axis=-1, keepdims=True)) * np.hanning(n)
    grid = np.asarray(grid_bpm, dtype=np.float64)
    if method == "fft":
        nfft = int(2 ** np.ceil(np.log2(max(n, 120.0 * fs))))
        P = np.abs(np.fft.rfft(xw, nfft, axis=-1)) ** 2
        f = np.fft.rfftfreq(nfft, 1.0 / fs) * 60.0
        P = np.apply_along_axis(lambda r: np.interp(grid, f, r), -1, P)
    elif method == "dft":
        E = np.exp(-2j * np.pi * np.outer(np.arange(n) / fs, grid / 60.0))   # [n, bins]
        P = np.abs(xw @ E) ** 2
    else:
        raise ValueError(method)
    return P / (P.sum(axis=-1, keepdims=True) + EPS)


def spectral_entropy(P: np.ndarray) -> float:
    """Shannon entropy of P normalised by log(bins): 0 = single line, 1 = flat."""
    p = np.asarray(P, dtype=np.float64)
    p = p / (p.sum() + EPS)
    return float(-(p * np.log(p + EPS)).sum() / np.log(len(p)))


def peak_concentration(P: np.ndarray, half_width_bpm: float, grid: np.ndarray) -> float:
    """Fraction of the spectral power within +-half_width_bpm of the global peak."""
    p = np.asarray(P, dtype=np.float64)
    pk = grid[int(np.argmax(p))]
    return float(p[np.abs(grid - pk) <= half_width_bpm].sum() / (p.sum() + EPS))


def harmonic_consistency(P: np.ndarray, grid: np.ndarray, tol_bpm: float = 3.0, r0: float = 0.1) -> float:
    """Credit in [0,1] for a second harmonic at 2*f0 (f0 = peak): r = max P(2f0+-tol) / P(f0),
    credit = 1 - exp(-r/r0). If 2*f0 is off the grid the evidence is neutral (0.5)."""
    p = np.asarray(P, dtype=np.float64)
    i0 = int(np.argmax(p))
    f2 = 2.0 * grid[i0]
    if f2 + tol_bpm > grid[-1]:
        return 0.5
    m = np.abs(grid - f2) <= tol_bpm
    return float(1.0 - np.exp(-(p[m].max() / (p[i0] + EPS)) / r0))


def motion_contamination(motion: np.ndarray, fs: float, scale: float = 1.0) -> float:
    """Head-motion contamination in [0,1) from a window of motion features [n,4] (cx, cy, scale, roll).
    m = rms speed combining translation and scale change in face-sizes/s and roll in rad/s;
    contamination = 1 - exp(-m/scale). `scale` (default 1.0 per s) is a heuristic."""
    m = np.asarray(motion, dtype=np.float64)
    if len(m) < 2:
        return 0.0
    d = np.diff(m, axis=0) * fs
    sc = np.nanmean(m[:, 2]) + EPS
    tr = np.nanmean(d[:, 0] ** 2 + d[:, 1] ** 2) / sc ** 2
    zm = np.nanmean(d[:, 2] ** 2) / sc ** 2
    ro = np.nanmean(d[:, 3] ** 2)
    v = np.sqrt(np.nansum([tr, zm, ro]))
    return float(1.0 - np.exp(-v / scale))


def region_agreement(spectra: list | np.ndarray, grid: np.ndarray, tol_bpm: float = 5.0,
                     method: str = "peaks") -> float:
    """'peaks': fraction of regions whose spectral peak lies within tol_bpm of the median peak;
    'corr': mean pairwise Pearson correlation of the spectra, clipped to [0,1]. One region -> 0.5."""
    S = np.atleast_2d(np.asarray(spectra, dtype=np.float64))
    if len(S) < 2:
        return 0.5
    if method == "peaks":
        pk = grid[np.argmax(S, axis=1)]
        return float(np.mean(np.abs(pk - np.median(pk)) <= tol_bpm))
    c = np.corrcoef(S)
    return float(np.clip(c[np.triu_indices(len(S), 1)].mean(), 0.0, 1.0))


def neural_classical_agreement(P_n: np.ndarray, P_c: np.ndarray) -> float:
    """Bhattacharyya coefficient sum sqrt(P_n P_c) of the two normalised spectra: 1 identical, 0 disjoint."""
    a = np.asarray(P_n, dtype=np.float64)
    b = np.asarray(P_c, dtype=np.float64)
    a, b = a / (a.sum() + EPS), b / (b.sum() + EPS)
    return float(np.clip(np.sqrt(a * b).sum(), 0.0, 1.0))


def spectral_features(P: np.ndarray, grid: np.ndarray, half_width_bpm: float = 6.0) -> dict:
    """concentration (chance-corrected, saturating at 0.7), entropy and harmonic features of one spectrum."""
    c = peak_concentration(P, half_width_bpm, grid)
    chance = min(1.0, (2 * half_width_bpm + (grid[1] - grid[0])) / (grid[-1] - grid[0] + (grid[1] - grid[0])))
    return {"concentration": float(np.clip((c - chance) / (0.7 - chance), 0, 1)),
            "entropy": spectral_entropy(P), "harmonic": harmonic_consistency(P, grid)}


GOOD = ("concentration", "harmonic", "agreement", "coverage", "neural_classical")
BAD = ("entropy", "motion")
DEFAULT_WEIGHTS = {"concentration": 2.0, "entropy": 1.0, "harmonic": 0.5, "motion": 1.0,
                   "agreement": 1.0, "coverage": 1.0, "neural_classical": 1.0}


def quality_score(features: dict, weights: dict | None = None, gain: float = 6.0) -> float:
    """q = sigmoid(gain * sum_k w_k (g_k - 0.5) / sum_k w_k), g_k = x_k (good) or 1 - x_k (bad),
    over the features present (unknown keys ignored). q in (0,1); all-neutral features give 0.5."""
    w = dict(DEFAULT_WEIGHTS)
    if weights:
        w.update(weights)
    num = den = 0.0
    for k, v in features.items():
        if k not in w or v is None or not np.isfinite(v):
            continue
        g = float(np.clip(v, 0, 1))
        g = g if k in GOOD else 1.0 - g
        num += w[k] * (g - 0.5)
        den += w[k]
    if den <= 0:
        return 0.5
    return float(1.0 / (1.0 + np.exp(-gain * num / den)))


def fuse_spectra(P_n: np.ndarray, P_c: np.ndarray, q_n, q_c, beta: float = 4.0):
    """w = exp(beta q_n)/(exp(beta q_n)+exp(beta q_c)) (= sigmoid(beta (q_n-q_c))), P = w P_n + (1-w) P_c.
    P_*: [bins] or [T,bins]; q_*: scalar or [T]. Returns (P_fused, w)."""
    Pn, Pc = np.asarray(P_n, dtype=np.float64), np.asarray(P_c, dtype=np.float64)
    d = beta * (np.asarray(q_n, dtype=np.float64) - np.asarray(q_c, dtype=np.float64))
    w = 1.0 / (1.0 + np.exp(-d))
    wb = w[..., None] if Pn.ndim > 1 else w
    return wb * Pn + (1.0 - wb) * Pc, w
