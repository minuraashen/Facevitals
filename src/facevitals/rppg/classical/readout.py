"""HR readout candidates (P4-2, D78), reimplemented from the team's main pipeline (``facevitals/hr.py``
geo fusion and ``_viterbi``; ``facevitals/config.py`` method_weights (0.7, 0.3), track_sigma_bpm 3, track_jump
1e-3, 0.5 bpm grid).

``grid_spectrum``: the pipeline's Hann periodogram on a fixed bpm grid, unit sum. ``geo_fuse``: weighted
geometric mean of normalised spectra (a peak must be present in all to win). ``CausalTracker``: forward
Viterbi, output = best path ending now (past and present windows only). ``viterbi_offline``: the
forward-backward version over a whole sequence (descriptive).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from facevitals.signal.spectrum import band_spectrum

__all__ = [
    "JUMP",
    "SIGMA_BPM",
    "WEIGHTS",
    "CausalTracker",
    "bpm_grid",
    "dominance_weight",
    "geo_fuse",
    "grid_spectrum",
    "harmonic_score",
    "viterbi_offline",
    "weighted_median",
]

SIGMA_BPM, JUMP, STEP_BPM = 3.0, 1e-3, 0.5
WEIGHTS = (0.7, 0.3)  # CHROM, POS


def bpm_grid(band_hz: tuple[float, float], step: float = STEP_BPM) -> np.ndarray:
    lo, hi = np.ceil(band_hz[0] * 60 / step) * step, np.floor(band_hz[1] * 60 / step) * step
    return np.arange(lo, hi + step / 2, step)


def grid_spectrum(x: np.ndarray, fs: float, band_hz: tuple[float, float], grid: np.ndarray) -> np.ndarray | None:
    """Pipeline periodogram (``band_spectrum``) interpolated to ``grid`` (bpm), normalised to unit sum."""
    fp = band_spectrum(x, fs, band_hz)
    if fp is None:
        return None
    p = np.interp(grid, fp[0] * 60.0, fp[1])
    s = p.sum()
    return p / s if s > 0 and np.isfinite(s) else None


def geo_fuse(spectra: Sequence[np.ndarray | None], weights: Sequence[float] = WEIGHTS) -> np.ndarray | None:
    """exp(sum w log(q + 1e-3/K)) over the usable spectra (weights renormalised), unit sum."""
    use = [(q, w) for q, w in zip(spectra, weights) if q is not None]
    if not use:
        return None
    if len(use) == 1:
        return use[0][0]
    k = len(use[0][0])
    tot = sum(w for _, w in use)
    acc = sum(w / tot * np.log(q + 1e-3 / k) for q, w in use)
    acc = np.exp(acc - acc.max())
    return acc / acc.sum()


def _transitions(k: int, step: float, sigma_bpm: float, jump: float):
    sig = sigma_bpm / step
    offs = np.arange(-int(4 * sig) - 1, int(4 * sig) + 2)
    logtr = np.log(np.exp(-0.5 * (offs / sig) ** 2) / (np.sqrt(2 * np.pi) * sig) + jump / k)
    return offs, logtr, np.log(jump / k)


def _step(D: np.ndarray, offs, logtr, logjump) -> tuple[np.ndarray, np.ndarray]:
    k = len(D)
    best = np.full(k, D.max() + logjump)
    arg = np.full(k, int(D.argmax()))
    for o, lt in zip(offs, logtr):
        src = np.arange(k) - o
        ok = (src >= 0) & (src < k)
        cand = np.full(k, -np.inf)
        cand[ok] = D[src[ok]] + lt
        upd = cand > best
        best[upd], arg[upd] = cand[upd], src[upd]
    return best, arg


class CausalTracker:
    """Forward Viterbi on a bpm grid; ``update(spectrum)`` returns the end state of the best path so far."""

    def __init__(self, grid: np.ndarray, sigma_bpm: float = SIGMA_BPM, jump: float = JUMP):
        self.grid = grid
        self.offs, self.logtr, self.logjump = _transitions(len(grid), grid[1] - grid[0], sigma_bpm, jump)
        self.D: np.ndarray | None = None

    def reset(self) -> None:
        self.D = None

    def update(self, spectrum: np.ndarray) -> float:
        logE = np.log(spectrum + 1e-12)
        if self.D is None:
            self.D = logE.copy()
        else:
            best, _ = _step(self.D, self.offs, self.logtr, self.logjump)
            self.D = best + logE
            self.D -= self.D.max()  # keep finite; argmax unchanged
        return float(self.grid[int(np.argmax(self.D))])


def viterbi_offline(grid: np.ndarray, spectra: Sequence[np.ndarray], sigma_bpm: float = SIGMA_BPM,
                    jump: float = JUMP) -> np.ndarray:
    """Most likely path over the whole sequence (as the team's ``_viterbi``)."""
    logE = np.log(np.asarray(spectra) + 1e-12)
    offs, logtr, logjump = _transitions(len(grid), grid[1] - grid[0], sigma_bpm, jump)
    D = logE[0].copy()
    back = np.zeros(logE.shape, np.int32)
    for t in range(1, len(logE)):
        best, arg = _step(D, offs, logtr, logjump)
        D = best + logE[t]
        back[t] = arg
    path = np.zeros(len(logE), np.int32)
    path[-1] = int(D.argmax())
    for t in range(len(logE) - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return grid[path]


# ---------------------------------------------------------------------------- P4-3 (D80)

HARMONIC_WEIGHT, DOM_CAP_DB = 1.0, 20.0


def harmonic_score(q: np.ndarray, wide: np.ndarray, fs: float, grid: np.ndarray, hi_w: float,
                   weight: float = HARMONIC_WEIGHT) -> np.ndarray:
    """q x (h2 + 1e-3)^weight, h2 = the wide-band copy's unit-sum periodogram at 2f, mean-normalised over
    the rates whose 2f is below ``hi_w``; neutral (1) above (as the team's ``facevitals/hr.py``)."""
    ok = 2 * grid / 60.0 <= hi_w
    fp = band_spectrum(wide, fs, (0.7, hi_w))
    if fp is None or not ok.any():
        return q
    h2 = np.interp(2 * grid, fp[0] * 60.0, fp[1])
    h2 = h2 / (h2.sum() + 1e-30)
    h2 = h2 / (h2[ok].mean() + 1e-30)
    h2 = np.where(ok, h2, 1.0)
    s = q * (h2 + 1e-3) ** weight
    return s / s.sum()


def dominance_weight(d_db: float, cap_db: float = DOM_CAP_DB) -> float:
    d = 0.0 if d_db is None or np.isnan(d_db) else min(float(d_db), cap_db)
    return float(10 ** (d / 10))


def weighted_median(values: Sequence[float | None], weights: Sequence[float]) -> float:
    """Smallest value whose cumulative weight reaches half the total; None values ignored; NaN if empty."""
    vw = [(v, w) for v, w in zip(values, weights) if v is not None and np.isfinite(v)]
    if not vw:
        return float("nan")
    vw.sort(key=lambda t: t[0])
    v, w = np.array([t[0] for t in vw]), np.array([t[1] for t in vw])
    c = np.cumsum(w)
    return float(v[np.searchsorted(c, 0.5 * c[-1])])
