"""Discrete Bayesian frequency tracker over a bpm grid.

    predict:  prior(f) = (1-floor) * (G_sigma * posterior_{t-1})(f) + floor/n          (convolution)
    update:   posterior(f) ∝ prior(f) * L(f)^q
with G a Gaussian random-walk kernel of std sigma_bpm*sqrt(dt) (3 bpm per 1 s step by default) and
a small uniform floor so the tracker can re-lock after corruption.

Observation likelihood from a fused spectrum P (HEURISTIC, not a calibrated density):
    S(f) = P(f) + lam * P(2f)                       harmonic credit
    L(f) = (n*S(f) + eps)^kappa * exp(-gamma * max(0, P(f/2) - P(f)) / (P(f/2) + P(f) + eps))
the last factor mildly penalises a candidate whose subharmonic f/2 is the stronger peak (octave
error suppression). Quality q in [0,1] flattens the likelihood (L^q): at q=0 the posterior follows
the motion model only and the confidence decays (the posterior diffuses) instead of hallucinating.
Confidence = posterior mass within +-3 bpm of the estimate, times exp(-t_low/tau_low) where t_low is
the continuous time spent with q < q_low.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d


class BayesianHarmonicTracker:
    def __init__(self, grid: np.ndarray | None = None, sigma_bpm: float = 3.0, floor: float = 0.02,
                 kappa: float = 1.0, eps: float = 1e-3, harmonic_credit: float = 0.5,
                 subharmonic_penalty: float = 1.0, conf_halfwidth_bpm: float = 3.0,
                 q_low: float = 0.3, tau_low_s: float = 15.0):
        self.grid = np.arange(40.0, 180.0 + 1e-9, 0.5) if grid is None else np.asarray(grid, dtype=np.float64)
        self.step = float(self.grid[1] - self.grid[0])
        self.n = len(self.grid)
        self.sigma_bpm, self.floor = sigma_bpm, floor
        self.kappa, self.eps = kappa, eps
        self.lam, self.gamma = harmonic_credit, subharmonic_penalty
        self.conf_hw, self.q_low, self.tau_low = conf_halfwidth_bpm, q_low, tau_low_s
        self.reset()

    def reset(self) -> None:
        self.post = np.full(self.n, 1.0 / self.n)
        self._low_t = 0.0

    def _at(self, P: np.ndarray, f: np.ndarray) -> np.ndarray:
        return np.interp(f, self.grid, P, left=0.0, right=0.0)

    def likelihood(self, P: np.ndarray) -> np.ndarray:
        P = np.asarray(P, dtype=np.float64)
        P = P / (P.sum() + 1e-30)
        S = P + self.lam * self._at(P, 2 * self.grid)
        sub = self._at(P, self.grid / 2)
        pen = np.exp(-self.gamma * np.maximum(0.0, sub - P) / (sub + P + 1e-30))
        return (self.n * S + self.eps) ** self.kappa * pen

    def _estimate(self) -> float:
        i = int(np.argmax(self.post))
        if 0 < i < self.n - 1:
            a, b, c = self.post[i - 1], self.post[i], self.post[i + 1]
            den = a - 2 * b + c
            off = 0.0 if den >= 0 else float(np.clip(0.5 * (a - c) / den, -0.5, 0.5))
        else:
            off = 0.0
        return float(self.grid[i] + off * self.step)

    def update(self, spectrum: np.ndarray, quality: float = 1.0, dt: float = 1.0) -> tuple[float, float]:
        sig = self.sigma_bpm * np.sqrt(max(dt, 1e-6)) / self.step
        pred = gaussian_filter1d(self.post, sig, mode="constant")
        pred /= pred.sum() + 1e-300
        prior = (1 - self.floor) * pred + self.floor / self.n
        q = float(np.clip(quality, 0.0, 1.0))
        logp = np.log(prior) + q * np.log(self.likelihood(spectrum) + 1e-300)
        post = np.exp(logp - logp.max())
        self.post = post / post.sum()
        self._low_t = self._low_t + dt if q < self.q_low else 0.0
        hr = self._estimate()
        conf = float(self.post[np.abs(self.grid - hr) <= self.conf_hw].sum())
        return hr, float(np.clip(conf, 0, 1) * np.exp(-self._low_t / self.tau_low))

    def run(self, spectra: np.ndarray, qualities: np.ndarray | None = None, dt: float = 1.0):
        """spectra [T,bins], qualities [T] -> (hr[T], conf[T]); resets first."""
        self.reset()
        T = len(spectra)
        qualities = np.ones(T) if qualities is None else qualities
        hr, cf = np.empty(T), np.empty(T)
        for t in range(T):
            hr[t], cf[t] = self.update(spectra[t], qualities[t], dt)
        return hr, cf
