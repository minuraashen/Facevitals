"""Reliability-adaptive neural + classical spectral fusion and Bayesian harmonic HR tracking (inference only).

No reference HR is used anywhere in this module: quality scores and fusion weights come from the spectra,
motion and agreement alone. Hyper-parameters are selected on the validation split by evaluate.py.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from dsp.bayesian_tracker import BayesianHarmonicTracker
from dsp.spectral_fusion import (fuse_spectra, neural_classical_agreement, quality_score, spectral_features)


@dataclass
class HybridConfig:
    beta: float = 4.0              # softmax sharpness of the fusion weights
    tracker_sigma_bpm: float = 3.0
    tracker_kappa: float = 1.0
    aggregator: str = "median"     # clip estimate from the tracked HR: median | mean | last
    skip_first: int = 0            # tracked windows ignored at the start (tracker burn-in)
    use_classical: bool = True


def resample_spec(P: np.ndarray, g_from: np.ndarray, g_to: np.ndarray) -> np.ndarray:
    out = np.stack([np.interp(g_to, g_from, p) for p in np.atleast_2d(P)])
    out = np.clip(out, 0, None)
    return out / np.maximum(out.sum(1, keepdims=True), 1e-12)


def peak_hr(P: np.ndarray, grid: np.ndarray) -> float:
    k = int(np.argmax(P))
    if 0 < k < len(P) - 1:
        a, b, c = P[k - 1], P[k], P[k + 1]
        den = a - 2 * b + c
        if abs(den) > 1e-12:
            return float(grid[k] + 0.5 * (a - c) / den * (grid[1] - grid[0]))
    return float(grid[k])


def aggregate(spectra: np.ndarray, weights: np.ndarray, grid: np.ndarray) -> float:
    if len(spectra) == 0:
        return float("nan")
    w = np.asarray(weights, float)
    w = w / max(w.sum(), 1e-12)
    return peak_hr((w[:, None] * spectra).sum(0), grid)


def align(neural_end: np.ndarray, classical_end: np.ndarray, tol: float = 1.0) -> np.ndarray:
    """For every classical window the index of the nearest neural window (-1 if farther than tol seconds)."""
    if len(neural_end) == 0:
        return np.full(len(classical_end), -1)
    d = np.abs(classical_end[:, None] - neural_end[None, :])
    j = d.argmin(1)
    return np.where(d[np.arange(len(j)), j] <= tol, j, -1)


def hybrid_recording(Pn: np.ndarray, g_n: np.ndarray, n_end: np.ndarray, q_gate: np.ndarray, speed: np.ndarray,
                     classical: dict | None, cfg: HybridConfig, t0: float = 0.0) -> dict:
    """Returns clip-level estimates for the neural, classical, fused (no tracker) and fused+tracked variants,
    plus per-window traces (fusion weight, qualities, tracked HR, confidence) for plotting."""
    use_c = cfg.use_classical and classical is not None and len(classical.get("spectra", [])) > 0
    if not use_c:
        grid = g_n
        Pn_g = Pn / np.maximum(Pn.sum(1, keepdims=True), 1e-12)
        qn = np.array([quality_score({**spectral_features(p, grid), "motion": s}) for p, s in zip(Pn_g, speed)])
        w_n = qn * q_gate
        hr_n = aggregate(Pn_g, w_n, grid)
        trk = BayesianHarmonicTracker(grid=grid, sigma_bpm=cfg.tracker_sigma_bpm, kappa=cfg.tracker_kappa)
        hr_t, conf = trk.run(Pn_g, np.clip(qn * q_gate, 1e-3, 1.0))
        return dict(neural=hr_n, classical=float("nan"), fused=hr_n, tracked=_clip(hr_t, cfg), conf=float(np.mean(conf)),
                    trace=dict(t=n_end, w=np.ones(len(n_end)), q_n=qn, q_c=np.zeros(len(n_end)), hr=hr_t, conf=conf),
                    classical_ok=False)
    g_c = classical["grid"]
    c_end = classical["t"] - t0
    idx = align(n_end, c_end)
    keep = idx >= 0
    Pc = classical["spectra"][keep]
    qc = classical["quality"][keep]
    ii = idx[keep]
    Pn_g = resample_spec(Pn[ii], g_n, g_c)
    qn = np.empty(len(ii))
    for k in range(len(ii)):
        f = spectral_features(Pn_g[k], g_c)
        agree = neural_classical_agreement(Pn_g[k], Pc[k])
        qn[k] = quality_score({**f, "motion": speed[ii[k]], "agreement": agree, "coverage": q_gate[ii[k]]})
    W = np.empty(len(ii)); Pf = np.empty_like(Pn_g)
    for k in range(len(ii)):
        Pf[k], W[k] = fuse_spectra(Pn_g[k], Pc[k], qn[k], qc[k], cfg.beta)
    qf = W * qn + (1 - W) * qc
    trk = BayesianHarmonicTracker(grid=g_c, sigma_bpm=cfg.tracker_sigma_bpm, kappa=cfg.tracker_kappa)
    hr_t, conf = trk.run(Pf, np.clip(qf, 1e-3, 1.0))
    return dict(neural=aggregate(Pn_g, qn * q_gate[ii], g_c), classical=aggregate(Pc, qc, g_c),
                fused=aggregate(Pf, qf, g_c), tracked=_clip(hr_t, cfg), conf=float(np.mean(conf)),
                trace=dict(t=n_end[ii], w=W, q_n=qn, q_c=qc, hr=hr_t, conf=conf, P_n=Pn_g, P_c=Pc, P_f=Pf, grid=g_c),
                classical_ok=True)


def _clip(hr_t: np.ndarray, cfg: HybridConfig) -> float:
    h = np.asarray(hr_t)[cfg.skip_first:]
    if len(h) == 0:
        return float("nan")
    return float(np.median(h) if cfg.aggregator == "median" else (h[-1] if cfg.aggregator == "last" else h.mean()))
