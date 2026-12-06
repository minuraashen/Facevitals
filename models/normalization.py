"""Causal noise-aware adaptive temporal normalisation (Poisson-Gaussian noise floor).

Per pixel and channel, x in [0,1] linear intensity:
    mu_t  = mu_{t-1} + (1-alpha) * clip(x_t - mu_{t-1}, +-c*s_{t-1})      robust illumination tracker
    r_t   = x_t - mu_t
    v_t   = beta*v_{t-1} + (1-beta) * clip(r_t, +-c*s_{t-1})^2               robust residual variance
    nv_t  = a*mu_t + b                                                     Poisson-Gaussian sensor variance
    out_t = r_t / sqrt(max(v_t, kappa*nv_t) + eps)
with s = sqrt(max(v, kappa*nv)+eps). Clipping bounds the influence of outlier frames and sudden
illumination steps on mu and v (a step still re-converges geometrically). The same recursion is used in
sequence mode and in frame-by-frame streaming, so training and deployment see identical statistics.
This is an input-dependent nonlinear recursion; it cannot be folded into a static convolution.
"""
from __future__ import annotations

import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def _inv_softplus(y: float) -> float:
    return math.log(math.expm1(y))


class NoiseAwareTN(nn.Module):
    def __init__(self, a: float = 1e-4, b: float = 1e-6, kappa: float = 1.0, tau_mu_s: float = 1.5,
                 tau_var_s: float = 3.0, fs: float = 20.0, clip_c: float = 4.0, eps: float = 1e-8,
                 learnable_noise: bool = True):
        super().__init__()
        self.eps, self.clip_c = eps, clip_c
        # positivity through softplus; coefficients are initialised from data estimates (see estimate_noise_coeffs)
        mk = lambda v: nn.Parameter(torch.tensor(_inv_softplus(v)), requires_grad=learnable_noise)
        self.a_raw, self.b_raw, self.kappa_raw = mk(a), mk(b), mk(kappa)
        self.register_buffer("alpha", torch.tensor(math.exp(-1.0 / (tau_mu_s * fs))))
        self.register_buffer("beta", torch.tensor(math.exp(-1.0 / (tau_var_s * fs))))

    @property
    def coeffs(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return F.softplus(self.a_raw), F.softplus(self.b_raw), F.softplus(self.kappa_raw)

    def init_state(self, x0: torch.Tensor) -> dict:
        a, b, k = self.coeffs
        return {"mu": x0.clone(), "v": k * (a * x0 + b)}

    def step(self, x: torch.Tensor, state: dict) -> tuple[torch.Tensor, dict]:
        a, b, k = self.coeffs
        mu, v = state["mu"], state["v"]
        s = torch.sqrt(torch.maximum(v, k * (a * mu + b)) + self.eps)
        lim = self.clip_c * s
        d = torch.maximum(torch.minimum(x - mu, lim), -lim)
        mu = mu + (1 - self.alpha) * d
        r = x - mu
        rc = torch.maximum(torch.minimum(r, lim), -lim)
        v = self.beta * v + (1 - self.beta) * rc * rc
        out = r / torch.sqrt(torch.maximum(v, k * (a * mu + b)) + self.eps)
        return out, {"mu": mu, "v": v}

    def forward(self, x: torch.Tensor, state: Optional[dict] = None) -> tuple[torch.Tensor, dict]:
        """x: [B,T,C,H,W] -> normalised [B,T,C,H,W]."""
        st = state if state is not None else self.init_state(x[:, 0])
        outs = []
        for t in range(x.shape[1]):
            o, st = self.step(x[:, t], st)
            outs.append(o)
        return torch.stack(outs, 1), st


@torch.no_grad()
def estimate_noise_coeffs(crops: list[np.ndarray], n_bins: int = 24, max_frames: int = 200) -> dict:
    """Estimate (a,b) of Var[n]=a*mu+b from training clips.

    Temporal high-pass d_t=(x_t-x_{t-1})/sqrt(2) has variance equal to the noise variance plus a small
    contribution of motion and pulse; its local median per intensity bin is regressed on the local mean
    mu. A robust (median) variance is used so that moving edges do not inflate it. Values are in [0,1] units.
    """
    mus, vars_ = [], []
    for c in crops:
        x = c[:max_frames].astype(np.float32) / 255.0
        if len(x) < 4:
            continue
        mu = 0.5 * (x[1:] + x[:-1])
        d = (x[1:] - x[:-1]) / math.sqrt(2.0)
        mus.append(mu.reshape(-1)[::7]); vars_.append((d * d).reshape(-1)[::7])
    mu, v = np.concatenate(mus), np.concatenate(vars_)
    edges = np.quantile(mu, np.linspace(0, 1, n_bins + 1))
    idx = np.clip(np.digitize(mu, edges[1:-1]), 0, n_bins - 1)
    m_b = np.array([mu[idx == i].mean() for i in range(n_bins)])
    # median of a chi-square(1) variable is 0.455*sigma^2
    v_b = np.array([np.median(v[idx == i]) / 0.455 for i in range(n_bins)])
    A = np.stack([m_b, np.ones_like(m_b)], 1)
    (a, b), *_ = np.linalg.lstsq(A, v_b, rcond=None)
    a, b = max(float(a), 1e-6), max(float(b), 1e-8)
    pred = A @ np.array([a, b])
    r2 = 1 - ((v_b - pred) ** 2).sum() / max(((v_b - v_b.mean()) ** 2).sum(), 1e-20)
    return dict(a=a, b=b, r2=float(r2), mu_bins=m_b.tolist(), var_bins=v_b.tolist())
