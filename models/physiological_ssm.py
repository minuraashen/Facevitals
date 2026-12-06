"""Quality-gated complex diagonal state-space layer with a physiological (damped-oscillator) prior.

Continuous dynamics per channel c and mode n:  dh/dt = A h + B x,   A = -gamma_{cn} + j*omega_{cn},  gamma>0.
With a learned, input-dependent time-scale m_t and the physical frame interval dt_t, Delta = m_t*dt_t and
    z_t = A*Delta_t,   Abar_t = exp(z_t),   Bbar_t = Delta_t * phi1(z_t) * B_t,   phi1(z) = (exp(z)-1)/z   (ZOH)
    h_t = Abar_t h_{t-1} + q_t * Bbar_t x_t,          y_t = Re( C_t^H h_t )
q_t in [0,1] is the observation-reliability gate: q=0 lets the oscillator free-run (damped) without
absorbing the sample. States are carried as (real, imag) tensors so the layer maps to real-valued backends.
Sequence mode uses a chunked closed-form scan (vectorised within chunks, a short loop over chunks);
streaming mode applies the identical recurrence one frame at a time with O(C*N*G) state.
"""
from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F

D_MAX = 0.35        # clamp of the per-step decay: bounds exp(+decay) inside a scan chunk (fp32 safe)


def _inv_softplus(y: torch.Tensor) -> torch.Tensor:
    return torch.log(torch.expm1(y))


class QGSSM(nn.Module):
    """Input/Output u: [B,T,C,H,W]. The state lives on a (grid x grid) average-pooled map (grid=None: full
    resolution, grid=1: globally pooled) and the output is upsampled back and added to u."""

    def __init__(self, channels: int, n_state: int = 4, grid: int | None = None, fs: float = 20.0,
                 f_lo: float = 0.7, f_hi: float = 3.0, chunk: int = 40, eps: float = 1e-3):
        super().__init__()
        self.C, self.N, self.grid, self.chunk, self.eps = channels, n_state, grid, chunk, eps
        C, N = channels, n_state
        # oscillator bank: frequencies log-spaced over the cardiac band (+ per-channel jitter), damping ~0.2-1.0 /s
        f = torch.logspace(math.log10(f_lo), math.log10(f_hi), N).unsqueeze(0).repeat(C, 1)
        f = f * torch.exp(0.05 * torch.randn(C, N))
        self.omega = nn.Parameter(2 * math.pi * f)
        g0 = 0.2 + 0.8 * torch.rand(C, N)
        self.gamma_raw = nn.Parameter(_inv_softplus(g0 - eps))             # gamma = softplus(.) + eps  > 0
        self.dt_proj = nn.Linear(C, C)
        nn.init.zeros_(self.dt_proj.weight)
        with torch.no_grad():
            self.dt_proj.bias.fill_(float(_inv_softplus(torch.tensor(1.0))))   # time-scale modulation starts at 1
        self.b_proj = nn.Linear(C, N)
        self.c_proj = nn.Linear(C, 2 * N)
        nn.init.normal_(self.b_proj.weight, std=1.0 / math.sqrt(C))
        nn.init.normal_(self.c_proj.weight, std=1.0 / math.sqrt(C * N))
        nn.init.constant_(self.b_proj.bias, 0.6); nn.init.zeros_(self.c_proj.bias)   # steady-state gain ~ B/gamma ~ 1
        self.out_scale = nn.Parameter(torch.ones(C))

    @property
    def gamma(self) -> torch.Tensor:
        return F.softplus(self.gamma_raw) + self.eps

    def _coeffs(self, u: torch.Tensor, q: torch.Tensor, dt: torch.Tensor):
        """u: [...,G,C]; q, dt: broadcastable to [...,1,1]. Returns decay d, phase th, drive (br,bi), C (cr,ci)."""
        m = F.softplus(self.dt_proj(u))                                    # [...,G,C]
        delta = (m * dt)[..., None]                                        # [...,G,C,1]
        d = torch.clamp(self.gamma * delta, max=D_MAX)                     # -Re(z)
        th = self.omega * delta                                            # Im(z)
        # phi1(z) = (e^z - 1)/z with z = -d + j*th  (expm1 form for small |z|)
        ed = torch.exp(-d)
        er = torch.expm1(-d) * torch.cos(th) - 2.0 * torch.sin(0.5 * th) ** 2
        ei = ed * torch.sin(th)
        zr, zi = -d, th
        den = zr * zr + zi * zi + 1e-12
        p1r = (er * zr + ei * zi) / den
        p1i = (ei * zr - er * zi) / den
        Bn = self.b_proj(u)[..., None, :]                                  # [...,G,1,N]
        scale = (q[..., None] * delta) * Bn                                # q * Delta * B
        x = u[..., None]                                                   # [...,G,C,1]
        br, bi = p1r * scale * x, p1i * scale * x
        cc = self.c_proj(u)
        cr, ci = cc[..., :self.N].unsqueeze(-2), cc[..., self.N:].unsqueeze(-2)
        return d, th, br, bi, cr, ci

    @staticmethod
    def _scan(d, th, br, bi, hr, hi, chunk):
        outs_r, outs_i = [], []
        for s in range(0, d.shape[1], chunk):
            dd, tt, rr, ii = d[:, s:s + chunk], th[:, s:s + chunk], br[:, s:s + chunk], bi[:, s:s + chunk]
            Sr, Si = -torch.cumsum(dd, 1), torch.cumsum(tt, 1)
            cs, sn, eN = torch.cos(Si), torch.sin(Si), torch.exp(-Sr)
            pr = torch.cumsum((rr * cs + ii * sn) * eN, 1) + hr[:, None]
            pi = torch.cumsum((ii * cs - rr * sn) * eN, 1) + hi[:, None]
            eS = torch.exp(Sr)
            hrt, hit = eS * (pr * cs - pi * sn), eS * (pr * sn + pi * cs)
            outs_r.append(hrt); outs_i.append(hit)
            hr, hi = hrt[:, -1], hit[:, -1]
        return torch.cat(outs_r, 1), torch.cat(outs_i, 1), hr, hi

    def _pool(self, u: torch.Tensor) -> torch.Tensor:
        B, T, C, H, W = u.shape
        g = self.grid
        v = u if g is None or g >= H else F.adaptive_avg_pool2d(u.flatten(0, 1), g).view(B, T, C, g, g)
        return v.flatten(3).permute(0, 1, 3, 2)                            # [B,T,G,C]

    def _unpool(self, y: torch.Tensor, shape) -> torch.Tensor:
        B, T, C, H, W = shape
        g = H if (self.grid is None or self.grid >= H) else self.grid
        y = y.permute(0, 1, 3, 2).reshape(B * T, C, g, g)
        if g != H:
            y = F.interpolate(y, size=(H, W), mode="nearest")
        return y.view(B, T, C, H, W)

    def init_state(self, B: int, G: int, device) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.zeros(B, G, self.C, self.N, device=device)
        return z, z.clone()

    def forward(self, u: torch.Tensor, q: torch.Tensor, dt: torch.Tensor, state=None):
        """u [B,T,C,H,W]; q, dt [B,T]. Returns (u + y, final_state)."""
        with torch.autocast(device_type=u.device.type, enabled=False):
            uf = u.float()
            p = self._pool(uf)                                             # [B,T,G,C]
            B, T, G, _ = p.shape
            d, th, br, bi, cr, ci = self._coeffs(p, q.float().view(B, T, 1, 1), dt.float().view(B, T, 1, 1))
            hr0, hi0 = state if state is not None else self.init_state(B, G, u.device)
            hr, hi, hrF, hiF = self._scan(d, th, br, bi, hr0, hi0, self.chunk)
            y = (cr * hr - ci * hi).sum(-1)                                # [B,T,G,C]
            out = uf + self.out_scale.view(1, 1, -1, 1, 1) * self._unpool(y, u.shape)
        return out.to(u.dtype), (hrF, hiF)

    def step(self, u: torch.Tensor, q: torch.Tensor, dt: torch.Tensor, state):
        """u [B,C,H,W]; q, dt [B]. One-frame update of the identical recurrence."""
        B, C, H, W = u.shape
        out, st = self.forward(u.unsqueeze(1), q.view(B, 1), dt.view(B, 1), state)
        return out[:, 0], st
