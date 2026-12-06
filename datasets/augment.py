"""Physically motivated GPU augmentation. Spatial / photometric parameters are drawn once per window and held
constant over time; only genuine sensor noise is independent per frame, so the pulse is never destroyed by
frame-wise random transforms. Brightness scaling is NOT labelled as lux (no calibration exists)."""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class AugConfig:
    p_low_light: float = 0.5
    gain_range: tuple = (0.15, 1.0)
    full_well_e: float = 10200.0           # electrons at x=1 under the baseline exposure (40 e-/DN * 255)
    read_noise_e: float = 3.0
    p_uneven: float = 0.4
    p_exposure: float = 0.4
    p_motion: float = 0.3
    motion_px: float = 1.2
    p_lowres: float = 0.4
    p_quant: float = 0.3
    p_fps: float = 0.2
    p_occlusion: float = 0.2
    p_specular: float = 0.3


def _u(B, lo, hi, dev):
    return torch.empty(B, device=dev).uniform_(lo, hi)


def _gate(B, p, dev):
    return (torch.rand(B, device=dev) < p).float()


@torch.no_grad()
def low_light_noise(x: torch.Tensor, gain: torch.Tensor, full_well: float, read_e: float) -> torch.Tensor:
    """x [B,T,3,H,W] in [0,1] -> darker, shot-noise (Poisson) + read-noise (Gaussian) limited frames."""
    e = (x * gain.view(-1, 1, 1, 1, 1) * full_well).clamp_min(0)
    n = torch.poisson(e) + read_e * torch.randn_like(e)
    return n / full_well


@torch.no_grad()
def physical_augment(x: torch.Tensor, cfg: AugConfig = AugConfig()) -> torch.Tensor:
    B, T, C, H, W = x.shape
    dev = x.device
    y = x
    # uneven illumination: static spatial gradient
    g = _gate(B, cfg.p_uneven, dev).view(B, 1, 1, 1, 1)
    gx, gy = _u(B, -0.25, 0.25, dev), _u(B, -0.25, 0.25, dev)
    xs = torch.linspace(-1, 1, W, device=dev).view(1, 1, 1, 1, W)
    ys = torch.linspace(-1, 1, H, device=dev).view(1, 1, 1, H, 1)
    y = y * (1 + g * (gx.view(B, 1, 1, 1, 1) * xs + gy.view(B, 1, 1, 1, 1) * ys))
    # localized reflectance (static specular blob)
    g = _gate(B, cfg.p_specular, dev).view(B, 1, 1, 1, 1)
    cx, cy, sg, amp = _u(B, -0.6, 0.6, dev), _u(B, -0.6, 0.6, dev), _u(B, 0.15, 0.4, dev), _u(B, 0.1, 0.5, dev)
    blob = torch.exp(-(((xs - cx.view(B, 1, 1, 1, 1)) ** 2 + (ys - cy.view(B, 1, 1, 1, 1)) ** 2) /
                       (2 * sg.view(B, 1, 1, 1, 1) ** 2)))
    y = y * (1 + g * amp.view(B, 1, 1, 1, 1) * blob)
    # slow exposure fluctuation (<0.3 Hz, outside the cardiac band)
    g = _gate(B, cfg.p_exposure, dev).view(B, 1, 1, 1, 1)
    f0, ph, a0 = _u(B, 0.05, 0.3, dev), _u(B, 0, 2 * math.pi, dev), _u(B, 0.01, 0.05, dev)
    tt = torch.arange(T, device=dev).view(1, T) / 20.0
    y = y * (1 + g * (a0.view(B, 1) * torch.sin(2 * math.pi * f0.view(B, 1) * tt + ph.view(B, 1))).view(B, T, 1, 1, 1))
    # rigid motion: smooth low-frequency translation (<1 Hz)
    gm = _gate(B, cfg.p_motion, dev)
    if gm.any():
        fx, fy = _u(B, 0.1, 1.0, dev), _u(B, 0.1, 1.0, dev)
        px, py = _u(B, 0, 2 * math.pi, dev), _u(B, 0, 2 * math.pi, dev)
        amp_px = _u(B, 0.2, cfg.motion_px, dev) * gm
        tx = amp_px.view(B, 1) * torch.sin(2 * math.pi * fx.view(B, 1) * tt + px.view(B, 1)) * 2 / W
        ty = amp_px.view(B, 1) * torch.sin(2 * math.pi * fy.view(B, 1) * tt + py.view(B, 1)) * 2 / H
        theta = torch.zeros(B * T, 2, 3, device=dev)
        theta[:, 0, 0] = theta[:, 1, 1] = 1.0
        theta[:, 0, 2], theta[:, 1, 2] = tx.reshape(-1), ty.reshape(-1)
        grid = F.affine_grid(theta, (B * T, C, H, W), align_corners=False)
        y = F.grid_sample(y.reshape(B * T, C, H, W), grid, mode="bilinear", padding_mode="border",
                          align_corners=False).view(B, T, C, H, W)
    # low resolution (static down/up sampling)
    gl = _gate(B, cfg.p_lowres, dev) > 0
    if gl.any():
        r = int(torch.randint(10, 26, (1,)).item())
        z = F.interpolate(y[gl].reshape(-1, C, H, W), size=(r, r), mode="area")
        y[gl] = F.interpolate(z, size=(H, W), mode="bilinear", align_corners=False).view(-1, T, C, H, W)
    # frame-rate reduction (sample-and-hold)
    gf = _gate(B, cfg.p_fps, dev) > 0
    if gf.any():
        k = int(torch.randint(2, 4, (1,)).item())
        idx = (torch.arange(T, device=dev) // k) * k
        y[gf] = y[gf][:, idx]
    # partial lower-face occlusion
    go = _gate(B, cfg.p_occlusion, dev) > 0
    if go.any():
        frac = float(torch.empty(1).uniform_(0.2, 0.5))
        h0 = int(H * (1 - frac))
        col = torch.rand(go.sum(), 1, C, 1, 1, device=dev) * 0.5 + 0.1
        yy = y[go]
        yy[:, :, :, h0:, :] = col
        y[go] = yy
    # low-light with Poisson-Gaussian sensor noise
    gl2 = _gate(B, cfg.p_low_light, dev) > 0
    if gl2.any():
        gain = torch.exp(torch.empty(int(gl2.sum()), device=dev).uniform_(math.log(cfg.gain_range[0]), math.log(cfg.gain_range[1])))
        y[gl2] = low_light_noise(y[gl2].clamp(0, 1), gain, cfg.full_well_e, cfg.read_noise_e)
    # mild quantisation (codec-like), after noise so dithering preserves the mean pulse
    gq = _gate(B, cfg.p_quant, dev) > 0
    if gq.any():
        lv = float(torch.randint(48, 200, (1,)))
        y[gq] = torch.round(y[gq].clamp(0, 1) * lv) / lv
    return y.clamp(0, 1)
