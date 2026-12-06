"""End-to-end neural sanity check: the full network + losses learn to recover the pulse frequency from
synthetic pulsatile video (sinusoid at 60-100 BPM in the skin colour, Poisson-Gaussian noise, slow illumination
drift), and a time-shuffled window must NOT yield the label. Marked slow (uses the GPU when available)."""
import sys
from pathlib import Path

import numpy as np
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from models.repphys_ssm import RepPhysConfig, RepPhysSSM, power_spectrum
from utils.training import bpm_grid, hr_losses

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def synth(B, T, hr, fs=20.0, seed=0):
    g = torch.Generator().manual_seed(seed)
    t = torch.arange(T) / fs
    base = torch.rand(B, 1, 3, 1, 1, generator=g) * 0.3 + 0.3
    phase = torch.rand(B, 1, 1, 1, 1, generator=g) * 6.28
    pulse = 0.01 * torch.sin(2 * np.pi * (hr / 60.0).view(B, 1, 1, 1, 1) * t.view(1, T, 1, 1, 1) + phase) * torch.tensor([0.3, 1.0, 0.5]).view(1, 1, 3, 1, 1)
    drift = 0.03 * torch.sin(2 * np.pi * 0.1 * t.view(1, T, 1, 1, 1) + phase)
    x = base * (1 + drift) + base * pulse + 0.01 * torch.randn(B, T, 3, 36, 36, generator=g)
    return x.clamp(0, 1)


@pytest.mark.slow
def test_recovers_synthetic_heart_rate():
    torch.manual_seed(0)
    cfg = RepPhysConfig()
    m = RepPhysSSM(cfg).to(dev)
    opt = torch.optim.AdamW(m.parameters(), lr=1e-3)
    bpm = bpm_grid(42, 180, 1.0, dev)
    lc = dict(sigma_bpm=4.0, sharpen=6.0, huber_delta_bpm=5.0, lambda_spectral=1.0, lambda_hr=0.5, group_eta=2.0)
    T, B = 200, 12
    skin = torch.ones(B, T, 1, 36, 36, device=dev)
    qf = torch.ones(B, T, 6, device=dev) * 0.8
    dt = torch.full((B, T), 0.05, device=dev)
    rng = np.random.default_rng(0)
    for step in range(220):
        hr = torch.tensor(rng.uniform(60, 100, B), dtype=torch.float32)
        x = synth(B, T, hr, seed=step).to(dev)
        out = m(x, skin, qf, dt)
        P = power_spectrum(out["bvp"].float(), 20.0, bpm)
        L = hr_losses(P, out["bvp"].float(), hr.to(dev), torch.zeros(B, dtype=torch.long, device=dev), bpm, 20.0, lc)
        loss = L["per"]
        opt.zero_grad(); loss.backward(); torch.nn.utils.clip_grad_norm_(m.parameters(), 1.0); opt.step()
    m.eval()
    with torch.no_grad():
        hr = torch.tensor(np.linspace(62, 98, B), dtype=torch.float32)
        x = synth(B, T, hr, seed=999).to(dev)
        P = power_spectrum(m(x, skin, qf, dt)["bvp"].float(), 20.0, bpm)
        est = bpm[P.argmax(1)].cpu()
        mae = (est - hr).abs().mean().item()
        xs = x[:, torch.randperm(T, device=dev)]
        Ps = power_spectrum(m(xs, skin, qf, dt)["bvp"].float(), 20.0, bpm)
        near = ((bpm[None] - hr.to(dev)[:, None]).abs() <= 8).float()
        mass_shuf = (Ps * near).sum(1).mean().item()
        mass_real = (P * near).sum(1).mean().item()
    print(f"synthetic recovery MAE {mae:.2f} bpm; spectral mass near label real {mass_real:.2f} vs shuffled {mass_shuf:.2f}")
    assert mae < 4.0
    assert mass_real > 2 * mass_shuf
