"""Weakly supervised HR objectives, window inference and recording-level aggregation (shared by train/evaluate)."""
from __future__ import annotations

import math

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from models.repphys_ssm import power_spectrum


def bpm_grid(lo: float, hi: float, step: float, device=None) -> torch.Tensor:
    return torch.arange(lo, hi + 1e-6, step, dtype=torch.float32, device=device)


def gaussian_target(bpm: torch.Tensor, hr: torch.Tensor, sigma: float) -> torch.Tensor:
    t = torch.exp(-0.5 * ((bpm[None] - hr[:, None]) / sigma) ** 2)
    return t / t.sum(1, keepdim=True).clamp_min(1e-12)


def soft_hr(P: torch.Tensor, bpm: torch.Tensor, sharpen: float) -> torch.Tensor:
    """Soft-argmax of a normalised spectrum: sum_f f * softmax(sharpen * log P)."""
    w = torch.softmax(sharpen * torch.log(P + 1e-8), dim=1)
    return (w * bpm[None]).sum(1)


def out_of_band_fraction(bvp: torch.Tensor, fs: float, lo_hz: float = 0.7, hi_hz: float = 3.0) -> torch.Tensor:
    x = (bvp - bvp.mean(1, keepdim=True)) * torch.hann_window(bvp.shape[1], device=bvp.device)
    p = torch.fft.rfft(x, dim=1).abs() ** 2
    f = torch.fft.rfftfreq(bvp.shape[1], 1.0 / fs).to(bvp.device)
    inb = ((f >= lo_hz) & (f <= hi_hz)).float()
    return 1.0 - (p * inb).sum(1) / (p[:, 1:].sum(1) + 1e-12)


def hr_losses(P: torch.Tensor, bvp: torch.Tensor, hr: torch.Tensor, group: torch.Tensor, bpm: torch.Tensor, fs: float,
              lc: dict) -> dict:
    """Scalar-HR objective. The soft spectral target is a *likelihood* of the label, not a waveform: labels are
    recording-level spot readings, so no instantaneous BVP is ever fabricated."""
    hr = hr.clamp(bpm[0].item(), bpm[-1].item())
    tgt = gaussian_target(bpm, hr, lc["sigma_bpm"])
    ce = -(tgt * torch.log(P + 1e-8)).sum(1)
    hr_hat = soft_hr(P, bpm, lc["sharpen"])
    hub = F.huber_loss(hr_hat / 10.0, hr / 10.0, delta=lc["huber_delta_bpm"] / 10.0, reduction="none")
    per = lc["lambda_spectral"] * ce + lc["lambda_hr"] * hub
    G = int(group.max().item()) + 1 if len(group) else 1
    gl = [per[group == g].mean() for g in range(G) if (group == g).any()]
    glt = torch.stack(gl)
    l_group = torch.logsumexp(lc["group_eta"] * glt, 0) / lc["group_eta"] - math.log(len(gl)) / lc["group_eta"]
    return dict(spectral=ce.mean(), hr=hub.mean(), per=per.mean(), group=l_group, hr_hat=hr_hat.detach(),
                phys=out_of_band_fraction(bvp, fs).mean())


def symmetric_kl(P: torch.Tensor, Q: torch.Tensor) -> torch.Tensor:
    M = 0.5 * (P + Q)
    kl = lambda A, B: (A * (torch.log(A + 1e-8) - torch.log(B + 1e-8))).sum(1)
    return (0.5 * kl(P, M) + 0.5 * kl(Q, M)).mean()


def shuffle_time(x: torch.Tensor, *others: torch.Tensor) -> tuple:
    """Negative control: destroy temporal order (same permutation for all inputs of a sample)."""
    T = x.shape[1]
    perm = torch.randperm(T, device=x.device)
    return (x[:, perm],) + tuple(o[:, perm] for o in others)


def shuffle_penalty(P_shuf: torch.Tensor, hr: torch.Tensor, bpm: torch.Tensor, half_width: float = 8.0,
                    margin: float = 0.12) -> torch.Tensor:
    """A time-shuffled window must not concentrate spectral mass at the label (prevents appearance-only solutions)."""
    near = ((bpm[None] - hr[:, None]).abs() <= half_width).float()
    return F.relu((P_shuf * near).sum(1) - margin).mean()


@torch.no_grad()
def predict_windows(model, dataset, device, bpm: torch.Tensor, fs: float, batch_size: int = 16,
                    control: str | None = None, amp: bool = True, x_transform=None) -> tuple:
    """Neural spectra for every window of a dataset. control: None | 'shuffle' | 'static' (negative controls)."""
    from torch.utils.data import DataLoader
    model.eval()
    rows, specs = [], []
    dl = DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=0)
    for b in dl:
        x, skin, qf, dt = (b[k].to(device) for k in ("x", "skin", "qf", "dt"))
        if control == "shuffle":
            x, skin, qf = shuffle_time(x, skin, qf)
        elif control == "static":
            mid = x.shape[1] // 2
            x, skin = x[:, mid:mid + 1].expand_as(x).contiguous(), skin[:, mid:mid + 1].expand_as(skin).contiguous()
        if x_transform is not None:
            x = x_transform(x)
        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=amp and device.type == "cuda"):
            out = model(x, skin, qf, dt)
        P = power_spectrum(out["bvp"].float(), fs, bpm)
        specs.append(P.cpu().numpy())
        qm = out["q"].float().mean(1).cpu().numpy()
        for i in range(len(P)):
            rows.append(dict(vid=int(b["vid"][i]), start=float(b["start"][i]), q_mean=float(qm[i]), hr_ref=float(b["hr"][i]),
                             speed=float(b["qf"][i, :, 0].mean())))
    df = pd.DataFrame(rows)
    return df, (np.concatenate(specs) if specs else np.zeros((0, len(bpm))))


def aggregate_recordings(df_w: pd.DataFrame, specs: np.ndarray, table: pd.DataFrame, bpm: np.ndarray) -> pd.DataFrame:
    """Recording-level HR: quality- and sharpness-weighted mean of the window spectra, then parabolic peak.
    Also returns a confidence = peak mass within +-5 bpm of the estimate (mean spectrum) times mean gate."""
    out = []
    for vid, g in df_w.groupby("vid"):
        S = specs[g.index.values]
        w = g["q_mean"].values * S.max(1)
        w = w / max(w.sum(), 1e-12)
        P = (w[:, None] * S).sum(0)
        k = int(P.argmax())
        if 0 < k < len(P) - 1:
            a, b, c = P[k - 1], P[k], P[k + 1]
            den = a - 2 * b + c
            off = 0.5 * (a - c) / den if abs(den) > 1e-12 else 0.0
        else:
            off = 0.0
        hr = float(bpm[k] + off * (bpm[1] - bpm[0]))
        near = np.abs(bpm - hr) <= 5
        r = table.iloc[vid]
        out.append(dict(video_id=r.video_id, hr_est=hr, hr_ref=r.pr_bpm, confidence=float(P[near].sum() * g["q_mean"].mean()),
                        n_windows=len(g), subject=r.split_group, group=r.group, skin_tone=r.skin_tone, age=r.age,
                        sex=r.sex, condition=r.condition, task=r.task))
    return pd.DataFrame(out)
