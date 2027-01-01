"""The patch network in PyTorch, for training (step 7b, D113, D114). The app uses the same network from ``core.py``.

Rebuilt from the description of the small network in Twombly 2026 (arXiv 2612.00063); its code is not public.
Takes the place of CHROM, POS and their fixed mix in F1+; the tracking and the median of F1+ come after it unchanged.

30 s of average patch colours -> change against the 2 s around each moment -> the same small filter bank on every
patch -> weights that choose the patches with a good pulse -> background and head movement are added -> a network over
time gives the pulse signal -> spectra of its 10 s windows (one per second, 21 in 30 s) -> a score for every rate.
The last part looks only at the shape of the spectrum around a rate, at half and at double of it. It is never told
which rate it is scoring, so it cannot simply learn the usual heart rate.

Input is video only.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from facevitals.methods.f1_plus.core import GRID
from facevitals.methods.patch_net.core import (
    CLIP,
    COLUMNS,
    FS,
    PATCHES,
    RAW,
    SCENE,
    SECONDS,
    SPAN,
    WINDOW,
    WINDOWS,
    T,
    even,
    rate_filters,
)

__all__ = ["COLUMNS", "FS", "PATCHES", "RAW", "SECONDS", "WINDOW", "WINDOWS", "PatchNet", "T", "around", "cut", "even", "swap_pulse"]


def cut(x: torch.Tensor, size: torch.Tensor, video: torch.Tensor, start: torch.Tensor, speed: torch.Tensor) -> torch.Tensor:
    """(pieces, columns, T): 30 s pieces of ``x`` (videos x samples x columns), played ``speed`` times as fast.

    ``size``: samples of each video; ``start`` in seconds of the original recording.
    """
    k = torch.arange(2 * T, device=x.device, dtype=torch.float32)
    p = (start[:, None] * RAW + k * speed[:, None]).clamp(min=0)
    p = torch.minimum(p, (size[video] - 1).to(p.dtype)[:, None])
    i = p.floor().long()
    f = (p - i)[..., None]
    j = torch.minimum(i + 1, size[video][:, None] - 1)
    flat, row = x.reshape(-1, x.shape[-1]), (video * x.shape[1])[:, None]
    y = flat[(row + i).reshape(-1)].view(*i.shape, -1) * (1 - f) + flat[(row + j).reshape(-1)].view(*i.shape, -1) * f
    return y.view(len(video), T, 2, -1).mean(2).transpose(1, 2)


def around(x: torch.Tensor) -> torch.Tensor:
    """Average of the 2 s around each sample (less at the ends)."""
    return F.avg_pool1d(x, SPAN, 1, SPAN // 2, count_include_pad=False)


def rhythm(phase: torch.Tensor, slow: bool) -> torch.Tensor:
    """Pulse-shaped curves for a pulse phase (pieces x T): beat and its double; ``slow``: also with slowly changing size."""
    u = torch.linspace(-1, 1, phase.shape[1], device=phase.device)
    base = [torch.cos(phase), torch.sin(phase), torch.cos(2 * phase), torch.sin(2 * phase)]
    if slow:
        base += [b * u for b in base] + [b * (2 * u**2 - 1) for b in base[:2]]
    b = torch.stack(base, 1)
    return b - around(b)


def swap_pulse(x: torch.Tensor, phase: torch.Tensor, new: torch.Tensor, size: torch.Tensor) -> torch.Tensor:
    """Takes the real pulse out of every patch colour and puts the same pattern back with another rhythm (training only).

    ``x``: (pieces, 108, T) changes in percent; ``phase``: pulse phase from the finger sensor; ``new``: phase of the
    artificial pulse; ``size``: its strength against the real one.
    """
    a = rhythm(phase, slow=True)
    g = a @ a.transpose(1, 2) + 1e-3 * T * torch.eye(a.shape[1], device=x.device)
    c = torch.linalg.solve(g.cpu(), (a @ x.transpose(1, 2)).cpu()).to(x.device)  # (pieces, curves, 108)
    return x - c.transpose(1, 2) @ a + size[:, None, None] * (c[:, :4].transpose(1, 2) @ rhythm(new, slow=False))


class PatchNet(nn.Module):
    def __init__(self, filters: int = 16, looks: int = 4, width: int = 56, waves: int = 2, drop: float = 0.1):
        super().__init__()
        self.first = nn.Conv1d(3, filters, 5, padding=2)
        self.more = nn.ModuleList(nn.Conv1d(filters, filters, 5, padding=2 * d, dilation=d) for d in (2, 4))
        self.choose = nn.Sequential(nn.Linear(filters + 6, 16), nn.ReLU(), nn.Linear(16, looks))
        self.place = nn.Parameter(torch.zeros(PATCHES, looks))
        self.norm = nn.GroupNorm(1, filters * looks)
        self.mix = nn.Conv1d(filters * looks + SCENE, width, 1)
        self.time = nn.ModuleList(nn.Conv1d(width, width, 5, padding=2 * d, dilation=d) for d in (1, 2, 4, 8))
        self.wave = nn.Conv1d(width, waves, 1)
        self.head = nn.ModuleList([nn.Conv1d(6 * waves, 16, 13, padding=6, padding_mode="replicate"),
                                   nn.Conv1d(16, 16, 13, padding=6, padding_mode="replicate"), nn.Conv1d(16, 1, 1)])
        self.drop = drop
        self.register_buffer("filters", torch.tensor(rate_filters(), dtype=torch.float32), persistent=False)

    @staticmethod
    def changes(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Raw colours and movement -> patch changes (percent), scene changes, and the steady colour of every patch."""
        m = around(x)
        d = 100 * (x - m)
        level, eye = x[:, : 3 * PATCHES].mean(-1).clamp_min(1), x[:, -3:-2].mean(-1, keepdim=True).clamp_min(1)
        patch = d[:, : 3 * PATCHES] / m[:, : 3 * PATCHES].clamp_min(1)
        back, move = d[:, -14:-5] / m[:, -14:-5].clamp_min(1), d[:, -5:]
        scene = torch.cat([back, move[:, :3] / eye, move[:, 3:]], 1)
        return patch, scene.clamp(-CLIP, CLIP), torch.log(level / 100)

    def forward(self, x: torch.Tensor, swap: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """``x``: (pieces, columns, T) -> pulse signals (pieces, waves, T) and scores (pieces, windows, rates)."""
        n = len(x)
        with torch.no_grad():
            patch, scene, level = self.changes(x)
            if swap is not None:
                patch = swap_pulse(patch, *swap)
            patch = patch.clamp(-CLIP, CLIP)
            steady = torch.cat([level.view(n, PATCHES, 3), torch.log(patch.std(-1) + 0.01).view(n, PATCHES, 3)], -1)
        y = F.silu(self.first(patch.reshape(n * PATCHES, 3, T)))
        for layer in self.more:
            y = y + F.silu(layer(y))
        y = y.view(n, PATCHES, -1, T)
        a = self.choose(torch.cat([torch.log(y.std(-1) + 0.01), steady], -1)) + self.place
        if self.training and self.drop:
            a = a.masked_fill(torch.rand(n, PATCHES, 1, device=x.device) < self.drop, -1e4)
        z = torch.einsum("npct,npl->nlct", y, torch.softmax(a, 1)).flatten(1, 2)
        z = self.mix(torch.cat([self.norm(z), scene], 1))
        for layer in self.time:
            z = z + F.silu(layer(z))
        w = self.wave(z)
        return w, self.scores(w)

    def scores(self, w: torch.Tensor) -> torch.Tensor:
        n, k = w.shape[:2]
        c, s = (w.unfold(-1, WINDOW * FS, FS) @ self.filters).chunk(2, -1)
        p = (c**2 + s**2).view(n, k, WINDOWS, 3, GRID.size).transpose(1, 2)  # pieces, windows, waves, 1 / half / double, rates
        x = torch.log(p / (p[:, :, :, :1].mean(-1, keepdim=True) + 1e-6) + 1e-3).flatten(2, 3)
        x = torch.cat([x, x.mean(1, keepdim=True).expand_as(x)], 2).flatten(0, 1)  # each window and the average of all
        for layer in self.head[:-1]:
            x = F.silu(layer(x))
        return self.head[-1](x).view(n, WINDOWS, GRID.size)
