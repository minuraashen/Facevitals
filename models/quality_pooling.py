"""Reliability-conditioned spatial pooling: z = sum(q_ij F_ij) / (sum(q_ij) + eps)."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class QualityPool(nn.Module):
    """q_ij = sigmoid(w_f . F_ij + w_s * skin_ij + b): learned feature evidence plus the (pooled) skin /
    visibility mask. Cheap (one 1x1 conv); down-weights occluded, specular or shadowed cells while keeping
    every visible cell contributing."""

    def __init__(self, channels: int, eps: float = 1e-4):
        super().__init__()
        self.score = nn.Conv2d(channels, 1, 1)
        self.w_skin = nn.Parameter(torch.tensor(2.0))
        self.eps = eps
        nn.init.zeros_(self.score.weight); nn.init.zeros_(self.score.bias)

    def forward(self, f: torch.Tensor, skin: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """f [B,T,C,h,w], skin [B,T,1,H,W] -> (z [B,T,C], q_map [B,T,h,w])."""
        B, T, C, h, w = f.shape
        s = F.adaptive_avg_pool2d(skin.flatten(0, 1), (h, w))
        logit = self.score(f.flatten(0, 1)) + self.w_skin * (s - 0.5)
        q = torch.sigmoid(logit)
        z = (q * f.flatten(0, 1)).sum((2, 3)) / (q.sum((2, 3)) + self.eps)
        return z.view(B, T, C), q.view(B, T, h, w)
