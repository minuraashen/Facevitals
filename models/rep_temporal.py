"""Causal temporal structural reparameterisation: depthwise Conv1d branches fused into one kernel-7 filter."""
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from .rep_spatial import fuse_conv_bn


class RepTemporalConv(nn.Module):
    """Causal depthwise temporal convolution applied independently at every spatial location.

    Training branches (kernel 7, 5, 3, 1; each Conv1d(groups=C)+BN) are summed; at deploy they collapse into
    one causal kernel of length K=max kernel. Kernels are right-aligned (zero-padded on the PAST side), so
    the current-time tap stays at index K-1 and no future frame is ever used.
    Input/Output: [B,T,C,H,W]. Streaming keeps the last K-1 input frames per layer (bounded memory).
    """

    def __init__(self, channels: int, kernels: tuple[int, ...] = (7, 5, 3, 1)):
        super().__init__()
        self.channels, self.kernels = channels, tuple(kernels)
        self.K = max(self.kernels)
        self.deployed = False
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv1d(channels, channels, k, groups=channels, bias=False), nn.BatchNorm1d(channels))
            for k in self.kernels])
        self.fused: nn.Conv1d | None = None

    @staticmethod
    def _to_seq(x: torch.Tensor) -> tuple[torch.Tensor, tuple]:
        B, T, C, H, W = x.shape
        return x.permute(0, 3, 4, 2, 1).reshape(B * H * W, C, T), (B, T, C, H, W)

    @staticmethod
    def _from_seq(y: torch.Tensor, shp: tuple) -> torch.Tensor:
        B, T, C, H, W = shp
        return y.reshape(B, H, W, C, T).permute(0, 4, 3, 1, 2).contiguous()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        s, shp = self._to_seq(x)
        if self.deployed:
            y = self.fused(F.pad(s, (self.K - 1, 0)))
        else:
            y = sum(b(F.pad(s, (k - 1, 0))) for b, k in zip(self.branches, self.kernels))
        return self._from_seq(y, shp)

    def init_state(self, x0: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x0.shape
        return x0.new_zeros(B * H * W, C, self.K - 1)

    def step(self, x: torch.Tensor, buf: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        B, C, H, W = x.shape
        cur = x.permute(0, 2, 3, 1).reshape(B * H * W, C, 1)
        win = torch.cat([buf, cur], dim=2)                      # [N,C,K] oldest -> newest
        if self.deployed:
            y = self.fused(win)
        else:
            y = sum(b(win[:, :, -k:]) for b, k in zip(self.branches, self.kernels))
        y = y.reshape(B, H, W, C).permute(0, 3, 1, 2)
        return y, win[:, :, 1:]

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        W = torch.zeros(self.channels, 1, self.K, device=self.branches[0][0].weight.device)
        bias = torch.zeros(self.channels, device=W.device)
        for conv, bn in self.branches:
            k, b = fuse_conv_bn(conv.weight, bn)
            W[:, :, self.K - k.shape[-1]:] += k
            bias += b
        self.fused = nn.Conv1d(self.channels, self.channels, self.K, groups=self.channels, bias=True).to(W.device)
        self.fused.weight.copy_(W)
        self.fused.bias.copy_(bias)
        del self.branches
        self.branches = None
        self.deployed = True
