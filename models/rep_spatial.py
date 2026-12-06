"""FastViT/MobileOne-style spatial structural reparameterisation (depthwise and strided convolutions)."""
from __future__ import annotations

import copy

import torch
import torch.nn as nn
import torch.nn.functional as F


def fuse_conv_bn(kernel: torch.Tensor, bn: nn.BatchNorm2d | nn.BatchNorm1d) -> tuple[torch.Tensor, torch.Tensor]:
    """Fold an eval-mode BatchNorm into the preceding bias-free convolution."""
    std = torch.sqrt(bn.running_var + bn.eps)
    scale = bn.weight / std
    shape = [-1] + [1] * (kernel.dim() - 1)
    return kernel * scale.reshape(shape), bn.bias - bn.running_mean * scale


def _pad_kernel(k: torch.Tensor, target: int) -> torch.Tensor:
    p = (target - k.shape[-1]) // 2
    return F.pad(k, [p, p, p, p])


class RepConv2d(nn.Module):
    """Parallel k_i x k_i conv+BN branches (+ identity+BN) summed before the activation; one conv at deploy.

    Training:  y = sum_i BN_i(conv_{k_i}(x)) [+ BN_id(x)]
    Deploy:    y = conv_K(x; W_fused, b_fused),   W = W_K + pad(W_3) + pad(W_1) + W_identity.
    Supports depthwise (groups=in_ch) and dense convolutions, stride >= 1 (kernels are centre-aligned).
    """

    def __init__(self, in_ch: int, out_ch: int, kernel: int = 5, stride: int = 1, groups: int = 1,
                 branch_kernels: tuple[int, ...] = (5, 3, 1), identity: bool = True):
        super().__init__()
        self.in_ch, self.out_ch, self.kernel, self.stride, self.groups = in_ch, out_ch, kernel, stride, groups
        self.branch_kernels = tuple(branch_kernels)
        assert max(self.branch_kernels) == kernel and all(k % 2 == 1 for k in self.branch_kernels)
        self.has_identity = identity and in_ch == out_ch and stride == 1
        self.deployed = False
        self.branches = nn.ModuleList([
            nn.Sequential(nn.Conv2d(in_ch, out_ch, k, stride, k // 2, groups=groups, bias=False), nn.BatchNorm2d(out_ch))
            for k in self.branch_kernels])
        self.bn_id = nn.BatchNorm2d(in_ch) if self.has_identity else None
        self.fused: nn.Conv2d | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.deployed:
            return self.fused(x)
        y = sum(b(x) for b in self.branches)
        if self.bn_id is not None:
            y = y + self.bn_id(x)
        return y

    @torch.no_grad()
    def switch_to_deploy(self) -> None:
        if self.deployed:
            return
        W = torch.zeros(self.out_ch, self.in_ch // self.groups, self.kernel, self.kernel,
                        device=self.branches[0][0].weight.device)
        bias = torch.zeros(self.out_ch, device=W.device)
        for conv, bn in self.branches:
            k, b = fuse_conv_bn(conv.weight, bn)
            W = W + _pad_kernel(k, self.kernel)
            bias = bias + b
        if self.bn_id is not None:
            idk = torch.zeros(self.in_ch, self.in_ch // self.groups, 1, 1, device=W.device)
            for c in range(self.in_ch):
                idk[c, c % (self.in_ch // self.groups), 0, 0] = 1.0
            k, b = fuse_conv_bn(idk, self.bn_id)
            W = W + _pad_kernel(k, self.kernel)
            bias = bias + b
        self.fused = nn.Conv2d(self.in_ch, self.out_ch, self.kernel, self.stride, self.kernel // 2,
                               groups=self.groups, bias=True).to(W.device)
        self.fused.weight.copy_(W)
        self.fused.bias.copy_(bias)
        del self.branches, self.bn_id
        self.branches, self.bn_id = None, None
        self.deployed = True


def switch_all_to_deploy(model: nn.Module) -> nn.Module:
    """In place: fuse every submodule exposing switch_to_deploy() (the root is skipped, so a model may
    define its own switch_to_deploy() that calls this)."""
    for mod in list(model.modules()):
        if mod is not model and hasattr(mod, "switch_to_deploy"):
            mod.switch_to_deploy()
    return model


def reparameterize(model: nn.Module) -> nn.Module:
    """Deep-copied, evaluation-mode deployment model with all training branches fused."""
    return switch_all_to_deploy(copy.deepcopy(model).eval())
