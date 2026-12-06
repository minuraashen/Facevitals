"""RepPhys-SSM: reparameterisable quality-adaptive hybrid physiological state-space network (neural branch)."""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field

import torch
import torch.nn as nn

from .normalization import NoiseAwareTN
from .physiological_ssm import QGSSM
from .quality_pooling import QualityPool
from .rep_spatial import RepConv2d, switch_all_to_deploy
from .rep_temporal import RepTemporalConv

QF_NAMES = ("motion", "skin_cover", "saturation", "valid", "region_consistency", "classical_quality")
VALID_IDX = 3


@dataclass
class RepPhysConfig:
    input_size: int = 36
    stem_ch: int = 24
    stage_ch: tuple = (24, 32, 48, 64)
    stage_depth: tuple = (1, 1, 1, 1)
    stage_stride: tuple = (1, 2, 2, 1)          # 18 -> 18 -> 9 -> 5 -> 5
    n_state: tuple = (4, 4, 4, 4)
    ssm_grid: tuple = (6, 3, 5, 5)               # None entries: full resolution; 1: pooled
    temporal_kernels: tuple = (7, 5, 3, 1)
    spatial_branch_kernels: tuple = (5, 3, 1)
    expand: int = 2
    n_quality: int = len(QF_NAMES)
    q_min: float = 0.02
    fs: float = 20.0
    tn_mode: str = "noise_aware"            # 'none' | 'simple' (FacePhys-style recursive z-score) | 'noise_aware'
    use_quality_gate: bool = True
    use_quality_pool: bool = True
    use_ssm: bool = True
    tn_a: float = 1e-4
    tn_b: float = 1e-6
    tn_kappa: float = 1.0
    predictor_state: int = 4

    def to_dict(self) -> dict:
        return asdict(self)


class Down(nn.Module):
    """Depthwise rep conv (stride s) followed by pointwise projection."""

    def __init__(self, cin: int, cout: int, stride: int, branch_kernels):
        super().__init__()
        self.dw = RepConv2d(cin, cin, max(branch_kernels), stride, groups=cin, branch_kernels=branch_kernels, identity=False) \
            if stride > 1 else nn.Identity()
        self.pw = nn.Sequential(nn.Conv2d(cin, cout, 1, bias=False), nn.BatchNorm2d(cout))

    def forward(self, x):
        return self.pw(self.dw(x))


class RepTSDBlock(nn.Module):
    """RepSpatial -> RepTemporal -> quality-gated SSM -> pointwise channel mixing, residual around the block."""

    def __init__(self, ch: int, cfg: RepPhysConfig, n_state: int, grid):
        super().__init__()
        self.smix = RepConv2d(ch, ch, 5, 1, groups=ch, branch_kernels=cfg.spatial_branch_kernels, identity=True)
        self.tmix = RepTemporalConv(ch, cfg.temporal_kernels)
        self.ssm = QGSSM(ch, n_state, grid, cfg.fs) if cfg.use_ssm else None
        self.pw = nn.Sequential(nn.Conv2d(ch, ch * cfg.expand, 1), nn.GELU(),
                                nn.Conv2d(ch * cfg.expand, ch, 1), nn.BatchNorm2d(ch))
        self.act = nn.GELU()

    def forward(self, x: torch.Tensor, q: torch.Tensor, dt: torch.Tensor):
        B, T, C, H, W = x.shape
        h = self.act(self.smix(x.flatten(0, 1))).view(B, T, C, H, W)
        h = self.act(self.tmix(h))
        if self.ssm is not None:
            h, _ = self.ssm(h, q, dt)
        h = self.pw(h.flatten(0, 1)).view(B, T, C, H, W)
        return x + h

    def init_state(self, x0: torch.Tensor) -> dict:
        B, C, H, W = x0.shape
        g = H if (self.ssm is None or self.ssm.grid is None or self.ssm.grid >= H) else self.ssm.grid
        return {"t": self.tmix.init_state(x0), "s": self.ssm.init_state(B, g * g, x0.device) if self.ssm else None}

    def step(self, x: torch.Tensor, q: torch.Tensor, dt: torch.Tensor, st: dict):
        h = self.act(self.smix(x))
        h, tb = self.tmix.step(h, st["t"])
        h = self.act(h)
        s = st["s"]
        if self.ssm is not None:
            h, s = self.ssm.step(h, q, dt, s)
        return x + self.pw(h), {"t": tb, "s": s}


class RepPhysSSM(nn.Module):
    def __init__(self, cfg: RepPhysConfig | None = None):
        super().__init__()
        self.cfg = cfg = cfg or RepPhysConfig()
        if cfg.tn_mode == "noise_aware":
            self.tn = NoiseAwareTN(cfg.tn_a, cfg.tn_b, cfg.tn_kappa, fs=cfg.fs)
        elif cfg.tn_mode == "simple":      # plain recursive mean/variance normalisation: no noise floor, no outlier clipping
            self.tn = NoiseAwareTN(1e-9, 1e-9, 1e-6, fs=cfg.fs, clip_c=1e6, learnable_noise=False)
        else:
            self.tn = None
        self.stem = nn.Sequential(RepConv2d(3, cfg.stem_ch, 3, 2, groups=1, branch_kernels=(3, 1), identity=False),
                                  nn.BatchNorm2d(cfg.stem_ch), nn.GELU())
        stages, trans, cin = [], [], cfg.stem_ch
        for i, (c, d, s) in enumerate(zip(cfg.stage_ch, cfg.stage_depth, cfg.stage_stride)):
            trans.append(Down(cin, c, s, cfg.spatial_branch_kernels) if (cin != c or s != 1) else nn.Identity())
            stages.append(nn.ModuleList([RepTSDBlock(c, cfg, cfg.n_state[i], cfg.ssm_grid[i]) for _ in range(d)]))
            cin = c
        self.trans, self.stages = nn.ModuleList(trans), nn.ModuleList(stages)
        self.pool = QualityPool(cin) if cfg.use_quality_pool else None
        self.norm = nn.LayerNorm(cin)
        self.pred_ssm = QGSSM(cin, cfg.predictor_state, grid=1, fs=cfg.fs) if cfg.use_ssm else None
        self.head = nn.Linear(cin, 1)
        self.gate = nn.Sequential(nn.Linear(cfg.n_quality, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.constant_(self.gate[2].bias, 2.0)      # gate starts open (q ~ 0.88)

    # --------------------------------------------------------------- gate
    def quality_gate(self, qf: torch.Tensor) -> torch.Tensor:
        """qf [...,F] -> q [...] in [q_min,1]. Tracking validity multiplies the gate (invalid frame -> ~q_min)."""
        if not self.cfg.use_quality_gate:
            return torch.ones_like(qf[..., 0])
        g = torch.sigmoid(self.gate(qf)[..., 0])
        q = self.cfg.q_min + (1 - self.cfg.q_min) * g * qf[..., VALID_IDX].clamp(0, 1)
        return q

    # ----------------------------------------------------------- sequence
    def forward(self, x: torch.Tensor, skin: torch.Tensor, qf: torch.Tensor, dt: torch.Tensor) -> dict:
        """x [B,T,3,H,W] in [0,1]; skin [B,T,1,H,W]; qf [B,T,F]; dt [B,T] seconds."""
        B, T = x.shape[:2]
        q = self.quality_gate(qf)
        if self.tn is not None:
            x, _ = self.tn(x)
        h = self.stem(x.flatten(0, 1))
        h = h.view(B, T, *h.shape[1:])
        for tr, blocks in zip(self.trans, self.stages):
            if not isinstance(tr, nn.Identity):
                h = tr(h.flatten(0, 1))
                h = h.view(B, T, *h.shape[1:])
            for blk in blocks:
                h = blk(h, q, dt)
        if self.pool is not None:
            z, qmap = self.pool(h, skin)
        else:
            z, qmap = h.mean((3, 4)), None
        z = self.norm(z)
        if self.pred_ssm is not None:
            zs, _ = self.pred_ssm(z[..., None, None], q, dt)
            z = zs[..., 0, 0]
        bvp = self.head(z)[..., 0]
        return {"bvp": bvp, "q": q, "qmap": qmap}

    # ---------------------------------------------------------- streaming
    def init_stream(self, x0: torch.Tensor) -> dict:
        """x0 [B,3,H,W]: first frame (initialises the causal normaliser)."""
        B = x0.shape[0]
        st = {"tn": self.tn.init_state(x0) if self.tn is not None else None, "blocks": [], "pred": None}
        with torch.no_grad():
            h = self.stem(x0)
            for tr, blocks in zip(self.trans, self.stages):
                h = tr(h)
                st["blocks"].append([blk.init_state(h) for blk in blocks])
        if self.pred_ssm is not None:
            st["pred"] = self.pred_ssm.init_state(B, 1, x0.device)
        return st

    def step(self, x: torch.Tensor, skin: torch.Tensor, qf: torch.Tensor, dt: torch.Tensor, st: dict | None = None):
        """One frame: x [B,3,H,W], skin [B,1,H,W], qf [B,F], dt [B]. Returns (bvp_t [B], q_t [B], state)."""
        if st is None:
            st = self.init_stream(x)
        q = self.quality_gate(qf)
        if self.tn is not None:
            x, st["tn"] = self.tn.step(x, st["tn"])
        h = self.stem(x)
        for i, (tr, blocks) in enumerate(zip(self.trans, self.stages)):
            h = tr(h)
            for j, blk in enumerate(blocks):
                h, st["blocks"][i][j] = blk.step(h, q, dt, st["blocks"][i][j])
        if self.pool is not None:
            z, _ = self.pool(h.unsqueeze(1), skin.unsqueeze(1))
            z = z[:, 0]
        else:
            z = h.mean((2, 3))
        z = self.norm(z)
        if self.pred_ssm is not None:
            zs, st["pred"] = self.pred_ssm.step(z[..., None, None], q, dt, st["pred"])
            z = zs[..., 0, 0]
        return self.head(z)[..., 0], q, st

    @torch.no_grad()
    def switch_to_deploy(self) -> "RepPhysSSM":
        switch_all_to_deploy(self)
        return self

    def param_counts(self) -> dict:
        return dict(trainable=sum(p.numel() for p in self.parameters() if p.requires_grad),
                    total=sum(p.numel() for p in self.parameters()))


def power_spectrum(x: torch.Tensor, fs: float, bpm: torch.Tensor) -> torch.Tensor:
    """Differentiable normalised periodogram on a bpm grid. x [B,T] -> [B,len(bpm)] (rows sum to 1).
    Mean removed, Hann window, direct DFT at the requested frequencies (no FFT resolution limit)."""
    B, T = x.shape
    t = torch.arange(T, device=x.device, dtype=torch.float32) / fs
    w = torch.hann_window(T, periodic=False, device=x.device)
    xc = (x - x.mean(1, keepdim=True)) * w
    ang = 2 * math.pi * (bpm / 60.0)[None, :] * t[:, None]
    re, im = xc @ torch.cos(ang), xc @ torch.sin(ang)
    p = re * re + im * im
    return p / (p.sum(1, keepdim=True) + 1e-12)
