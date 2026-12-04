"""PatchNet (P5-1, D82): a small learned signal-level pulse model on per-patch RGB traces.

Input per 10 s window (300 samples at 30 Hz): for each of the 22 ROIs (21 patches + ``full_skin``) and
colour, x / window mean − 1 over valid samples (zero where invalid), plus one validity-mask channel per
ROI (88 channels). Output: one pulse waveform (300 samples), read by the unchanged pipeline steps.
Training target: one HR per clip (SRMC labels), via a spectral cross-entropy against a Gaussian (σ 3 bpm)
at the label. Images are never used; the label is never an input.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

FS = 30.0
WIN = 300  # 10 s at 30 Hz
ROIS = tuple(f"patch_{i:02d}" for i in range(21)) + ("full_skin",)
N_ROI = len(ROIS)
IN_CH = 4 * N_ROI  # 3 colours + mask per ROI
MAX_GAP_S = 0.5
BAND_BPM = (42.0, 180.0)
SIGMA_BPM = 3.0
NFFT = 2048
F1 = ROIS.index("full_skin")


@dataclass
class Segment:
    """One continuous stretch of a clip (single target epoch) on a 30 Hz grid."""

    t0: float
    x: np.ndarray  # (N, 22, 3) raw RGB means, 0 where invalid
    mask: np.ndarray  # (N, 22) bool


def clip_segments(records, roi_ids: Sequence[str]) -> list[Segment]:
    """Split cached frame records into single-epoch segments and resample each ROI to 30 Hz."""
    names = [getattr(r, "value", str(r)) for r in roi_ids]
    col = [names.index(r) for r in ROIS]
    runs, cur, prev = [], [], None
    for rec in records:
        if rec.obs is None:
            continue
        if cur and (rec.epoch != prev.epoch or rec.timestamp_s - prev.timestamp_s > MAX_GAP_S):
            runs.append(cur)
            cur = []
        cur.append(rec)
        prev = rec
    if cur:
        runs.append(cur)
    out = []
    for run in runs:
        t = np.array([r.timestamp_s for r in run])
        if t[-1] - t[0] < 2.0:
            continue
        m = np.stack([np.asarray(r.obs.mean_rgb, float)[col] for r in run])  # (n, 22, 3)
        v = np.stack([np.asarray(r.obs.valid, bool)[col] for r in run])  # (n, 22)
        g = np.arange(t[0], t[-1] + 1e-9, 1.0 / FS)
        x = np.zeros((g.size, N_ROI, 3))
        mk = np.zeros((g.size, N_ROI), bool)
        for k in range(N_ROI):
            tv = t[v[:, k]]
            if tv.size < 2:
                continue
            for c in range(3):
                x[:, k, c] = np.interp(g, tv, m[v[:, k], k, c])
            j = np.clip(np.searchsorted(tv, g), 1, tv.size - 1)
            ok = (tv[j] - tv[j - 1] <= MAX_GAP_S) & (g >= tv[0]) & (g <= tv[-1])
            ok |= np.isin(np.round(g, 6), np.round(tv, 6))
            mk[:, k] = ok
        x[~mk] = 0.0
        out.append(Segment(float(t[0]), x, mk))
    return out


def window_input(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """(88, 300) model input from a (300, 22, 3) window and its (300, 22) mask."""
    m = mask[:, :, None]
    cnt = m.sum(0)
    mean = np.where(cnt > 0, (x * m).sum(0) / np.maximum(cnt, 1), 1.0)
    mean = np.where(mean > 1e-6, mean, 1.0)
    z = (x / mean - 1.0) * m
    return np.concatenate([z.reshape(WIN, -1).T, mask.T.astype(float)], 0).astype(np.float32)


def crop(seg: Segment, start: int, n_src: int) -> tuple[np.ndarray, np.ndarray]:
    """Samples [start, start + n_src) resampled to 300 (time-stretch by n_src / 300)."""
    if n_src == WIN:
        return seg.x[start:start + WIN], seg.mask[start:start + WIN]
    pos = start + np.arange(WIN) * (n_src - 1) / (WIN - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, seg.x.shape[0] - 1)
    w = (pos - i0)[:, None, None]
    x = seg.x[i0] * (1 - w) + seg.x[i1] * w
    mk = seg.mask[i0] & seg.mask[i1]
    return x, mk


def f1_valid_starts(seg: Segment, n_src: int) -> np.ndarray:
    """Start indices where full_skin is valid over the whole crop."""
    bad = np.concatenate([[0], np.cumsum(~seg.mask[:, F1])])
    n = seg.x.shape[0] - n_src + 1
    if n <= 0:
        return np.zeros(0, int)
    s = np.arange(n)
    return s[bad[s + n_src] - bad[s] == 0]


# ---------------------------------------------------------------------------- torch parts

def build_model():
    from torch import nn

    return nn.Sequential(
        nn.Conv1d(IN_CH, 16, 1),
        nn.Conv1d(16, 32, 9, padding=4, dilation=1), nn.GELU(),
        nn.Conv1d(32, 32, 9, padding=8, dilation=2), nn.GELU(),
        nn.Conv1d(32, 32, 9, padding=16, dilation=4), nn.GELU(),
        nn.Conv1d(32, 1, 1),
    )


def _band():
    f = np.fft.rfftfreq(NFFT, 1 / FS) * 60.0
    return f, (f >= BAND_BPM[0]) & (f <= BAND_BPM[1])


def spectral_loss(wave, label_bpm):
    """Cross-entropy between the band power distribution of ``wave`` (B, 300) and Gaussians at the labels."""
    import torch

    f, band = _band()
    fb = torch.tensor(f[band], dtype=torch.float32, device=wave.device)
    w = wave - wave.mean(1, keepdim=True)
    w = w * torch.hann_window(WIN, periodic=False, device=wave.device)
    p = torch.fft.rfft(w, NFFT).abs() ** 2
    p = p[:, torch.tensor(band, device=wave.device)]
    p = p / (p.sum(1, keepdim=True) + 1e-12)
    t = torch.exp(-0.5 * ((fb[None] - label_bpm[:, None]) / SIGMA_BPM) ** 2)
    t = t / t.sum(1, keepdim=True)
    return -(t * torch.log(p + 1e-8)).sum(1).mean()


@dataclass
class TrainConfig:
    epochs: int = 30
    crops_per_clip: int = 8
    lr: float = 1e-3
    weight_decay: float = 1e-4
    batch: int = 64
    stretch: tuple[float, float] = (0.75, 1.4)
    seed: int = 2027
    device: str | None = None


def sample_crops(clips: list[tuple[list[Segment], float]], n_per_clip: int, stretch, rng) -> tuple[np.ndarray, np.ndarray]:
    """Random stretched crops with F1 valid throughout; label = HR x stretch, kept inside the band."""
    xs, ys = [], []
    for segs, hr in clips:
        for _ in range(n_per_clip):
            for _try in range(10):
                s = rng.uniform(*stretch)
                y = hr * s
                if not BAND_BPM[0] <= y <= BAND_BPM[1]:
                    continue
                n_src = round(WIN * s)
                opts = [(g, st) for g in segs for st in [f1_valid_starts(g, n_src)] if st.size]
                if not opts:
                    continue
                sizes = np.array([o[1].size for o in opts], float)
                g, st = opts[rng.choice(len(opts), p=sizes / sizes.sum())]
                x, mk = crop(g, int(rng.choice(st)), n_src)
                xs.append(window_input(x, mk))
                ys.append(y)
                break
    return np.stack(xs), np.array(ys, np.float32)


def train(clips: list[tuple[list[Segment], float]], cfg: TrainConfig | None = None):
    """Train a fresh model on (segments, clip HR) pairs; returns the model on CPU in eval mode."""
    import torch

    cfg = cfg or TrainConfig()
    dev = cfg.device or ("mps" if torch.backends.mps.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    rng = np.random.default_rng(cfg.seed)
    model = build_model().to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    for _ in range(cfg.epochs):
        X, Y = sample_crops(clips, cfg.crops_per_clip, cfg.stretch, rng)
        order = rng.permutation(len(Y))
        model.train()
        for b in range(0, len(order), cfg.batch):
            idx = order[b:b + cfg.batch]
            xb = torch.from_numpy(X[idx]).to(dev)
            yb = torch.from_numpy(Y[idx]).to(dev)
            loss = spectral_loss(model(xb)[:, 0], yb)
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.cpu().eval()


def predict(model, inputs: np.ndarray) -> np.ndarray:
    """(B, 88, 300) -> (B, 300) waveforms on CPU."""
    import torch

    with torch.no_grad():
        return model(torch.from_numpy(np.asarray(inputs, np.float32)))[:, 0].numpy().astype(float)
