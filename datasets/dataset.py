"""Windowed weakly-supervised HR dataset on the preprocessing cache.

Each recording is resampled once to the internal rate (default 20 Hz) with a box (area-average) filter that
doubles as the anti-alias low-pass, then served as fixed-length windows. Labels are the recording-level
reference pulse rate: they are scalars, not synchronised waveforms, and are never turned into a fake BVP.
Quality features are strictly causal and independent of absolute brightness / skin tone.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

from .preprocessing import REQUIRED_KEYS, verify_cache_file

N_QF = 6


def _bins(t: np.ndarray, fs: float):
    t0 = t[0]
    n = int(np.floor((t[-1] - t0) * fs)) + 1
    edges = t0 + (np.arange(n + 1) - 0.5) / fs
    idx = np.searchsorted(t, edges)           # frames in bin k: [idx[k], idx[k+1])
    return n, idx


def _box_resample(vals: np.ndarray, w: np.ndarray, idx: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Validity-weighted box average of vals[T,...] into bins; returns (avg, weight_sum)."""
    v = (vals * w.reshape((-1,) + (1,) * (vals.ndim - 1))).astype(np.float64)
    cs = np.concatenate([np.zeros((1,) + v.shape[1:]), np.cumsum(v, 0)], 0)
    cw = np.concatenate([[0.0], np.cumsum(w)])
    num = cs[idx[1:]] - cs[idx[:-1]]
    den = cw[idx[1:]] - cw[idx[:-1]]
    return num, den


def _hold(x: np.ndarray, ok: np.ndarray) -> np.ndarray:
    """Zero-order hold of the last valid sample (back-fill the leading gap)."""
    i = np.where(ok, np.arange(len(ok)), -1)
    i = np.maximum.accumulate(i)
    first = np.argmax(ok) if ok.any() else 0
    i[i < 0] = first
    return x[i]


def prepare_video(npz_path: str | Path, fs: float = 20.0) -> dict:
    d = np.load(npz_path, allow_pickle=False)
    t = d["t"].astype(np.float64)
    crops, skin, rgb, cnt, motion = d["crops"], d["skin"], d["rgb"], d["cnt"], d["motion"]
    valid = (cnt[:, 0] > 0) & np.isfinite(rgb[:, 0, 0]) & (skin.reshape(len(t), -1).sum(1) > 30)
    n, idx = _bins(t, fs)
    w = valid.astype(np.float64)
    cr, den = _box_resample(crops.reshape(len(t), -1).astype(np.float32), w, idx)
    ok = den > 0
    crops_r = np.where(ok[:, None], cr / np.maximum(den, 1e-9)[:, None], 0).astype(np.float32)
    crops_r = _hold(crops_r, ok).reshape(n, 36, 36, 3)
    sk, _ = _box_resample(skin.reshape(len(t), -1).astype(np.float32), w, idx)
    sk = _hold((sk / np.maximum(den, 1e-9)[:, None]).astype(np.float32), ok).reshape(n, 36, 36)
    # ---- causal quality features on the resampled grid
    vfrac = np.clip(den / np.maximum(np.diff(idx), 1), 0, 1)
    sat = np.nan_to_num(d["sat"].astype(np.float64), nan=0.0)
    sat_r = _box_resample(sat[:, None], w, idx)[0][:, 0] / np.maximum(den, 1e-9)
    mo = np.nan_to_num(motion.astype(np.float64), nan=0.0)
    mo_r = _hold(_box_resample(mo, w, idx)[0] / np.maximum(den, 1e-9)[:, None], ok)
    scale = np.maximum(mo_r[:, 2], 1.0)
    v_xy = np.hypot(np.gradient(mo_r[:, 0]), np.gradient(mo_r[:, 1])) * fs / scale
    v_roll = np.abs(np.gradient(np.unwrap(mo_r[:, 3]))) * fs
    speed = np.tanh((v_xy + 0.5 * v_roll) / 1.0)
    cover = np.clip(sk.reshape(n, -1).mean(1) / 0.7, 0, 1)
    rgbm = np.nan_to_num(rgb[:, 1:5, 1], nan=0.0)             # green means of lfh, ufh, rmal, lmal
    rg, rw = _box_resample(rgbm, w, idx)
    rg = _hold(rg / np.maximum(rw, 1e-9)[:, None], ok)
    g = pd.DataFrame(rg / (pd.DataFrame(rg).ewm(span=int(2 * fs)).mean().to_numpy() + 1e-6) - 1)
    hp = g - g.rolling(int(fs), min_periods=1).mean()
    pairs = [(0, 2), (0, 3), (2, 3)]
    cons = np.mean([hp[a].rolling(int(2 * fs), min_periods=int(fs)).corr(hp[b]).fillna(0).to_numpy() for a, b in pairs], 0)
    consistency = np.clip((cons + 1) / 2, 0, 1)
    qf = np.stack([speed, cover, np.clip(sat_r * 10, 0, 1), vfrac, consistency, np.full(n, 0.5)], 1).astype(np.float32)
    meta = json.loads(str(d["meta"][0]))
    return dict(crops=np.clip(crops_r, 0, 255).astype(np.uint8), skin=(sk > 0.5).astype(np.uint8), qf=qf, fs=fs,
                duration=n / fs, face_ok_frac=float(valid.mean()), src_fps=meta.get("fps"))


class VideoStore:
    """All prepared recordings of a split held in RAM (about 15 KB per resampled frame)."""

    def __init__(self, cache_dir: str | Path, video_ids: list[str], fs: float = 20.0, verify: bool = False):
        self.fs, self.videos = fs, {}
        self.missing = []
        for v in video_ids:
            p = Path(cache_dir) / f"{v}.npz"
            if not p.exists() or (verify and not verify_cache_file(p)[0]):
                self.missing.append(v)
                continue
            self.videos[v] = prepare_video(p, fs)

    def __contains__(self, v):
        return v in self.videos


class HRWindowDataset(Dataset):
    def __init__(self, store: VideoStore, table: pd.DataFrame, win_s: float = 10.0, stride_s: float = 4.0,
                 train: bool = False, windows_per_video: int = 6, seed: int = 0):
        self.store, self.win, self.train = store, int(round(win_s * store.fs)), train
        self.stride = int(round(stride_s * store.fs))
        self.tab = table[table.video_id.isin(store.videos)].reset_index(drop=True)
        self.rng = np.random.default_rng(seed)
        self.wpv = windows_per_video
        self.items = []
        for i, r in enumerate(self.tab.itertuples()):
            L = len(store.videos[r.video_id]["crops"])
            if train:
                self.items += [(i, -1)] * windows_per_video
            else:
                starts = list(range(0, max(L - self.win, 0) + 1, self.stride)) or [0]
                if L > self.win and starts[-1] + self.win < L - self.stride // 2:
                    starts.append(L - self.win)
                self.items += [(i, s) for s in starts]

    def __len__(self):
        return len(self.items)

    def window(self, v: dict, start: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        L, W = len(v["crops"]), self.win
        a, b = start, start + W
        if b <= L:
            c, s, q = v["crops"][a:b], v["skin"][a:b], v["qf"][a:b].copy()
            return c, s, q
        pad = b - L                                 # short clip: pad the *start* with held first frame, invalid
        c = np.concatenate([np.repeat(v["crops"][:1], pad + 0, 0), v["crops"]], 0)[-W:]
        s = np.concatenate([np.repeat(v["skin"][:1], pad, 0), v["skin"]], 0)[-W:]
        q = np.concatenate([np.repeat(v["qf"][:1], pad, 0), v["qf"]], 0)[-W:].copy()
        q[:pad, 3] = 0.0
        return c, s, q

    def __getitem__(self, k: int) -> dict:
        i, start = self.items[k]
        r = self.tab.iloc[i]
        v = self.store.videos[r.video_id]
        L = len(v["crops"])
        if start < 0:
            start = int(self.rng.integers(0, max(L - self.win, 0) + 1))
        c, s, q = self.window(v, start)
        return dict(x=torch.from_numpy(c).permute(0, 3, 1, 2).float().div_(255.0),
                    skin=torch.from_numpy(s).unsqueeze(1).float(), qf=torch.from_numpy(q),
                    dt=torch.full((self.win,), 1.0 / self.store.fs), hr=torch.tensor(float(r.pr_bpm)),
                    group=torch.tensor(int(r.group_idx)), vid=int(i), start=int(start) / self.store.fs)
