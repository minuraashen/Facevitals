"""Experiment loading helpers shared by evaluate / benchmark / export."""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pandas as pd
import torch

REPO = Path(__file__).resolve().parent.parent


def load_model(ckpt_path: str | Path, device, which: str = "model"):
    from models.repphys_ssm import RepPhysConfig, RepPhysSSM
    st = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = RepPhysConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in st["model_config"].items()})
    m = RepPhysSSM(cfg)
    m.load_state_dict(st["model"])
    return m.to(device).eval(), cfg, st


def split_table(cfg: dict, only_cached: bool = True) -> tuple[pd.DataFrame, Path]:
    from datasets.metadata import build_split_table, check_leakage, load_manifest
    from datasets.preprocessing import cache_dir
    from facevitals.config import FrontEndConfig
    P = {k: REPO / v for k, v in cfg["paths"].items()}
    t = build_split_table(load_manifest(P["manifest"]), P["splits"], cfg["data"]["val_fold"])
    check_leakage(t)
    cdir = cache_dir(P["cache_root"], asdict(FrontEndConfig()))
    if only_cached:
        have = {p.stem for p in cdir.glob("*.npz")}
        t = t[t.video_id.isin(have)].reset_index(drop=True)
    return t, cdir


def make_windows(cfg: dict, table: pd.DataFrame, cdir: Path, split: str, stride_s: float | None = None):
    from datasets.dataset import HRWindowDataset, VideoStore
    d = cfg["data"]
    ids = table[table.split == split].video_id.tolist()
    store = VideoStore(cdir, ids, d["fs"])
    return HRWindowDataset(store, table, d["win_s"], stride_s or d["stride_s"], train=False), store
