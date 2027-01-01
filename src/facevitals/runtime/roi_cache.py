"""Save / load a clip's ``FrameRecord`` sequence (numbers only, no pixels) as ``.npz``.

Layout: ``<root>/<frontend_key>/<clip_id>.npz`` plus ``<root>/<frontend_key>/frontend.json``
(the settings, model hashes and code version the key was made from). Cache files are local
outputs (``outputs/`` is not in Git). A file is written to a temporary name and renamed, so an
interrupted run never leaves a half-written cache file.
"""

from __future__ import annotations

import json
import os
from collections.abc import Sequence
from pathlib import Path

import numpy as np

from facevitals.contracts import RoiId, RoiObservation
from facevitals.runtime.pipeline import FrameRecord

__all__ = ["cache_path", "load_records", "save_records", "write_key_description"]

FORMAT = "roi-cache-1"


def cache_path(root: Path, key: str, clip_id: str) -> Path:
    return Path(root) / key / f"{clip_id}.npz"


def write_key_description(root: Path, key: str, desc: dict) -> None:
    d = Path(root) / key
    d.mkdir(parents=True, exist_ok=True)
    f = d / "frontend.json"
    if not f.exists():
        f.write_text(json.dumps(desc, indent=2, sort_keys=True, default=str))


def save_records(path: Path, records: Sequence[FrameRecord], roi_ids: Sequence[RoiId], meta: dict | None = None) -> None:
    n, k = len(records), len(roi_ids)
    has = np.array([r.obs is not None for r in records], bool)
    mean, std = np.full((n, k, 3), np.nan), np.full((n, k, 3), np.nan)
    count, vis, valid = np.zeros((n, k), np.int64), np.zeros((n, k)), np.zeros((n, k), bool)
    motion = np.full(n, np.nan)
    for i, r in enumerate(records):
        if r.obs is None:
            continue
        o = r.obs
        if o.roi_ids != tuple(roi_ids):
            raise ValueError("ROI layout differs from the cache layout")
        mean[i], std[i], count[i], vis[i], valid[i] = o.mean_rgb, o.spatial_std_rgb, o.valid_pixel_count, o.visibility, o.valid
        motion[i] = np.nan if o.motion_px is None else o.motion_px
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez_compressed(
        tmp, format=FORMAT, meta=json.dumps(meta or {}, default=str), roi_ids=np.array([r.value for r in roi_ids]),
        t=np.array([r.timestamp_s for r in records], float), seq=np.array([r.sequence_id for r in records], np.int64),
        target_id=np.array([-1 if r.target_id is None else r.target_id for r in records], np.int64),
        obs_target_id=np.array([-1 if r.obs is None else r.obs.target_id for r in records], np.int64),
        epoch=np.array([r.epoch for r in records], np.int64), state=np.array([r.target_state for r in records]),
        has_obs=has, mean=mean, std=std, count=count, vis=vis, valid=valid, motion=motion)
    os.replace(tmp, path)


def load_records(path: Path) -> tuple[list[FrameRecord], dict]:
    with np.load(path, allow_pickle=False) as f:
        z = {k: f[k] for k in f.files}  # once: every f[k] unpacks the whole array again
    if str(z["format"]) != FORMAT:
        raise ValueError(f"{path}: unknown cache format {z['format']}")
    roi_ids = tuple(RoiId(str(r)) for r in z["roi_ids"])
    out = []
    for i in range(z["t"].size):
        obs = None
        if z["has_obs"][i]:
            m = z["motion"][i]
            obs = RoiObservation(int(z["obs_target_id"][i]), float(z["t"][i]), int(z["seq"][i]), roi_ids,
                                 z["mean"][i], z["std"][i], z["count"][i], z["vis"][i], z["valid"][i],
                                 None if np.isnan(m) else float(m))
        tid = int(z["target_id"][i])
        out.append(FrameRecord(float(z["t"][i]), int(z["seq"][i]), None if tid < 0 else tid,
                               int(z["epoch"][i]), str(z["state"][i]), obs))
    return out, json.loads(str(z["meta"]))
