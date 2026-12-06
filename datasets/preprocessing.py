"""Persistent, versioned video preprocessing cache for RepPhys-SSM.

One decode per video through the repository front end (MediaPipe landmarks tracked between detections,
skin-gated regional RGB means). A per-frame callback additionally stores the 36x36 face crop, the 36x36
skin/visibility mask and cheap quality indicators, so nothing is detected, resized or normalised twice.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import time
import traceback
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("GLOG_minloglevel", "2")

CACHE_FORMAT = "repphys-v1"
CROP = 36
REQUIRED_KEYS = ("t", "rgb", "cnt", "motion", "box", "face_ok", "crops", "skin", "sat", "luma", "names")


def cache_key(front_cfg: dict, crop: int = CROP) -> str:
    blob = json.dumps({"fmt": CACHE_FORMAT, "crop": crop, "front": front_cfg}, sort_keys=True, default=str)
    return hashlib.sha1(blob.encode()).hexdigest()[:10]


def cache_dir(root: str | Path, front_cfg: dict, crop: int = CROP) -> Path:
    return Path(root) / cache_key(front_cfg, crop)


def verify_cache_file(path: str | Path) -> tuple[bool, str]:
    """Open every array (CRC check inside the zip) and test shape consistency."""
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
            if bad:
                return False, f"corrupt member {bad}"
        d = np.load(path, allow_pickle=False)
        missing = [k for k in REQUIRED_KEYS if k not in d.files]
        if missing:
            return False, f"missing {missing}"
        n = len(d["t"])
        if n < 2 or len(d["crops"]) != n or len(d["skin"]) != n or len(d["rgb"]) != n:
            return False, f"inconsistent lengths n={n}"
        if d["crops"].shape[1:] != (CROP, CROP, 3):
            return False, "bad crop shape"
        return True, "ok"
    except Exception as e:
        return False, f"{type(e).__name__}: {e}"


def _skin_mask36(L: np.ndarray, box: tuple, crop: int) -> np.ndarray:
    import cv2
    from facevitals.roi import HOLES, OVAL
    x0, y0, fw, fh = box
    Lc = np.round((L - [x0, y0]) * [crop / max(fw, 1), crop / max(fh, 1)]).astype(np.int32)
    m = np.zeros((crop, crop), np.uint8)
    cv2.fillPoly(m, [Lc[OVAL]], 1)
    for idx in HOLES.values():
        cv2.fillPoly(m, [Lc[idx]], 0)
    return m


def process_video(path: str, out_path: str, front_cfg_dict: dict, crop: int = CROP) -> dict:
    """Run the front end once and write the cache atomically. Returns a status record."""
    import cv2
    cv2.setNumThreads(1)
    from facevitals.config import Config, FrontEndConfig
    from facevitals.extract import extract

    cfg = Config()
    cfg.front = FrontEndConfig(**front_cfg_dict)
    crops, skins, sats, lumas = [], [], [], []

    def on_frame(frame, t, L, box):
        if L is None or box is None or box[2] < 8 or box[3] < 8:
            crops.append(np.zeros((crop, crop, 3), np.uint8)); skins.append(np.zeros((crop, crop), np.uint8))
            sats.append(np.nan); lumas.append(np.nan)
            return
        x0, y0, fw, fh = (int(v) for v in box)
        patch = frame[y0:y0 + fh, x0:x0 + fw]
        small = cv2.resize(patch, (crop, crop), interpolation=cv2.INTER_AREA)
        crops.append(np.ascontiguousarray(small[..., ::-1]))
        skins.append(_skin_mask36(L, (x0, y0, fw, fh), crop))
        sats.append(float(((small.max(2) >= 250) | (small.min(2) <= 2)).mean()))
        lumas.append(float(small.mean()))

    t0 = time.time()
    tr = extract(path, "base", cfg, on_frame=on_frame)
    a = tr.arrays()
    n = len(a["t"])
    if len(crops) != n:
        raise RuntimeError(f"callback/trace length mismatch {len(crops)} vs {n}")
    meta = dict(tr.meta, cache_format=CACHE_FORMAT, crop=crop, front=front_cfg_dict, secs=round(time.time() - t0, 2),
                src_size=os.path.getsize(path))
    tmp = out_path + ".tmp.npz"
    np.savez_compressed(tmp, **a, crops=np.stack(crops), skin=np.stack(skins).astype(np.uint8),
                        sat=np.array(sats, np.float32), luma=np.array(lumas, np.float32),
                        meta=np.array([json.dumps(meta, default=str)]))
    ok, why = verify_cache_file(tmp)
    if not ok:
        os.remove(tmp)
        raise RuntimeError(f"cache verification failed: {why}")
    os.replace(tmp, out_path)
    return dict(frames=n, face_ok=float(np.mean(a["face_ok"])), secs=meta["secs"])


def _job(path, out, vid, front_cfg_dict, crop):
    try:
        r = process_video(path, out, front_cfg_dict, crop)
        return dict(video_id=vid, status="ok", **r)
    except Exception as e:
        return dict(video_id=vid, status="failed", error=f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])


def build_cache(manifest_csv: str | Path, root: str | Path, workers: int = 8, ids: list[str] | None = None,
                front_cfg: dict | None = None, failure_log: str | Path | None = None, crop: int = CROP) -> dict:
    """Preprocess every manifest video that has no valid cache yet. Resumable and idempotent."""
    import pandas as pd
    from tqdm import tqdm
    from facevitals.config import FrontEndConfig

    front = front_cfg or asdict(FrontEndConfig())
    out_dir = cache_dir(root, front, crop)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps({"fmt": CACHE_FORMAT, "crop": crop, "front": front}, indent=1))
    m = pd.read_csv(manifest_csv)
    m = m[m.has_video == 1]
    if ids:
        m = m[m.video_id.isin(ids)]
    todo = []
    for r in m.itertuples():
        out = out_dir / f"{r.video_id}.npz"
        if out.exists() and verify_cache_file(out)[0]:
            continue
        if out.exists():
            out.unlink()
        todo.append((str(REPO / "Dataset" / r.path), str(out), r.video_id))
    # heaviest (largest) files first for better load balance
    todo.sort(key=lambda x: -os.path.getsize(x[0]))
    results = []
    if todo:
        with ProcessPoolExecutor(workers) as ex:
            futs = [ex.submit(_job, p, o, v, front, crop) for p, o, v in todo]
            for f in tqdm(as_completed(futs), total=len(futs), desc="preprocess"):
                results.append(f.result())
    failed = [r for r in results if r["status"] != "ok"]
    if failure_log and failed:
        Path(failure_log).parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(failed).to_csv(failure_log, index=False)
    return dict(dir=str(out_dir), n_total=len(m), n_processed=len(results), n_failed=len(failed),
                n_cached_before=len(m) - len(todo))


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default=str(REPO / "Dataset" / "subjects_manifest.csv"))
    ap.add_argument("--cache", default=str(REPO / "cache" / "repphys"))
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--ids", nargs="*")
    ap.add_argument("--failure-log", default=str(REPO / "results" / "audit" / "preprocess_failures.csv"))
    a = ap.parse_args()
    print(json.dumps(build_cache(a.manifest, a.cache, a.workers, a.ids, failure_log=a.failure_log), indent=1))
