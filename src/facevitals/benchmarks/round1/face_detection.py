"""Face detector comparison: run step (per-frame detections to CSV).

Run::

    python -m facevitals.benchmarks.round1.face_detection \
        --manifest datasets/manifests/manifest.csv --splits datasets/splits/srmc_v1.csv \
        --data-root datasets/raw/FaceVitals --n-clips 30

Protocol (``docs/archive/round1/ROUND1_WORKPLAN.md``): development data only (default: SRMC train split),
same frames for every detector, each detector at its library default, all candidates above a
low threshold recorded for threshold curves.

Frames per clip:

* ``sparse``: every ``1/fps`` s for the first ``max_duration_s`` s, under every condition
  (baseline, C4 VGA/QVGA, C1 low light; simulated, see ``facevitals.degradation.simulate``).
* ``burst``: every frame of ``burst_s`` s from the clip middle, baseline only (box jitter).

Outputs in ``outputs/benchmarks/face_detection/<run_id>/`` (ignored by Git; contains face
images, never publish): ``detections.csv``, ``clips.csv``, ``run_meta.json`` and JPEG
thumbnails in ``frames/`` for the visual report (every frame where any detector's count at
its default threshold differs from 1, plus every ``thumb_every``-th sparse frame).
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from facevitals.acquisition import VideoFileSource
from facevitals.datasets.records import read_manifest
from facevitals.datasets.splits import read_splits
from facevitals.degradation.simulate import C1_DEFAULT_GAIN, low_light, resize_c4
from facevitals.vision.detectors import FaceDetector, create_detector

__all__ = ["CONDITIONS", "apply_condition", "main", "select_clips"]

CONDITIONS = ("baseline", "c4_vga", "c4_qvga", "c1_low")
DETECTION_COLUMNS = ["clip_id", "condition", "frame_set", "frame_idx", "t_s", "native_w", "native_h",
                     "cond_w", "cond_h", "detector", "ms", "warmup", "rank", "x", "y", "w", "h",
                     "score", "keypoints"]
WARMUP_CALLS = 3
THUMB_MAX_SIDE = 480


# ---------------------------------------------------------------- clip selection


def clip_factors(row: dict[str, str]) -> dict[str, str]:
    w, h = int(float(row["width"] or 0)), int(float(row["height"] or 0))
    long_side = max(w, h)
    return {
        "lighting": row["lighting"] or "none",
        "skin_tone": row["skin_tone"] or "unknown",
        "motion": "resting" if row["task"] == "Resting" else "task",
        "resolution": "<=848" if long_side <= 848 else "1080p" if long_side <= 1920 else "4k",
        "rotated": "rotated" if (row["rotation_deg"] or "0") not in ("0", "") else "upright",
        "part": "AB" if row["subject_id"].startswith("S_AB") else "N",
    }


def select_clips(rows: list[dict[str, str]], n: int, seed: int = 2027,
                 max_per_group: int = 2) -> list[dict[str, str]]:
    """Greedy, deterministic selection covering every factor value, then balancing counts."""
    rng = random.Random(seed)
    pool = sorted(rows, key=lambda r: r["clip_id"])
    rng.shuffle(pool)
    counts: Counter = Counter()
    per_group: Counter = Counter()
    chosen: list[dict[str, str]] = []
    while len(chosen) < n:
        best, best_key = None, None
        for r in pool:
            if per_group[r["group_id"]] >= max_per_group:
                continue
            values = [(k, v) for k, v in clip_factors(r).items()]
            new = sum(counts[kv] == 0 for kv in values)
            key = (-new, sum(counts[kv] for kv in values))
            if best_key is None or key < best_key:
                best, best_key = r, key
        if best is None:
            break
        chosen.append(best)
        pool.remove(best)
        per_group[best["group_id"]] += 1
        counts.update(clip_factors(best).items())
    return chosen


# ---------------------------------------------------------------- conditions


def apply_condition(rgb: np.ndarray, condition: str, seed: int) -> tuple[np.ndarray, float]:
    """Return (image, scale relative to native)."""
    if condition == "baseline":
        return rgb, 1.0
    if condition == "c4_vga":
        return resize_c4(rgb, "vga")
    if condition == "c4_qvga":
        return resize_c4(rgb, "qvga")
    if condition == "c1_low":
        return low_light(rgb, C1_DEFAULT_GAIN, rng=np.random.default_rng(seed)), 1.0
    raise ValueError(f"unknown condition {condition!r}")


def _frame_seed(clip_id: str, frame_idx: int) -> int:
    return int.from_bytes(hashlib.sha256(f"{clip_id}:{frame_idx}".encode()).digest()[:4], "little")


# ---------------------------------------------------------------- run


@dataclass
class RunConfig:
    n_clips: int = 30
    fps: float = 2.0
    max_duration_s: float = 60.0
    burst_s: float = 3.0
    conditions: tuple[str, ...] = CONDITIONS
    detectors: tuple[str, ...] = ("haar", "yunet", "mediapipe")
    max_side: int = 320
    seed: int = 2027
    split: str = "train"
    thumb_every: int = 4


def _git_state() -> dict:
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                                check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _save_thumb(path: Path, rgb: np.ndarray) -> None:
    h, w = rgb.shape[:2]
    s = min(1.0, THUMB_MAX_SIDE / max(h, w))
    small = cv2.resize(rgb, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA) if s < 1 else rgb
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), cv2.cvtColor(small, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])


def _sample_frames(path: Path, cfg: RunConfig, duration_s: float | None):
    """Yield (frame_set, frame) for sparse and burst frames, single decode pass."""
    mid = (min(duration_s or 0.0, cfg.max_duration_s) or cfg.max_duration_s) / 2
    burst = (mid, mid + cfg.burst_s)
    end = max(cfg.max_duration_s, burst[1])
    next_t = None
    with VideoFileSource(path, end_s=end) as src:
        for f in src:
            if next_t is None:
                next_t = f.timestamp_s
            if f.timestamp_s >= next_t - 1e-6 and f.timestamp_s < cfg.max_duration_s:
                next_t += 1.0 / cfg.fps
                yield "sparse", f
            if burst[0] <= f.timestamp_s < burst[1]:
                yield "burst", f


def run(manifest: Path, splits: Path, data_root: Path, out_dir: Path, cfg: RunConfig) -> Path:
    rows = [r for r in read_manifest(manifest) if r["dataset"] == "srmc" and r["included"] == "True"]
    split_meta, assignment = read_splits(splits)
    rows = [r for r in rows if assignment.get(r["group_id"]) == cfg.split]
    clips = select_clips(rows, cfg.n_clips, cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=False)

    detectors: dict[str, FaceDetector] = {n: create_detector(n, cfg.max_side) for n in cfg.detectors}
    calls: Counter = Counter()
    meta = {
        "run_id": out_dir.name, "started": datetime.now().isoformat(timespec="seconds"),
        "command": sys.argv, "config": asdict(cfg), "data_root": str(data_root),
        "data": {"manifest": str(manifest), "manifest_sha256": _sha256(manifest),
                 "splits": str(splits), "splits_sha256": _sha256(splits),
                 "split_version": split_meta.get("split_version"), "split": cfg.split},
        "detectors": {n: d.info() for n, d in detectors.items()},
        "conditions": {"c1_low": {"gain": C1_DEFAULT_GAIN, "noise": "poisson (uint8 scale)"},
                       "c4_vga": "fit in 640x480, PIL bicubic", "c4_qvga": "fit in 320x240, PIL bicubic"},
        "software": {"python": platform.python_version(), "numpy": np.__version__,
                     "opencv": cv2.__version__, "platform": platform.platform(),
                     "machine": platform.machine(), "processor": platform.processor()},
        "git": _git_state(),
    }
    with (out_dir / "clips.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "video_path", *clip_factors(clips[0]).keys()] if clips else ["clip_id"])
        for c in clips:
            w.writerow([c["clip_id"], c["video_path"], *clip_factors(c).values()])

    t0 = time.time()
    with (out_dir / "detections.csv").open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=DETECTION_COLUMNS)
        writer.writeheader()
        for ci, clip in enumerate(clips, 1):
            duration = float(clip["duration_s"]) if clip["duration_s"] else None
            n_frames = 0
            sparse_count = 0
            for frame_set, frame in _sample_frames(data_root / clip["video_path"], cfg, duration):
                n_frames += 1
                conds = cfg.conditions if frame_set == "sparse" else ("baseline",)
                for cond in conds:
                    img, scale = apply_condition(frame.rgb, cond, _frame_seed(clip["clip_id"], frame.sequence_id))
                    any_odd = False
                    for name, det in detectors.items():
                        t = time.perf_counter()
                        found = det.detect(img)
                        ms = (time.perf_counter() - t) * 1e3
                        calls[name] += 1
                        base = {"clip_id": clip["clip_id"], "condition": cond, "frame_set": frame_set,
                                "frame_idx": frame.sequence_id, "t_s": f"{frame.timestamp_s:.4f}",
                                "native_w": frame.width, "native_h": frame.height,
                                "cond_w": img.shape[1], "cond_h": img.shape[0], "detector": name,
                                "ms": f"{ms:.3f}", "warmup": int(calls[name] <= WARMUP_CALLS)}
                        if not found:
                            writer.writerow({**base, "rank": -1})
                        for rank, d in enumerate(found):
                            x, y, w, h = (v / scale for v in d.bbox_xywh)
                            kp = "" if d.keypoints_xy is None else ";".join(
                                f"{a / scale:.1f}:{b / scale:.1f}" for a, b in d.keypoints_xy)
                            writer.writerow({**base, "rank": rank, "x": f"{x:.1f}", "y": f"{y:.1f}",
                                             "w": f"{w:.1f}", "h": f"{h:.1f}", "score": f"{d.score:.4f}",
                                             "keypoints": kp})
                        any_odd |= sum(d.score >= det.default_threshold for d in found) != 1
                    keep = any_odd or (frame_set == "sparse" and sparse_count % cfg.thumb_every == 0)
                    if keep and frame_set == "sparse":
                        _save_thumb(out_dir / "frames" / clip["clip_id"] / f"{cond}_{frame.sequence_id}.jpg", img)
                sparse_count += frame_set == "sparse"
            print(f"[{ci}/{len(clips)}] {clip['clip_id']}: {n_frames} frames, "
                  f"{time.time() - t0:.0f} s elapsed", file=sys.stderr, flush=True)
    for d in detectors.values():
        d.close()
    meta["finished"] = datetime.now().isoformat(timespec="seconds")
    meta["elapsed_s"] = round(time.time() - t0, 1)
    (out_dir / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    return out_dir


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Run the face detector comparison.")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--data-root", type=Path, default=Path("datasets/raw/FaceVitals"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/face_detection"))
    p.add_argument("--n-clips", type=int, default=30)
    p.add_argument("--fps", type=float, default=2.0)
    p.add_argument("--max-duration-s", type=float, default=60.0)
    p.add_argument("--detectors", nargs="+", default=["haar", "yunet", "mediapipe"])
    p.add_argument("--conditions", nargs="+", default=list(CONDITIONS))
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    if a.splits.name.startswith("srmc") is False:
        p.error("only SRMC splits are supported for now")
    cfg = RunConfig(n_clips=a.n_clips, fps=a.fps, max_duration_s=a.max_duration_s,
                    detectors=tuple(a.detectors), conditions=tuple(a.conditions), seed=a.seed)
    out = run(a.manifest, a.splits, a.data_root,
              a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S"), cfg)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
