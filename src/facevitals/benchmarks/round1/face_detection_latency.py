"""Face detector latency benchmark (same command on the Mac and the Raspberry Pi).

Run::

    python -m facevitals.benchmarks.round1.face_detection_latency --frames 40 --repeats 3

Frames are decoded into memory first (decoding is not timed), from a few SRMC train-split clips
of different native resolutions. Detectors are timed interleaved (frame by frame, rotating
order) so background load affects all equally. Each ``detect()`` call includes the resize to
the detector input (``--max-side``), as in the runtime. Warm-up calls are discarded. Prints a
table and writes ``outputs/benchmarks/face_detection_latency/<run_id>.json``.
Run on an otherwise idle machine; report the machine with the numbers.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from facevitals.acquisition import VideoFileSource
from facevitals.benchmarks.round1.face_detection import clip_factors
from facevitals.datasets.records import read_manifest
from facevitals.datasets.splits import read_splits
from facevitals.vision.detectors import DETECTORS, create_detector

WARMUP = 5


def _frames(manifest: Path, splits: Path, data_root: Path, n: int) -> dict[str, list[np.ndarray]]:
    """n frames (spread over the first 30 s) from one train clip per resolution class."""
    _, assignment = read_splits(splits)
    rows = [r for r in read_manifest(manifest) if r["dataset"] == "srmc" and r["included"] == "True"
            and assignment.get(r["group_id"]) == "train"]
    picked: dict[str, dict] = {}
    for r in sorted(rows, key=lambda r: r["clip_id"]):
        res = clip_factors(r)["resolution"]
        if res not in picked and r["task"] == "Resting":
            picked[res] = r
    out: dict[str, list[np.ndarray]] = {}
    for res, r in sorted(picked.items()):
        frames, step, next_t = [], 30.0 / n, 0.0
        with VideoFileSource(data_root / r["video_path"], end_s=30.0) as src:
            for f in src:
                if f.timestamp_s >= next_t:
                    frames.append(f.rgb)
                    next_t += step
                if len(frames) >= n:
                    break
        out[f"{res} ({frames[0].shape[1]}x{frames[0].shape[0]})"] = frames
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Face detector latency benchmark.")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--data-root", type=Path, default=Path("datasets/raw/FaceVitals"))
    p.add_argument("--frames", type=int, default=40, help="frames per resolution class")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--max-side", type=int, default=320)
    p.add_argument("--detectors", nargs="+", default=list(DETECTORS))
    p.add_argument("--out-dir", type=Path, default=Path("outputs/benchmarks/face_detection_latency"))
    a = p.parse_args(argv)

    sets = _frames(a.manifest, a.splits, a.data_root, a.frames)
    dets = {n: create_detector(n, a.max_side) for n in a.detectors}
    warm = next(iter(sets.values()))[0]
    for d in dets.values():
        for _ in range(WARMUP):
            d.detect(warm)

    results: dict[str, dict[str, list[float]]] = {s: {n: [] for n in dets} for s in sets}
    names = list(dets)
    for _ in range(a.repeats):
        for s, frames in sets.items():
            for i, rgb in enumerate(frames):
                for n in names[i % len(names):] + names[:i % len(names)]:  # rotate order
                    t = time.perf_counter()
                    dets[n].detect(rgb)
                    results[s][n].append((time.perf_counter() - t) * 1e3)
    for d in dets.values():
        d.close()

    machine = {"platform": platform.platform(), "machine": platform.machine(),
               "processor": platform.processor(), "cpus": os.cpu_count(),
               "python": platform.python_version(), "opencv": cv2.__version__,
               "opencv_threads": cv2.getNumThreads()}
    rows = []
    print(f"\nMachine: {machine['platform']} ({machine['cpus']} CPUs), detector input {a.max_side} px, "
          f"{a.frames} frames x {a.repeats} repeats per resolution\n")
    print(f"{'input':24s} {'detector':10s} {'median ms':>10s} {'p95 ms':>8s} {'max fps':>8s}")
    for s in sets:
        for n in names:
            v = np.asarray(results[s][n])
            row = {"input": s, "detector": n, "n": int(v.size), "median_ms": float(np.median(v)),
                   "p95_ms": float(np.percentile(v, 95)), "mean_ms": float(v.mean())}
            rows.append(row)
            print(f"{s:24s} {n:10s} {row['median_ms']:10.2f} {row['p95_ms']:8.2f} "
                  f"{1000 / row['median_ms']:8.0f}")
        print()
    a.out_dir.mkdir(parents=True, exist_ok=True)
    out = a.out_dir / f"{datetime.now():%Y%m%d-%H%M%S}.json"
    out.write_text(json.dumps({"machine": machine, "args": {k: str(v) for k, v in vars(a).items()},
                               "detectors": {n: d.info() for n, d in dets.items()}, "results": rows},
                              indent=2, default=str))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
