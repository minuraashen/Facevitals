"""Landmark comparison: A MediaPipe 478, B dlib 68, C detector keypoints + fixed geometry.

Stage 1, crop margin (baseline frames only)::

    python -m facevitals.benchmarks.round1.landmarks --margin-scan

Runs A and B with a generous crop and measures, per side, how far the landmarks reach beyond
the target box (fraction of box width/height). The crop margin is the 99th percentile per side,
rounded up to 0.05 (every landmark inside the crop on >= 99 % of frames).

Stage 2, comparison::

    python -m facevitals.benchmarks.round1.landmarks --margin L T R B

Same SRMC train clips as the detector comparison, first ``max_duration_s`` s at full frame rate,
conditions baseline / C4 VGA / C4 QVGA / C1. The target box and keypoints come from the
frontend (MediaPipe detector + Kalman tracker); all three landmark options get the identical
box. No landmark ground truth exists, so the metrics are:

* success: % of target frames with landmarks;
* jitter: per region (forehead, cheeks) the polygon centroid's frame-to-frame shake after
  removing slow motion (residual from a 0.3 s running median), % of box height, separately
  for Resting (still) clips;
* agreement: polygon IoU per region between options, eye-centre distance;
* side check: the subject's left cheek on the subject's left-eye side, measured along the eye
  line (valid for tilted heads);
* ms per frame.

Outputs ``outputs/benchmarks/landmarks/<run_id>/`` (CSV + JSON; no images).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from collections import defaultdict
from datetime import datetime
from itertools import combinations
from pathlib import Path

import cv2
import numpy as np
from scipy.ndimage import median_filter

from facevitals.acquisition import VideoFileSource
from facevitals.benchmarks.round1.face_detection import _git_state, _sha256, select_clips
from facevitals.contracts import Frame
from facevitals.datasets.records import read_manifest
from facevitals.datasets.splits import read_splits
from facevitals.degradation.simulate import low_light, resize_c4
from facevitals.vision.detectors import create_detector
from facevitals.vision.frontend import FaceFrontend
from facevitals.vision.landmarks import REGIONS, CropMargin, _anchors, create_landmark_model
from facevitals.vision.target import TargetSelector
from facevitals.vision.tracking import create_tracker

MODELS = ("mediapipe", "dlib", "keypoints")
CONDITIONS = ("baseline", "c4_vga", "c4_qvga", "c1_low")


def _apply(cond: str, rgb: np.ndarray, rng) -> np.ndarray:
    if cond == "c4_vga":
        return resize_c4(rgb, "vga")[0]
    if cond == "c4_qvga":
        return resize_c4(rgb, "qvga")[0]
    if cond == "c1_low":
        return low_light(rgb, rng=rng)
    return rgb


def _poly_iou(a: np.ndarray, b: np.ndarray, res: int = 128) -> float:
    lo = np.minimum(a.min(0), b.min(0))
    hi = np.maximum(a.max(0), b.max(0))
    s = (res - 1) / max(float((hi - lo).max()), 1e-6)
    ma, mb = np.zeros((res, res), np.uint8), np.zeros((res, res), np.uint8)
    cv2.fillPoly(ma, [np.round((a - lo) * s).astype(np.int32)], 1)
    cv2.fillPoly(mb, [np.round((b - lo) * s).astype(np.int32)], 1)
    union = int((ma | mb).sum())
    return float((ma & mb).sum() / union) if union else 0.0


def _jitter(track: list) -> float:
    """track: list of (centroid xy or None, box_h). Median residual / box height over runs."""
    res, run = [], []

    def flush():
        if len(run) >= 9:
            c = np.array([r[0] for r in run])
            smooth = np.stack([median_filter(c[:, k], size=9, mode="nearest") for k in range(2)], 1)
            res.extend(np.linalg.norm(c - smooth, axis=1) / np.array([r[1] for r in run]))
        run.clear()

    for item in track:
        if item[0] is None:
            flush()
        else:
            run.append(item)
    flush()
    return 100 * float(np.median(res)) if res else float("nan")


def _frames(clip_path: Path, max_s: float):
    with VideoFileSource(clip_path, end_s=max_s) as src:
        yield from src


def _clips(a) -> list[dict]:
    _, assignment = read_splits(a.splits)
    rows = [r for r in read_manifest(a.manifest) if r["dataset"] == "srmc" and r["included"] == "True"
            and assignment.get(r["group_id"]) == "train"]
    return select_clips(rows, a.n_clips, a.seed)


def margin_scan(a, out: Path) -> dict:
    detector = create_detector("mediapipe")
    wide = CropMargin(0.7, 0.9, 0.7, 0.5)
    models = {m: create_landmark_model(m, wide) for m in ("mediapipe", "dlib")}
    need = defaultdict(list)  # (model, side) -> required margin per frame
    fails = defaultdict(int)
    n = 0
    for i, c in enumerate(_clips(a), 1):
        fe = FaceFrontend(detector, create_tracker("kalman"), TargetSelector())
        for k, f in enumerate(_frames(a.data_root / c["video_path"], a.max_duration_s)):
            r = fe.process(f)
            if r.target is None or k % 5:
                continue
            n += 1
            x, y, w, h = r.target.bbox_xywh
            for name, mdl in models.items():
                lm = mdl.fit(f.rgb, r.target.bbox_xywh)
                if lm is None:
                    fails[name] += 1
                    continue
                p = lm.points
                if name == "dlib":  # dlib has no forehead points: use its forehead polygon too
                    p = np.vstack([p, lm.polygons()["forehead"]])
                p = p[(p[:, 0] >= 0) & (p[:, 0] < f.width) & (p[:, 1] >= 0) & (p[:, 1] < f.height)]
                need[name, "left"].append(max(0.0, (x - p[:, 0].min()) / w))
                need[name, "right"].append(max(0.0, (p[:, 0].max() - x - w) / w))
                need[name, "top"].append(max(0.0, (y - p[:, 1].min()) / h))
                need[name, "bottom"].append(max(0.0, (p[:, 1].max() - y - h) / h))
        print(f"[margin {i}/{a.n_clips}] {c['clip_id']}", file=sys.stderr, flush=True)
    summary = {"frames": n, "failures": dict(fails), "sides": {}}
    for (name, side), v in sorted(need.items()):
        summary["sides"][f"{name}_{side}"] = {
            "median": float(np.median(v)), "p95": float(np.percentile(v, 95)),
            "p99": float(np.percentile(v, 99)), "max": float(np.max(v))}
    rec = {}
    for side in ("left", "top", "right", "bottom"):
        p99 = max(summary["sides"][f"{m}_{side}"]["p99"] for m in models)
        rec[side] = float(np.ceil(p99 / 0.05 - 1e-9) * 0.05)
    summary["recommended_margin"] = rec
    (out / "margin.json").write_text(json.dumps(summary, indent=2))
    for m in models.values():
        m.close()
    detector.close()
    return summary


def compare(a, out: Path, margin: CropMargin) -> None:
    detector = create_detector("mediapipe")
    models = {m: create_landmark_model(m, margin) for m in MODELS}
    rng = np.random.default_rng(a.seed)
    per_rows, agree_rows = [], []
    clips = _clips(a)
    for i, c in enumerate(clips, 1):
        frames = list(_frames(a.data_root / c["video_path"], a.max_duration_s))
        for cond in CONDITIONS:
            fe = FaceFrontend(detector, create_tracker("kalman"), TargetSelector())
            st = {m: {"ok": 0, "ms": [], "side": [], "track": {g: [] for g in REGIONS}} for m in MODELS}
            ag = defaultdict(list)
            n_target = 0
            for k, f0 in enumerate(frames):
                rgb = _apply(cond, f0.rgb, rng)
                f = Frame(rgb=rgb, timestamp_s=f0.timestamp_s, sequence_id=f0.sequence_id, source_id=f0.source_id)
                r = fe.process(f)
                if r.target is None:
                    for m in MODELS:
                        for g in REGIONS:
                            st[m]["track"][g].append((None, 0))
                    continue
                n_target += 1
                box, kp = r.target.bbox_xywh, r.target.landmarks_xy
                polys, anchors = {}, {}
                for m, mdl in models.items():
                    lm = mdl.fit(rgb, box, kp)
                    pg = lm.polygons() if lm is not None else None
                    s = st[m]
                    if pg is None:
                        for g in REGIONS:
                            s["track"][g].append((None, 0))
                        continue
                    s["ok"] += 1
                    s["ms"].append(lm.ms)
                    polys[m], anchors[m] = pg, _anchors(lm.points, lm.scheme)
                    re, le = anchors[m][0], anchors[m][1]
                    # along the eye line (works for tilted heads): left cheek on the left-eye side
                    s["side"].append(float(np.dot(pg["left_cheek"].mean(0) - (re + le) / 2, le - re)) > 0)
                    for g in REGIONS:
                        s["track"][g].append((pg[g].mean(0), box[3]))
                if k % 5 == 0:
                    for m1, m2 in combinations(MODELS, 2):
                        if m1 in polys and m2 in polys:
                            iod = np.linalg.norm(anchors[m1][1] - anchors[m1][0])
                            for g in REGIONS:
                                ag[m1, m2, g].append(_poly_iou(polys[m1][g], polys[m2][g]))
                            ag[m1, m2, "eye"].append((np.linalg.norm(anchors[m1][0] - anchors[m2][0])
                                                      + np.linalg.norm(anchors[m1][1] - anchors[m2][1])) / 2 / iod)
            for m in MODELS:
                s = st[m]
                per_rows.append({
                    "clip_id": c["clip_id"], "task": c["task"], "condition": cond, "model": m,
                    "target_frames": n_target, "success_pct": 100 * s["ok"] / n_target if n_target else float("nan"),
                    **{f"jitter_{g}_pct": _jitter(s["track"][g]) for g in REGIONS},
                    "side_ok_pct": 100 * float(np.mean(s["side"])) if s["side"] else float("nan"),
                    "ms_median": float(np.median(s["ms"])) if s["ms"] else float("nan"),
                    "ms_p95": float(np.percentile(s["ms"], 95)) if s["ms"] else float("nan"),
                })
            for m1, m2 in combinations(MODELS, 2):
                if ag[m1, m2, "eye"]:
                    agree_rows.append({"clip_id": c["clip_id"], "condition": cond, "pair": f"{m1}-{m2}",
                                       **{f"iou_{g}": float(np.median(ag[m1, m2, g])) for g in REGIONS},
                                       "eye_dist_iod": float(np.median(ag[m1, m2, "eye"]))})
        print(f"[compare {i}/{len(clips)}] {c['clip_id']}", file=sys.stderr, flush=True)
    for name, rows in (("per_model.csv", per_rows), ("agreement.csv", agree_rows)):
        with (out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
    (out / "models.json").write_text(json.dumps({m: mdl.info() for m, mdl in models.items()}, indent=2, default=str))
    for mdl in models.values():
        mdl.close()
    detector.close()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Landmark comparison (A MediaPipe / B dlib / C keypoints).")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--data-root", type=Path, default=Path("datasets/raw/FaceVitals"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/landmarks"))
    p.add_argument("--n-clips", type=int, default=30)
    p.add_argument("--max-duration-s", type=float, default=10.0)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--margin-scan", action="store_true")
    p.add_argument("--margin", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"))
    a = p.parse_args(argv)
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + ("-margin" if a.margin_scan else ""))
    out.mkdir(parents=True)
    t0 = time.time()
    if a.margin_scan:
        s = margin_scan(a, out)
        print(json.dumps(s["recommended_margin"]), file=sys.stderr)
        margin = None
    else:
        margin = CropMargin(*a.margin) if a.margin else CropMargin()
        compare(a, out, margin)
    meta = {"run_id": out.name, "args": {k: str(v) for k, v in vars(a).items()},
            "margin": vars(margin) if margin else None,
            "data": {"manifest_sha256": _sha256(a.manifest), "splits_sha256": _sha256(a.splits)},
            "software": {"python": platform.python_version(), "opencv": cv2.__version__,
                         "numpy": np.__version__, "platform": platform.platform()},
            "git": _git_state(), "elapsed_s": round(time.time() - t0, 1)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
