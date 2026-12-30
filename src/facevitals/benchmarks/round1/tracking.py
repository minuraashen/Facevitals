"""Tracker comparison on real clips: A Kalman+Hungarian, B IoU, C KLT (detect every 1/3/5 frames).

Run::

    python -m facevitals.benchmarks.round1.tracking

Same frames and the same cached MediaPipe detections feed every variant (one decode pass).

Part 1, single-person clips (SRMC train split, same selection as the detector comparison,
first ``max_duration_s`` s at full frame rate). Every target ID change is a failure
(fragmentation); also time to lock, % of frames after lock with a target box, lost events,
box jitter and, for KLT frames without a detector run, IoU of the flow box with the detector
box on the same frame (drift).

Part 2, two-person composites (``simulated``; built in memory, never saved): two train clips
side by side (480 x 480 panels). Scenarios: ``enter`` (bystander appears at 6 s), the same with
sides swapped, and ``smaller_bystander`` (both from the start, bystander at 0.6 scale; the
largest-central policy must pick the true target). Correct-target % = target boxes inside the
true target's panel; any lock on the bystander is a failure.

Outputs: ``outputs/benchmarks/tracking/<run_id>/`` (``single.csv``, ``composites.csv``,
``run_meta.json``; no images).
"""

from __future__ import annotations

import argparse
import csv
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

from facevitals.acquisition import VideoFileSource
from facevitals.benchmarks.round1.face_detection import _git_state, _sha256, select_clips
from facevitals.contracts import Frame
from facevitals.datasets.records import read_manifest
from facevitals.datasets.splits import read_splits
from facevitals.vision.detectors import create_detector
from facevitals.vision.frontend import FaceFrontend
from facevitals.vision.target import TargetSelector, TargetState
from facevitals.vision.tracking import create_tracker, iou_xywh

VARIANTS = {  # name -> (tracker, detect_every_n)
    "A_kalman": ("kalman", 1),
    "B_iou": ("iou", 1),
    "C_klt_n1": ("klt", 1),
    "C_klt_n3": ("klt", 3),
    "C_klt_n5": ("klt", 5),
}
PANEL = 480


def _frontends(detector) -> dict[str, FaceFrontend]:
    return {v: FaceFrontend(detector, create_tracker(t), TargetSelector(), n) for v, (t, n) in VARIANTS.items()}


class _Stats:
    """Per-variant accumulator for one sequence."""

    def __init__(self):
        self.n = 0
        self.lock_t = None
        self.after_lock = 0
        self.with_box = 0
        self.ids: list[int] = []
        self.lost_events = 0
        self.prev_state = None
        self.prev_box = None
        self.jitter: list[float] = []
        self.flow_iou: list[float] = []
        self.track_ms: list[float] = []
        self.final_state = None
        self.correct = 0
        self.wrong = 0
        self.two_face = 0

    def add(self, r, t0: float, kept_boxes, truth=None):
        self.n += 1
        self.two_face += len(r.tracks) >= 2
        self.track_ms.append(r.ms.get("track", 0.0))
        if r.target_state == TargetState.LOCKED and self.lock_t is None:
            self.lock_t = r.timestamp_s - t0
        if r.target_state == TargetState.LOST and self.prev_state != TargetState.LOST:
            self.lost_events += 1
        self.prev_state = self.final_state = r.target_state
        if self.lock_t is not None:
            self.after_lock += 1
        if r.target_id is not None and (not self.ids or self.ids[-1] != r.target_id):
            self.ids.append(r.target_id)
        if r.target is None:
            self.prev_box = None
            return
        b = r.target.bbox_xywh
        self.with_box += 1
        if self.prev_box is not None:
            pb = self.prev_box
            self.jitter.append(np.hypot(b[0] + b[2] / 2 - pb[0] - pb[2] / 2,
                                        b[1] + b[3] / 2 - pb[1] - pb[3] / 2) / b[2])
        self.prev_box = b
        if not r.detector_ran and kept_boxes:
            self.flow_iou.append(max(iou_xywh(b, k) for k in kept_boxes))
        if truth is not None:
            x0, x1 = truth
            cx = b[0] + b[2] / 2
            self.correct += x0 <= cx < x1
            self.wrong += not (x0 <= cx < x1)

    def row(self) -> dict:
        def med(v):
            return float(np.median(v)) if v else float("nan")

        return {
            "frames": self.n, "time_to_lock_s": self.lock_t if self.lock_t is not None else float("nan"),
            "target_box_pct_after_lock": 100 * self.with_box / self.after_lock if self.after_lock else 0.0,
            "target_id_changes": max(0, len(self.ids) - 1), "lost_events": self.lost_events,
            "final_state": self.final_state.value if self.final_state else "",
            "jitter_pct_median": 100 * med(self.jitter),
            "flow_iou_median": med(self.flow_iou),
            "flow_iou_p10": float(np.percentile(self.flow_iou, 10)) if self.flow_iou else float("nan"),
            "track_ms_median": med(self.track_ms),
            "track_ms_p95": float(np.percentile(self.track_ms, 95)) if self.track_ms else float("nan"),
            "correct_target_pct": (100 * self.correct / (self.correct + self.wrong)
                                   if self.correct + self.wrong else float("nan")),
            "bystander_boxes": self.wrong,
            "two_faces_tracked_pct": 100 * self.two_face / self.n if self.n else 0.0,
        }


def _run_sequence(frames_iter, detector, det_ms: list[float], truth=None) -> dict[str, dict]:
    fes = _frontends(detector)
    stats = {v: _Stats() for v in fes}
    t0 = None
    for frame in frames_iter:
        if t0 is None:
            t0 = frame.timestamp_s
        t = time.perf_counter()
        dets = detector.detect(frame.rgb)
        det_ms.append((time.perf_counter() - t) * 1e3)
        kept = [d for d in dets if d.score >= detector.default_threshold]
        boxes = [d.bbox_xywh for d in kept]
        for v, fe in fes.items():
            stats[v].add(fe.process(frame, detections=dets), t0, boxes, truth)
    return {v: s.row() for v, s in stats.items()}


def _panel(rgb: np.ndarray, scale: float = 1.0) -> np.ndarray:
    h, w = rgb.shape[:2]
    s = PANEL / h * scale
    img = cv2.resize(rgb, (max(1, round(w * s)), max(1, round(h * s))), interpolation=cv2.INTER_AREA)
    out = np.full((PANEL, PANEL, 3), 128, np.uint8)
    iw = img.shape[1]
    cx0 = max(0, (iw - PANEL) // 2)
    crop = img[:, cx0:cx0 + PANEL]
    y0, x0 = (PANEL - crop.shape[0]) // 2, (PANEL - crop.shape[1]) // 2
    out[y0:y0 + crop.shape[0], x0:x0 + crop.shape[1]] = crop
    return out


def _composite_frames(target_path: Path, bystander_path: Path, scenario: str, duration_s: float):
    """Yield composite Frames; truth = target panel x-range."""
    enter_s = 6.0 if scenario.startswith("enter") else 0.0
    by_scale = 0.6 if scenario == "smaller_bystander" else 1.0
    target_left = scenario != "enter_swapped"
    with VideoFileSource(target_path, end_s=duration_s) as ts, VideoFileSource(bystander_path) as bs:
        b_iter = iter(bs)
        blank = np.full((PANEL, PANEL, 3), 128, np.uint8)
        for i, f in enumerate(ts):
            tp = _panel(f.rgb)
            if f.timestamp_s >= enter_s:
                bf = next(b_iter, None)
                bp = _panel(bf.rgb, by_scale) if bf is not None else blank
            else:
                bp = blank
            canvas = np.hstack([tp, bp] if target_left else [bp, tp])
            yield Frame(rgb=canvas, timestamp_s=f.timestamp_s, sequence_id=i, source_id="composite")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Tracker comparison (A/B/C).")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--data-root", type=Path, default=Path("datasets/raw/FaceVitals"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/tracking"))
    p.add_argument("--n-clips", type=int, default=30)
    p.add_argument("--max-duration-s", type=float, default=30.0)
    p.add_argument("--n-pairs", type=int, default=6)
    p.add_argument("--composite-s", type=float, default=20.0)
    p.add_argument("--detector", default="mediapipe")
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)

    _, assignment = read_splits(a.splits)
    rows = [r for r in read_manifest(a.manifest) if r["dataset"] == "srmc" and r["included"] == "True"
            and assignment.get(r["group_id"]) == "train"]
    clips = select_clips(rows, a.n_clips, a.seed)
    out = a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    detector = create_detector(a.detector)
    det_ms: list[float] = []
    t_start = time.time()

    single = []
    for i, c in enumerate(clips, 1):
        with VideoFileSource(a.data_root / c["video_path"], end_s=a.max_duration_s) as src:
            res = _run_sequence(src, detector, det_ms)
        for v, r in res.items():
            single.append({"clip_id": c["clip_id"], "variant": v, **r})
        print(f"[single {i}/{len(clips)}] {c['clip_id']} {time.time() - t_start:.0f} s", file=sys.stderr, flush=True)

    small = [c for c in clips if max(int(float(c["width"])), int(float(c["height"]))) <= 1920]
    pairs = [(small[2 * k], small[2 * k + 1]) for k in range(min(a.n_pairs, len(small) // 2))]
    comps = []
    for k, (tc, bc) in enumerate(pairs, 1):
        for scen in ("enter", "enter_swapped", "smaller_bystander"):
            truth = (0, PANEL) if scen != "enter_swapped" else (PANEL, 2 * PANEL)
            frames = _composite_frames(a.data_root / tc["video_path"], a.data_root / bc["video_path"],
                                       scen, a.composite_s)
            res = _run_sequence(frames, detector, det_ms, truth)
            for v, r in res.items():
                comps.append({"target_clip": tc["clip_id"], "bystander_clip": bc["clip_id"],
                              "scenario": scen, "variant": v, **r})
        print(f"[composite pair {k}/{len(pairs)}] {time.time() - t_start:.0f} s", file=sys.stderr, flush=True)

    for name, rows_out in (("single.csv", single), ("composites.csv", comps)):
        with (out / name).open("w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows_out[0]))
            w.writeheader()
            w.writerows(rows_out)
    meta = {"run_id": out.name, "args": {k: str(v) for k, v in vars(a).items()}, "variants": VARIANTS,
            "detector": detector.info(), "detect_ms_median": float(np.median(det_ms)),
            "data": {"manifest_sha256": _sha256(a.manifest), "splits_sha256": _sha256(a.splits)},
            "software": {"python": platform.python_version(), "opencv": cv2.__version__,
                         "platform": platform.platform()},
            "git": _git_state(), "elapsed_s": round(time.time() - t_start, 1)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    detector.close()
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
