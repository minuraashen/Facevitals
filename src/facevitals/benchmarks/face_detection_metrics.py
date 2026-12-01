"""Metrics for the face detector comparison (computed from ``detections.csv``).

No face-box ground truth exists for SRMC, so the metrics use what is known: every SRMC clip
shows exactly one person.

* detection rate: % of frames with >= 1 face at the detector's default threshold
* multi rate: % of frames with > 1 face (false positives, since one person is present)
* missed-while-others-agree: % of frames this detector misses although every other detector
  finds one face whose boxes overlap (IoU >= 0.5): a miss on a clearly visible face
* jitter (burst frames, full frame rate): frame-to-frame centre shift and width change of the
  top box, divided by box width (lower = steadier ROIs)
* agreement: IoU between detectors' top boxes on the same frame
* speed: ms per ``detect()`` call (includes the resize to the detector input), warm-up excluded
"""

from __future__ import annotations

import csv
import json
import math
from collections import defaultdict
from dataclasses import dataclass, field
from itertools import pairwise
from pathlib import Path

import numpy as np

__all__ = [
    "FrameResult",
    "agreement",
    "detection_rates",
    "iou",
    "jitter",
    "load_run",
    "speed",
    "threshold_curve",
]


@dataclass
class FrameResult:
    clip_id: str
    condition: str
    frame_set: str
    frame_idx: int
    t_s: float
    native_wh: tuple[int, int]
    detector: str
    ms: float
    warmup: bool
    scores: list[float] = field(default_factory=list)
    boxes: list[tuple[float, float, float, float]] = field(default_factory=list)

    def kept(self, threshold: float) -> list[int]:
        return [i for i, s in enumerate(self.scores) if s >= threshold]

    def top_box(self, threshold: float) -> tuple[float, float, float, float] | None:
        k = self.kept(threshold)
        return self.boxes[k[0]] if k else None  # rows are ordered by score


def load_run(run_dir: Path) -> tuple[dict, dict[str, dict[str, str]], list[FrameResult]]:
    """(run_meta, clip factors by clip_id, frame results)."""
    meta = json.loads((run_dir / "run_meta.json").read_text())
    with (run_dir / "clips.csv").open(newline="") as fh:
        clips = {r["clip_id"]: r for r in csv.DictReader(fh)}
    frames: dict[tuple, FrameResult] = {}
    with (run_dir / "detections.csv").open(newline="") as fh:
        for r in csv.DictReader(fh):
            key = (r["clip_id"], r["condition"], r["frame_set"], int(r["frame_idx"]), r["detector"])
            fr = frames.get(key)
            if fr is None:
                fr = frames[key] = FrameResult(
                    r["clip_id"], r["condition"], r["frame_set"], int(r["frame_idx"]), float(r["t_s"]),
                    (int(r["native_w"]), int(r["native_h"])), r["detector"], float(r["ms"]),
                    r["warmup"] == "1")
            if int(r["rank"]) >= 0:
                fr.scores.append(float(r["score"]))
                fr.boxes.append((float(r["x"]), float(r["y"]), float(r["w"]), float(r["h"])))
    return meta, clips, list(frames.values())


def default_thresholds(meta: dict) -> dict[str, float]:
    return {n: float(d["default_threshold"]) for n, d in meta["detectors"].items()}


def iou(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union > 0 else 0.0


def _by_frame(frames: list[FrameResult]) -> dict[tuple, dict[str, FrameResult]]:
    out: dict[tuple, dict[str, FrameResult]] = defaultdict(dict)
    for f in frames:
        out[(f.clip_id, f.condition, f.frame_set, f.frame_idx)][f.detector] = f
    return out


def _pct(num: int, den: int) -> float:
    return 100.0 * num / den if den else math.nan


def detection_rates(frames, thresholds, clips, factor: str | None = None,
                    frame_set: str = "sparse") -> list[dict]:
    """Rows: detector, condition, [factor value], n_frames, detected_pct, multi_pct,
    missed_while_others_agree_pct."""
    grouped = _by_frame([f for f in frames if f.frame_set == frame_set])
    acc: dict[tuple, list[int]] = defaultdict(lambda: [0, 0, 0, 0])
    for (clip, cond, _, _), per_det in grouped.items():
        level = clips[clip][factor] if factor else "all"
        tops = {d: fr.top_box(thresholds[d]) for d, fr in per_det.items()}
        for det, fr in per_det.items():
            n = len(fr.kept(thresholds[det]))
            others = [tops[o] for o in per_det if o != det]
            agree = all(o is not None for o in others) and len(others) > 0 and all(
                iou(a, b) >= 0.5 for i, a in enumerate(others) for b in others[i + 1:])
            a = acc[(det, cond, level)]
            a[0] += 1
            a[1] += n >= 1
            a[2] += n > 1
            a[3] += n == 0 and agree
    rows = []
    for (det, cond, level), (n, hit, multi, missed) in sorted(acc.items()):
        row = {"detector": det, "condition": cond, "n_frames": n, "detected_pct": _pct(hit, n),
               "multi_pct": _pct(multi, n), "missed_while_others_agree_pct": _pct(missed, n)}
        if factor:
            row = {"factor": factor, "level": level, **row}
        rows.append(row)
    return rows


def jitter(frames, thresholds) -> dict[str, dict[str, list[float]]]:
    """Per detector: per-clip median centre shift / width and |dw| / width on burst frames."""
    seq: dict[tuple, list[FrameResult]] = defaultdict(list)
    for f in frames:
        if f.frame_set == "burst":
            seq[(f.detector, f.clip_id)].append(f)
    out: dict[str, dict[str, list[float]]] = defaultdict(lambda: {"centre": [], "size": [], "clips": []})
    for (det, clip), fs in sorted(seq.items()):
        fs.sort(key=lambda f: f.frame_idx)
        centre, size = [], []
        for a, b in pairwise(fs):
            ba, bb = a.top_box(thresholds[det]), b.top_box(thresholds[det])
            if ba is None or bb is None or b.frame_idx - a.frame_idx != 1:
                continue
            w = (ba[2] + bb[2]) / 2
            dx = (bb[0] + bb[2] / 2) - (ba[0] + ba[2] / 2)
            dy = (bb[1] + bb[3] / 2) - (ba[1] + ba[3] / 2)
            centre.append(math.hypot(dx, dy) / w)
            size.append(abs(bb[2] - ba[2]) / w)
        if centre:
            out[det]["centre"].append(float(np.median(centre)))
            out[det]["size"].append(float(np.median(size)))
            out[det]["clips"].append(clip)
    return dict(out)


def agreement(frames, thresholds, condition: str = "baseline") -> list[dict]:
    grouped = _by_frame([f for f in frames if f.frame_set == "sparse" and f.condition == condition])
    pairs: dict[tuple[str, str], list[float]] = defaultdict(list)
    for per_det in grouped.values():
        dets = sorted(per_det)
        tops = {d: per_det[d].top_box(thresholds[d]) for d in dets}
        for i, a in enumerate(dets):
            for b in dets[i + 1:]:
                if tops[a] is not None and tops[b] is not None:
                    pairs[(a, b)].append(iou(tops[a], tops[b]))
    return [{"pair": f"{a} vs {b}", "n_frames": len(v), "median_iou": float(np.median(v)),
             "iou_ge_0.5_pct": _pct(sum(x >= 0.5 for x in v), len(v))}
            for (a, b), v in sorted(pairs.items())]


def speed(frames) -> dict[tuple[str, str], np.ndarray]:
    """(detector, condition) -> ms per call, warm-up calls excluded."""
    out: dict[tuple[str, str], list[float]] = defaultdict(list)
    for f in frames:
        if not f.warmup:
            out[(f.detector, f.condition)].append(f.ms)
    return {k: np.asarray(v) for k, v in out.items()}


def threshold_curve(frames, detector: str, thresholds: np.ndarray,
                    condition: str = "baseline") -> tuple[np.ndarray, np.ndarray]:
    """Detection % and multi-face % vs score threshold (sparse frames)."""
    fs = [f for f in frames if f.detector == detector and f.condition == condition
          and f.frame_set == "sparse"]
    det = np.array([[len(f.kept(t)) >= 1 for f in fs] for t in thresholds], float)
    multi = np.array([[len(f.kept(t)) > 1 for f in fs] for t in thresholds], float)
    return 100 * det.mean(axis=1), 100 * multi.mean(axis=1)
