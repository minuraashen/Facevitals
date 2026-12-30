"""Benchmark clip selection, metrics and report on synthetic data (no faces, no real clips)."""

import csv
import json

import cv2
import numpy as np
import pytest

from facevitals.benchmarks.round1.face_detection import (
    DETECTION_COLUMNS,
    apply_condition,
    select_clips,
)
from facevitals.benchmarks.round1.face_detection_metrics import (
    agreement,
    detection_rates,
    iou,
    jitter,
    load_run,
    speed,
    threshold_curve,
)
from facevitals.benchmarks.round1.face_detection_report import build_report


def manifest_rows():
    rows = []
    for i in range(40):
        rows.append({
            "clip_id": f"S_N{i}_Resting" if i % 3 else f"S_N{i}_Dim_Task1",
            "subject_id": f"S_N{i // 2}", "group_id": f"srmc:S_N{i // 2}",
            "lighting": "" if i % 3 else "Dim", "skin_tone": ["Dark", "Fair", "Medium Fair"][i % 3],
            "task": "Resting" if i % 3 else "Task1",
            "width": "3840" if i == 7 else "1920", "height": "2160" if i == 7 else "1080",
            "rotation_deg": "90" if i == 11 else "0",
        })
    return rows


def test_select_clips_covers_every_factor_value_deterministically():
    rows = manifest_rows()
    a = select_clips(rows, 8, seed=1)
    assert [r["clip_id"] for r in a] == [r["clip_id"] for r in select_clips(rows, 8, seed=1)]
    ids = {r["clip_id"] for r in a}
    assert "S_N7_Resting" in ids and "S_N11_Resting" in ids  # only 4K / only rotated clip
    assert {r["skin_tone"] for r in a} == {"Dark", "Fair", "Medium Fair"}
    assert {r["lighting"] for r in a} == {"", "Dim"}
    groups = [r["group_id"] for r in select_clips(rows, 40, max_per_group=1)]
    assert len(groups) == len(set(groups)) == 20


def test_apply_condition_shapes_and_determinism():
    img = np.full((1080, 1920, 3), 150, np.uint8)
    assert apply_condition(img, "c4_qvga", 0)[0].shape == (180, 320, 3)
    a, s = apply_condition(img, "c1_low", 7)
    assert s == 1.0 and np.array_equal(a, apply_condition(img, "c1_low", 7)[0])
    with pytest.raises(ValueError):
        apply_condition(img, "c9", 0)


def test_iou():
    assert iou((0, 0, 10, 10), (0, 0, 10, 10)) == 1.0
    assert iou((0, 0, 10, 10), (5, 0, 10, 10)) == pytest.approx(50 / 150)
    assert iou((0, 0, 10, 10), (20, 20, 5, 5)) == 0.0


# ---------------------------------------------------------------- synthetic run directory

DETS = {"haar": float("-inf"), "yunet": 0.9, "mediapipe": 0.5}


def make_run(tmp_path):
    """Two clips. yunet misses sparse frame 2 of clip A; mediapipe sees 2 faces on frame 3."""
    run = tmp_path / "run"
    (run / "frames" / "A").mkdir(parents=True)
    meta = {"run_id": "test", "config": {"split": "train", "fps": 2.0, "max_duration_s": 60, "burst_s": 3,
                                         "max_side": 320, "conditions": ["baseline", "c1_low"]},
            "data": {"split_version": "v1"},
            "detectors": {d: {"default_threshold": t} for d, t in DETS.items()},
            "software": {"platform": "test", "python": "3", "opencv": "4"}}
    (run / "run_meta.json").write_text(json.dumps(meta))
    with (run / "clips.csv").open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["clip_id", "video_path", "lighting", "skin_tone", "motion", "resolution", "rotated", "part"])
        w.writerow(["A", "a.mp4", "Dim", "Dark", "resting", "1080p", "upright", "N"])
        w.writerow(["B", "b.mp4", "none", "Fair", "task", "4k", "rotated", "AB"])
    rows = []
    for clip in ("A", "B"):
        for cond in ("baseline", "c1_low"):
            for idx in range(5):
                for det in DETS:
                    base = {"clip_id": clip, "condition": cond, "frame_set": "sparse", "frame_idx": idx,
                            "t_s": idx * 0.5, "native_w": 1920, "native_h": 1080, "cond_w": 1920,
                            "cond_h": 1080, "detector": det, "ms": 5.0 + idx, "warmup": int(idx == 0)}
                    box = {"x": 800 + idx, "y": 300, "w": 300, "h": 300}
                    if det == "yunet" and clip == "A" and idx == 2:
                        rows.append({**base, "rank": 0, **box, "score": 0.5})  # below default
                    else:
                        rows.append({**base, "rank": 0, **box, "score": 0.95 if det != "haar" else 7})
                    if det == "mediapipe" and idx == 3 and cond == "baseline":
                        rows.append({**base, "rank": 1, "x": 10, "y": 10, "w": 50, "h": 50, "score": 0.6})
                if clip == "A":
                    cv2.imwrite(str(run / "frames" / "A" / f"{cond}_{idx}.jpg"),
                                np.random.default_rng(idx).integers(0, 255, (270, 480, 3), dtype=np.uint8))
        for idx in range(10):  # burst: box moves 3 px per frame (1% of width 300)
            for det in DETS:
                rows.append({"clip_id": clip, "condition": "baseline", "frame_set": "burst",
                             "frame_idx": 100 + idx, "t_s": 10 + idx / 30, "native_w": 1920,
                             "native_h": 1080, "cond_w": 1920, "cond_h": 1080, "detector": det,
                             "ms": 4.0, "warmup": 0, "rank": 0, "x": 800 + 3 * idx, "y": 300,
                             "w": 300, "h": 300, "score": 0.95 if det != "haar" else 7})
    with (run / "detections.csv").open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=DETECTION_COLUMNS)
        w.writeheader()
        w.writerows(rows)
    return run


def test_metrics_on_synthetic_run(tmp_path):
    _, clips, frames = load_run(make_run(tmp_path))
    rates = {(r["detector"], r["condition"]): r for r in detection_rates(frames, DETS, clips)}
    y = rates[("yunet", "baseline")]
    assert y["n_frames"] == 10 and y["detected_pct"] == 90.0
    assert y["missed_while_others_agree_pct"] == 10.0
    assert rates[("mediapipe", "baseline")]["multi_pct"] == 20.0
    assert rates[("mediapipe", "c1_low")]["multi_pct"] == 0.0
    by_light = detection_rates(frames, DETS, clips, factor="lighting")
    assert {(r["level"], r["detector"], r["condition"]) for r in by_light} >= {("Dim", "yunet", "baseline")}
    jit = jitter(frames, DETS)
    assert jit["yunet"]["centre"] == pytest.approx([0.01, 0.01]) and jit["haar"]["size"] == [0.0, 0.0]
    agree = {r["pair"]: r for r in agreement(frames, DETS)}
    assert agree["haar vs yunet"]["n_frames"] == 9 and agree["haar vs yunet"]["median_iou"] == 1.0
    sp = speed(frames)
    assert 5.0 not in sp[("haar", "baseline")]  # warm-up excluded
    det_pct, _ = threshold_curve(frames, "yunet", np.array([0.0, 0.9, 0.99]))
    assert det_pct.tolist() == [100.0, 90.0, 0.0]


def test_report_builds_without_video(tmp_path):
    run = make_run(tmp_path)
    out = build_report(run, videos=False)
    page = out.read_text()
    assert "Local review only" in page and "YuNet" in page
    for p in ("plots/detection_by_condition.png", "plots/jitter.png", "plots/speed.png",
              "plots/threshold_curves.png", "plots/timelines/A.png", "tables/speed.csv",
              "sheets/overview_baseline.jpg", "sheets/failures_yunet.jpg", "summary.json"):
        assert (run / p).is_file(), p
