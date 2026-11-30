"""Unit tests for the per-clip timing inventory. Synthetic videos only."""

import csv

import cv2
import numpy as np

from facevitals.acquisition.inventory import COLUMNS, find_videos, main, summarize_clip


def write_video(path, n, fps, size):
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, size)
    frame = np.zeros((size[1], size[0], 3), np.uint8)
    for _ in range(n):
        w.write(frame)
    w.release()
    return path


def test_find_videos_recursive_case_insensitive(tmp_path):
    (tmp_path / "a").mkdir()
    for name in ["a/x.MOV", "a/y.mp4", "z.avi", "notes.txt", "a/.hidden.mp4", "pack.zip"]:
        (tmp_path / name).write_bytes(b"")
    assert [p.relative_to(tmp_path).as_posix() for p in find_videos(tmp_path)] == [
        "a/x.MOV", "a/y.mp4", "z.avi"
    ]


def test_summary_row_values(tmp_path):
    path = write_video(tmp_path / "hd.avi", 60, 30.0, (1280, 720))
    row = summarize_clip(path, tmp_path)
    assert row["file"] == "hd.avi" and row["error"] == ""
    assert (row["width"], row["height"], row["frames_accepted"]) == (1280, 720, 60)
    assert row["measured_fps"] == 30.0 and row["gaps"] == 0
    assert row["meets_task1_resolution"] and row["meets_task1_fps"]
    assert not row["below_min_supported_fps"] and not row["possibly_high_speed"]


def test_low_spec_clip_flags(tmp_path):
    row = summarize_clip(write_video(tmp_path / "lo.avi", 20, 5.0, (320, 240)), tmp_path)
    assert not row["meets_task1_resolution"] and not row["meets_task1_fps"]
    assert row["below_min_supported_fps"]


def test_portrait_hd_meets_resolution(tmp_path):
    row = summarize_clip(write_video(tmp_path / "p.avi", 10, 30.0, (720, 1280)), tmp_path)
    assert row["meets_task1_resolution"]


def test_unreadable_clip_reports_error_not_values(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"garbage" * 50)
    row = summarize_clip(bad, tmp_path)
    assert row["error"] and row["measured_fps"] == "" and set(row) == set(COLUMNS)


def test_main_writes_csv(tmp_path):
    data = tmp_path / "data"
    data.mkdir()
    write_video(data / "a.avi", 30, 30.0, (64, 48))
    (data / "b.mp4").write_bytes(b"garbage")
    out = tmp_path / "out" / "timing.csv"
    assert main([str(data), "--out", str(out), "--workers", "1"]) == 0
    rows = list(csv.DictReader(out.open()))
    assert [r["file"] for r in rows] == ["a.avi", "b.mp4"]
    assert rows[0]["frames_accepted"] == "30" and rows[1]["error"]
