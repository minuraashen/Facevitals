"""Tests for the public-dataset layer: reference HR (toolbox convention), UBFC-rPPG parsing, lossless storage,
and the benchmark runner end to end on a synthetic clip. No real data needed."""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO))

from facevitals.constraints import ffmpeg_exe                          # noqa: E402
from facevitals.datasets import Reference, get_recordings              # noqa: E402
from facevitals.datasets.ubfc_rppg import read_ground_truth_txt, read_gtdump_xmp  # noqa: E402
from facevitals.metrics import summary, toolbox_summary                # noqa: E402
from facevitals.reference import detrend, fft_hr, video_hr, window_hr  # noqa: E402


def ppg(hr_bpm, fs=60.0, dur=60.0, noise=0.05, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0, dur, 1 / fs)
    f = hr_bpm / 60.0
    x = np.sin(2 * np.pi * f * t) + 0.3 * np.sin(4 * np.pi * f * t + 0.5) + 0.002 * t ** 1.5
    return t, x + noise * rng.standard_normal(len(t))


@pytest.mark.parametrize("hr", [48, 72, 110, 150])
def test_fft_hr_recovers_rate(hr):
    t, x = ppg(hr, fs=30.0)
    assert abs(fft_hr(x, 30.0) - hr) < 1.0


def test_detrend_matches_dense_toolbox_operator():
    x = np.cumsum(np.random.default_rng(1).standard_normal(300))
    n, lam = len(x), 100.0
    D = np.zeros((n - 2, n))
    for i in range(n - 2):
        D[i, i:i + 3] = (1, -2, 1)
    dense = (np.eye(n) - np.linalg.inv(np.eye(n) + lam ** 2 * D.T @ D)) @ x
    assert np.allclose(detrend(x, lam), dense, atol=1e-8)


def test_window_hr_follows_a_rate_change():
    t1, x1 = ppg(70, dur=30)
    t2, x2 = ppg(100, dur=30)
    ref = Reference(t_ppg=np.concatenate([t1, t2 + 30]), ppg=np.concatenate([x1, x2]))
    w = window_hr(ref, np.array([10.0, 50.0, 200.0]), 10.0)
    assert abs(w[0] - 70) < 3 and abs(w[1] - 100) < 3 and np.isnan(w[2])
    assert np.isfinite(video_hr(ref, 60.0))


def test_ubfc_dataset2_parser(tmp_path):
    t, x = ppg(80, fs=30, dur=20)
    gt = tmp_path / "ground_truth.txt"
    gt.write_text("\n".join(" ".join(f"{v:.6e}" for v in row) for row in (x, np.full_like(t, 80), t + 5.0)))
    ref = read_ground_truth_txt(gt)
    assert ref.t_ppg[0] == 0 and abs(ref.ppg_fs - 30) < 0.1 and abs(video_hr(ref) - 80) < 1.5


def test_ubfc_dataset1_parser(tmp_path):
    t, x = ppg(65, fs=30, dur=20)
    rows = np.column_stack([t * 1000 + 1234, np.full_like(t, 65), np.full_like(t, 97), x])
    gt = tmp_path / "gtdump.xmp"
    gt.write_text("\n".join(",".join(f"{v:.4f}" for v in r) for r in rows))
    ref = read_gtdump_xmp(gt)
    assert ref.spo2 is not None and ref.spo2[0] == 97 and abs(video_hr(ref) - 65) < 1.5


def test_metrics_formats():
    est, ref = np.array([70, 82, 95, 60.0]), np.array([72, 80, 99, 61.0])
    s, tb = summary(est, ref), toolbox_summary(est, ref)
    assert np.isclose(s["mae"], tb["mae"]) and np.isclose(s["mape"], tb["mape"]) and tb["mae_se"] > 0


def write_raw_avi(path: Path, frames=45, w=64, h=48):
    """Uncompressed BGR24 AVI, like UBFC-rPPG's vid.avi."""
    rng = np.random.default_rng(0)
    data = rng.integers(0, 256, (frames, h, w, 3), np.uint8).tobytes()
    subprocess.run([ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-f", "rawvideo",
                    "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", "30", "-i", "-", "-c:v", "rawvideo",
                    "-pix_fmt", "bgr24", str(path)], input=data, check=True)


def test_ffv1_copy_is_bit_exact_and_preferred(tmp_path, monkeypatch):
    sys.path.insert(0, str(REPO / "tools"))
    import compress_lossless as cl
    d = tmp_path / "UBFC-rPPG" / "DATASET_2" / "subject1"
    d.mkdir(parents=True)
    write_raw_avi(d / "vid.avi")
    t, x = ppg(75, fs=30, dur=2)
    (d / "ground_truth.txt").write_text("\n".join(" ".join(map(str, r)) for r in (x, np.full_like(t, 75), t)))
    msg = cl.convert(d / "vid.avi", delete=False)
    assert "bit-exact" in msg, msg
    assert cl.same_frames(d / "vid.avi", d / "vid.mkv") == (True, 45)
    recs = get_recordings("ubfc-rppg2", tmp_path)
    assert len(recs) == 1 and recs[0].video.name == "vid.mkv" and recs[0].subject == "subject1"
    assert cv2.VideoCapture(str(recs[0].video)).isOpened()
