"""UBFC-rPPG (Bobbia et al., Pattern Recognition Letters 2019). Open download: sites.google.com/view/ybenezeth/ubfcrppg

Expected layout under <data root>/UBFC-rPPG/ (as downloaded; the video may be our lossless FFV1 copy, vid.mkv):
  DATASET_2/subject<N>/vid.avi|vid.mkv + ground_truth.txt   line 1 PPG, line 2 HR, line 3 time (s)
  DATASET_1/<folder>/vid.avi|vid.mkv + gtdump.xmp           CSV: time (ms), HR, SpO2, PPG   (8 videos, has SpO2)
640x480, 30 fps, uncompressed 8-bit RGB (Logitech C920); reference: CMS50E pulse oximeter.
The reference is taken as starting at the first video frame (the usual convention, e.g. rPPG-Toolbox).
"""
from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from .base import Recording, Reference, data_root, register

VIDEO_NAMES = ("vid.mkv", "vid.avi")      # prefer the verified lossless copy when both exist


def _video(folder: Path) -> Path | None:
    for n in VIDEO_NAMES:
        if (folder / n).exists():
            return folder / n
    return None


def read_ground_truth_txt(path: Path) -> Reference:
    """DATASET_2 ground_truth.txt: three whitespace-separated lines (PPG, HR, time in s)."""
    lines = [ln for ln in Path(path).read_text().splitlines() if ln.strip()]
    ppg, hr, t = (np.array([float(v) for v in ln.split()]) for ln in lines[:3])
    n = min(len(ppg), len(hr), len(t))
    t = t[:n] - t[0]
    return Reference(t_ppg=t, ppg=ppg[:n], t_hr=t, hr=hr[:n])


def read_gtdump_xmp(path: Path) -> Reference:
    """DATASET_1 gtdump.xmp: rows of (time ms, HR, SpO2, PPG), comma- or whitespace-separated."""
    rows = [list(map(float, re.split(r"[,\s;]+", ln.strip()))) for ln in Path(path).read_text().splitlines()
            if ln.strip()]
    a = np.array([r[:4] for r in rows if len(r) >= 4])
    t = (a[:, 0] - a[0, 0]) / 1000.0
    return Reference(t_ppg=t, ppg=a[:, 3], t_hr=t, hr=a[:, 1], t_spo2=t, spo2=a[:, 2])


def _natural(s: str):
    return [int(x) if x.isdigit() else x for x in re.split(r"(\d+)", s)]


@register("ubfc-rppg2")
def dataset2(root: Path | None = None) -> list[Recording]:
    base = Path(root or data_root()) / "UBFC-rPPG" / "DATASET_2"
    out = []
    for d in sorted(base.glob("subject*"), key=lambda p: _natural(p.name)):
        v, gt = _video(d), d / "ground_truth.txt"
        if v is None or not gt.exists():
            continue
        out.append(Recording("ubfc-rppg2", d.name, d.name, v, lambda gt=gt: read_ground_truth_txt(gt),
                             dict(resolution="640x480", fps=30, compression="none")))
    return out


@register("ubfc-rppg1")
def dataset1(root: Path | None = None) -> list[Recording]:
    base = Path(root or data_root()) / "UBFC-rPPG" / "DATASET_1"
    out = []
    for gt in sorted(base.rglob("gtdump.xmp"), key=lambda p: _natural(str(p))):
        v = _video(gt.parent)
        if v is None:
            continue
        rid = gt.parent.name
        out.append(Recording("ubfc-rppg1", rid, rid, v, lambda gt=gt: read_gtdump_xmp(gt),
                             dict(resolution="640x480", fps=30, compression="none", has_spo2=True)))
    return out
