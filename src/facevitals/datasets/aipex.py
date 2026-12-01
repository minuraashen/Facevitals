"""Adapter for AiPEX rppg_biases (Dasari et al., npj Digit. Med. 2021; MIT-licensed repository).

The dataset holds three ROI crop videos per subject, not full faces, so only the rPPG / signal /
vitals stages apply. Crop file names use the *viewer's* left/right; records use the subject's
anatomical side (``RoiId``). Ground truth is one Masimo mean HR per video.

A rough skin check (YCrCb thresholds from the organizer's ``App.py``: Cr 133-180, Cb 77-135)
marks crops that are too dark or not skin as unusable. It is a stop-gap until the ``quality``
module provides image checks.
"""

from __future__ import annotations

import csv
import re
from collections import Counter
from pathlib import Path

import cv2
import numpy as np

from facevitals.contracts import RoiId
from facevitals.datasets.records import ClipRecord, TimingInfo

__all__ = ["COUNTRIES", "FILE_ROI_TO_SUBJECT_ROI", "load_aipex", "rough_skin_status"]

COUNTRIES = {"India": "IN", "Sierra_Leone": "SL"}
#: Crop file suffix (viewer's side) -> subject's anatomical ROI.
FILE_ROI_TO_SUBJECT_ROI = {
    "forehead": RoiId.FOREHEAD,
    "leftcheek": RoiId.RIGHT_CHEEK,
    "rightcheek": RoiId.LEFT_CHEEK,
}
SKIN_CR = (133, 180)
SKIN_CB = (77, 135)
TOO_DARK_LUMA = 25.0
NOT_SKIN_BELOW = 0.3
MIXED_BELOW = 0.7
USABLE_STATUS = {"skin", "mixed"}
HR_BAND_BPM = (42.0, 180.0)

_FILE_RE = re.compile(r"^(video\d+)_(forehead|leftcheek|rightcheek)\.avi$", re.IGNORECASE)


def rough_skin_status(path: str | Path, n_frames: int = 5) -> str:
    """'skin' | 'mixed' | 'not_skin' | 'too_dark' | 'unreadable' from evenly spaced frames."""
    cap = cv2.VideoCapture(str(path))
    try:
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        if not cap.isOpened() or total <= 0:
            return "unreadable"
        fractions, lumas = [], []
        for idx in np.linspace(0, total - 1, n_frames).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, bgr = cap.read()
            if not ok:
                continue
            ycrcb = cv2.cvtColor(bgr, cv2.COLOR_BGR2YCrCb)
            cr, cb = ycrcb[..., 1], ycrcb[..., 2]
            mask = (cr >= SKIN_CR[0]) & (cr <= SKIN_CR[1]) & (cb >= SKIN_CB[0]) & (cb <= SKIN_CB[1])
            fractions.append(float(mask.mean()))
            lumas.append(float(ycrcb[..., 0].mean()))
    finally:
        cap.release()
    if not fractions:
        return "unreadable"
    if np.mean(lumas) < TOO_DARK_LUMA:
        return "too_dark"
    frac = float(np.mean(fractions))
    if frac < NOT_SKIN_BELOW:
        return "not_skin"
    return "mixed" if frac < MIXED_BELOW else "skin"


def _read_gt(path: Path) -> dict[str, float | None]:
    out: dict[str, float | None] = {}
    with path.open(newline="", encoding="utf-8-sig") as fh:
        reader = csv.reader(fh)
        header = [h.strip() for h in next(reader)]
        i_sub, i_hr = header.index("Subject"), header.index("Heart_Rate(BPM)")
        for row in reader:
            if len(row) <= max(i_sub, i_hr) or not row[i_sub].strip():
                continue
            try:
                out[row[i_sub].strip()] = float(row[i_hr])
            except ValueError:
                out[row[i_sub].strip()] = None
    return out


def load_aipex(
    root: str | Path,
    timing: dict[str, TimingInfo] | None = None,
    skin_check: bool = True,
) -> tuple[list[ClipRecord], dict]:
    """One record per subject video (three crops) plus a report (IDs and counts only)."""
    root = Path(root)
    timing = timing or {}
    report: dict = {"dataset": "aipex", "gt_rows_without_video": [], "roi_status": Counter()}
    records: list[ClipRecord] = []

    for country, code in COUNTRIES.items():
        folder = root / "Data" / country
        gt_path = root / "Ground_Truth" / f"{country}_GT.csv"
        gt = _read_gt(gt_path) if gt_path.is_file() else {}
        crops: dict[str, dict[RoiId, str]] = {}
        for p in sorted(folder.glob("*.avi")) if folder.is_dir() else []:
            m = _FILE_RE.match(p.name)
            if m:
                vid, roi = m.group(1), m.group(2).lower()
                crops.setdefault(vid, {})[FILE_ROI_TO_SUBJECT_ROI[roi]] = p.relative_to(root).as_posix()
        report["gt_rows_without_video"] += [f"{code}_{v}" for v in sorted(set(gt) - set(crops))]

        for vid in sorted(crops, key=lambda v: int(v[5:])):
            clip_id = f"{code}_{vid}"
            paths = crops[vid]
            rec = ClipRecord(
                dataset="aipex", clip_id=clip_id, subject_id=clip_id, group_id=f"aipex:{clip_id}",
                roi_layout="roi_crops", roi_paths={r.value: p for r, p in paths.items()},
                task="Resting", label_type="per_video_mean", label_device="Masimo (per README)",
                country=country,
            )
            for roi in RoiId:
                if roi not in paths:
                    rec.add_flag(f"missing_roi_{roi.value}")
            usable = []
            for roi in RoiId:
                if roi not in paths:
                    continue
                if not skin_check:
                    usable.append(roi.value)
                    continue
                status = rough_skin_status(root / paths[roi])
                report["roi_status"][status] += 1
                if status in USABLE_STATUS:
                    usable.append(roi.value)
                    if status == "mixed":
                        rec.add_flag(f"roi_mixed_{roi.value}")
                else:
                    rec.add_flag(f"roi_{status}_{roi.value}")
            if not skin_check:
                rec.add_flag("skin_check_skipped")
            rec.usable_rois = tuple(usable)

            rec.hr_bpm = gt.get(vid)
            if vid not in gt:
                rec.exclude("no_gt")
            elif rec.hr_bpm is None:
                rec.exclude("no_hr")
            elif not HR_BAND_BPM[0] <= rec.hr_bpm <= HR_BAND_BPM[1]:
                rec.exclude("hr_outside_band")
            if not usable:
                rec.exclude("no_usable_roi")

            anchor = paths.get(RoiId.FOREHEAD) or next(iter(paths.values()))
            rec.apply_timing(timing.get(anchor))
            records.append(rec)

    report["roi_status"] = dict(report["roi_status"])
    report["clips"] = len(records)
    report["subjects"] = len(records)
    report["groups"] = len(records)
    report["included"] = sum(r.included for r in records)
    report["excluded_by_reason"] = dict(Counter(r.exclusion_reason for r in records if not r.included))
    report["flag_counts"] = dict(Counter(f for r in records for f in r.flags))
    return records, report
