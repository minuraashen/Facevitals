"""Canonical clip record (one manifest row) shared by all dataset adapters.

Private fields (names, health issues, links, ward) have no place here: adapters drop them on
load. Values that are unknown stay ``None`` (empty in CSV), never guessed.
"""

from __future__ import annotations

import csv
import hashlib
import math
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field, fields
from pathlib import Path

__all__ = [
    "MANIFEST_COLUMNS",
    "ClipRecord",
    "TimingInfo",
    "load_timing_csv",
    "read_manifest",
    "write_manifest",
]


@dataclass
class TimingInfo:
    """Subset of the acquisition timing inventory used in the manifest."""

    width: int | None = None
    height: int | None = None
    measured_fps: float | None = None
    duration_s: float | None = None
    rotation_deg: int | None = None
    meets_task1_baseline: bool | None = None
    possibly_high_speed: bool | None = None


@dataclass
class ClipRecord:
    # identity
    dataset: str
    clip_id: str
    subject_id: str
    group_id: str
    # video
    roi_layout: str  # "full_frame" | "roi_crops"
    video_path: str = ""  # relative to the dataset root (full-frame datasets)
    roi_paths: dict[str, str] = field(default_factory=dict)  # RoiId value -> relative path
    usable_rois: tuple[str, ...] = ()
    width: int | None = None
    height: int | None = None
    measured_fps: float | None = None
    duration_s: float | None = None
    rotation_deg: int | None = None
    meets_task1_baseline: bool | None = None
    # condition
    lighting: str = ""
    task: str = ""
    protocol: str = ""
    condition_note: str = ""
    measured_vs_simulated: str = "measured"
    # reference (supervision/evaluation only; never an inference input)
    hr_bpm: float | None = None
    spo2: float | None = None
    bp_sys: float | None = None
    bp_dia: float | None = None
    temp_f: float | None = None
    label_type: str = ""
    label_device: str = ""
    reference_path: str = ""  # per-sample reference file (e.g. PPG/HR series), relative to root
    # demographics
    gender: str = ""
    age: float | None = None
    skin_tone: str = ""
    skin_tone_scheme: str = ""
    country: str = ""
    # QC
    included: bool = True
    exclusion_reason: str = ""
    flags: tuple[str, ...] = ()

    def exclude(self, reason: str) -> None:
        """Mark excluded; the first reason is kept (later ones are added as flags)."""
        if self.included:
            self.included = False
            self.exclusion_reason = reason
        elif reason != self.exclusion_reason:
            self.add_flag(f"also_{reason}")

    def add_flag(self, flag: str) -> None:
        if flag not in self.flags:
            self.flags = (*self.flags, flag)

    def apply_timing(self, timing: TimingInfo | None) -> None:
        if timing is None:
            self.add_flag("no_timing")
            return
        for name in ("width", "height", "measured_fps", "duration_s", "rotation_deg",
                     "meets_task1_baseline"):
            setattr(self, name, getattr(timing, name))

    def to_row(self) -> dict[str, str]:
        row = {}
        for key, value in asdict(self).items():
            if key == "roi_paths":
                value = ";".join(f"{k}={v}" for k, v in sorted(value.items()))
            elif key in ("usable_rois", "flags"):
                value = ";".join(value)
            elif value is None:
                value = ""
            elif isinstance(value, float):
                value = "" if math.isnan(value) else f"{value:g}"
            row[key] = str(value)
        return row


MANIFEST_COLUMNS: list[str] = [f.name for f in fields(ClipRecord)]


def write_manifest(records: Iterable[ClipRecord], path: Path) -> str:
    """Write records as CSV; returns the SHA-256 of the written file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=MANIFEST_COLUMNS)
        writer.writeheader()
        for rec in records:
            writer.writerow(rec.to_row())
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_manifest(path: Path) -> list[dict[str, str]]:
    """Manifest rows as plain string dicts (column names as in ``MANIFEST_COLUMNS``)."""
    with path.open(newline="") as fh:
        return list(csv.DictReader(fh))


def _opt(cast, text: str):
    text = (text or "").strip()
    if text == "":
        return None
    if cast is bool:
        return text == "True"
    return cast(float(text)) if cast is int else cast(text)


def load_timing_csv(path: Path | None) -> dict[str, TimingInfo]:
    """Timing inventory CSV (``facevitals.acquisition.inventory``) keyed by relative file path."""
    if path is None:
        return {}
    out: dict[str, TimingInfo] = {}
    with Path(path).open(newline="") as fh:
        for row in csv.DictReader(fh):
            if row.get("error"):
                continue
            res = _opt(bool, row["meets_task1_resolution"])
            fps = _opt(bool, row["meets_task1_fps"])
            out[row["file"]] = TimingInfo(
                width=_opt(int, row["width"]),
                height=_opt(int, row["height"]),
                measured_fps=_opt(float, row["measured_fps"]),
                duration_s=_opt(float, row["duration_s"]),
                rotation_deg=_opt(int, row["rotation_deg"]),
                meets_task1_baseline=None if res is None or fps is None else (res and fps),
                possibly_high_speed=_opt(bool, row["possibly_high_speed"]),
            )
    return out
