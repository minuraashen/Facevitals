"""Adapter for UBFC-rPPG (Bobbia et al., Pattern Recognit. Lett. 2019), as listed in Annexure 1.

Layout (as distributed)::

    UBFC/Agreement.xlsx                       per-subject consent table (Subject 1..49)
    UBFC/DATASET_1/<name>/vid.avi + gtdump.xmp
    UBFC/DATASET_2/subject<N>/vid.avi + ground_truth.txt

Reference formats (Annexure 1, checked on the local files):

* DATASET_1 ``gtdump.xmp``: CSV rows ``time_ms, HR, SpO2, PPG`` (~62.5 Hz, own clock).
* DATASET_2 ``ground_truth.txt``: three whitespace rows ``PPG``, ``HR``, ``time_s``; one sample
  per video frame.

Reference series are supervision/evaluation only, never inference inputs.

Consent: the agreement table is keyed "Subject N". Its numbering matches DATASET_2 (the seven
subjects without sharing consent or data are exactly the numbers missing from a 42-subject
release); this mapping is an inference, so DATASET_1 clips are marked ``consent_unknown``.
Clips flagged ``no_image_consent`` or ``consent_unknown`` must never be shown as images.
"""

from __future__ import annotations

import re
import zipfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from xml.etree import ElementTree

import numpy as np

from facevitals.datasets.records import ClipRecord, TimingInfo

__all__ = [
    "Consent",
    "ReferenceSeries",
    "load_ubfc",
    "load_ubfc_reference",
    "read_consent",
    "read_dataset1_gt",
    "read_dataset2_gt",
]

HR_BAND_BPM = (42.0, 180.0)
DURATION_TOLERANCE_S = 1.0
IRREGULAR_STEP_FACTOR = 3.0  # time step > 3x median, or a zero step, marks an irregular timeline
D1_GT, D2_GT = "gtdump.xmp", "ground_truth.txt"

_NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
_SUBJECT_RE = re.compile(r"^Subject\s*(\d+)$", re.IGNORECASE)
_D2_DIR_RE = re.compile(r"^subject(\d+)$", re.IGNORECASE)


@dataclass(frozen=True)
class ReferenceSeries:
    """Contact reference for one clip. ``t_s`` is on the reference's own clock (seconds)."""

    t_s: np.ndarray
    hr_bpm: np.ndarray
    ppg: np.ndarray
    spo2: np.ndarray | None = None
    per_frame: bool = False  # True when sample i belongs to video frame i (DATASET_2)


@dataclass(frozen=True)
class Consent:
    image: bool | None  # agrees to show images (slides, website, publications)
    share: bool | None  # agrees to share data


# ---------------------------------------------------------------- readers


def read_dataset1_gt(path: str | Path) -> ReferenceSeries:
    a = np.loadtxt(path, delimiter=",", ndmin=2)
    if a.shape[1] < 4:
        raise ValueError(f"{path}: expected 4 columns (time_ms, HR, SpO2, PPG), got {a.shape[1]}")
    return ReferenceSeries(t_s=a[:, 0] / 1000.0, hr_bpm=a[:, 1], ppg=a[:, 3], spo2=a[:, 2])


def read_dataset2_gt(path: str | Path) -> ReferenceSeries:
    a = np.loadtxt(path, ndmin=2)
    if a.shape[0] < 3:
        raise ValueError(f"{path}: expected 3 rows (PPG, HR, time_s), got {a.shape[0]}")
    return ReferenceSeries(t_s=a[2], hr_bpm=a[1], ppg=a[0], per_frame=True)


def load_ubfc_reference(root: str | Path, record: ClipRecord | dict) -> ReferenceSeries:
    """Reference series for a manifest record or row (evaluation only)."""
    rel = record["reference_path"] if isinstance(record, dict) else record.reference_path
    if not rel:
        raise ValueError("record has no reference_path")
    path = Path(root) / rel
    return read_dataset1_gt(path) if path.name == D1_GT else read_dataset2_gt(path)


def _cell_value(cell, shared: list[str]) -> str:
    v = cell.find("m:v", _NS)
    if v is None or v.text is None:
        inline = cell.find("m:is/m:t", _NS)
        return (inline.text or "") if inline is not None else ""
    return shared[int(v.text)] if cell.get("t") == "s" else v.text


def read_consent(xlsx: str | Path) -> dict[int, Consent]:
    """Subject number -> consent, from the first sheet: column A "Subject N",
    B = image consent, C = sharing consent; "X" = yes, "NO" = no, empty = unknown."""
    with zipfile.ZipFile(xlsx) as z:
        shared = []
        if "xl/sharedStrings.xml" in z.namelist():
            for si in ElementTree.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", _NS):
                shared.append("".join(t.text or "" for t in si.iter(f"{{{_NS['m']}}}t")))
        sheet = ElementTree.fromstring(z.read("xl/worksheets/sheet1.xml"))
    out: dict[int, Consent] = {}
    for row in sheet.iter(f"{{{_NS['m']}}}row"):
        cells = {re.sub(r"\d", "", c.get("r", "")): _cell_value(c, shared).strip()
                 for c in row.findall("m:c", _NS)}
        m = _SUBJECT_RE.match(cells.get("A", ""))
        if not m:
            continue

        def parse(text: str) -> bool | None:
            t = text.upper()
            return True if t == "X" else False if t == "NO" else None

        out[int(m.group(1))] = Consent(image=parse(cells.get("B", "")), share=parse(cells.get("C", "")))
    return out


# ---------------------------------------------------------------- adapter


def _timeline_irregular(t: np.ndarray) -> bool:
    dt = np.diff(t)
    if dt.size == 0:
        return False
    med = float(np.median(dt))
    return bool(np.any(dt <= 0) or (med > 0 and np.any(dt > IRREGULAR_STEP_FACTOR * med)))


def _summarize(rec: ClipRecord, ref: ReferenceSeries, timing: TimingInfo | None) -> None:
    hr = ref.hr_bpm[np.isfinite(ref.hr_bpm)]
    in_band = hr[(hr >= HR_BAND_BPM[0]) & (hr <= HR_BAND_BPM[1])]
    if in_band.size == 0:
        rec.exclude("no_valid_hr")
        return
    if in_band.size < hr.size:
        rec.add_flag("hr_series_out_of_band_samples")
    rec.hr_bpm = float(np.median(in_band))
    if ref.spo2 is not None:
        spo2 = ref.spo2[(ref.spo2 > 0) & (ref.spo2 <= 100)]
        rec.spo2 = float(np.median(spo2)) if spo2.size else None
    if _timeline_irregular(ref.t_s):
        rec.add_flag("reference_time_irregular")
    span = float(ref.t_s[-1] - ref.t_s[0]) if ref.t_s.size > 1 else 0.0
    if (timing is not None and timing.duration_s is not None
            and abs(span - timing.duration_s) > DURATION_TOLERANCE_S):
        rec.add_flag("reference_duration_mismatch")


def load_ubfc(
    root: str | Path,
    timing: dict[str, TimingInfo] | None = None,
) -> tuple[list[ClipRecord], dict]:
    """One record per video under ``root`` plus a report (IDs and counts only)."""
    root = Path(root)
    timing = timing or {}
    report: dict = {"dataset": "ubfc"}
    agreement = root / "Agreement.xlsx"
    consent = read_consent(agreement) if agreement.is_file() else {}
    report["consent_table"] = "found" if consent else "missing"

    records: list[ClipRecord] = []
    for part, gt_name in (("DATASET_1", D1_GT), ("DATASET_2", D2_GT)):
        base = root / part
        if not base.is_dir():
            continue
        for folder in sorted(p for p in base.iterdir() if p.is_dir()):
            video = folder / "vid.avi"
            if not video.is_file():
                continue
            if part == "DATASET_1":
                clip_id = f"D1_{folder.name.removesuffix('-gt')}"
                subject_id, group_id = clip_id, "ubfc:DATASET_1"  # identities unknown: one group
            else:
                clip_id = f"D2_{folder.name}"
                subject_id, group_id = clip_id, f"ubfc:{clip_id}"
            rec = ClipRecord(
                dataset="ubfc", clip_id=clip_id, subject_id=subject_id, group_id=group_id,
                roi_layout="full_frame", video_path=video.relative_to(root).as_posix(),
                task="after_exercise" if "exercise" in folder.name.lower() else "",
                label_type=("ppg_hr_spo2_series" if part == "DATASET_1" else "ppg_hr_series_per_frame"),
            )
            if part == "DATASET_1":
                rec.add_flag("identity_unknown")

            # consent
            m = _D2_DIR_RE.match(folder.name) if part == "DATASET_2" else None
            c = consent.get(int(m.group(1))) if m else None
            if c is None:
                rec.add_flag("consent_unknown")
            else:
                if c.share is False:
                    rec.exclude("no_share_consent")
                elif c.share is None:
                    rec.add_flag("consent_unknown")
                if c.image is not True:
                    rec.add_flag("no_image_consent")

            t = timing.get(rec.video_path)
            rec.apply_timing(t)
            if t is not None and t.possibly_high_speed:
                rec.exclude("suspected_high_speed")

            gt = folder / gt_name
            if not gt.is_file():
                rec.exclude("no_gt")
            else:
                rec.reference_path = gt.relative_to(root).as_posix()
                try:
                    ref = (read_dataset1_gt if part == "DATASET_1" else read_dataset2_gt)(gt)
                except ValueError:
                    rec.exclude("gt_unreadable")
                else:
                    _summarize(rec, ref, t)
            records.append(rec)

    report["clips"] = len(records)
    report["subjects"] = len({r.subject_id for r in records})
    report["groups"] = len({r.group_id for r in records})
    report["included"] = sum(r.included for r in records)
    report["excluded_by_reason"] = dict(Counter(r.exclusion_reason for r in records if not r.included))
    report["flag_counts"] = dict(Counter(f for r in records for f in r.flags))
    return records, report
