"""Reader for the SRMC dataset: videos plus the reference spreadsheet.

The spreadsheet carries patient names, wards and diagnoses. None of that is
needed to evaluate a heart-rate estimator, so this reader **drops it on load**
and never returns it. What comes back is keyed by video ID, with a
pseudonymous subject ID derived from the filename.

Filenames follow ``S_{cohort}{number}_[{light}_]{protocol}``, e.g.
``S_N44_Dim_Task1.MOV``, so the condition is recoverable without any extra
metadata.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

__all__ = ["DROPPED_COLUMNS", "SrmcRecord", "load_records"]

# Identifying or clinical fields, discarded at load.
DROPPED_COLUMNS = ("NAME", "HEALTH ISSUES", "Ward", "Video Link", "GENDER",
                   "HT(cm)", "WT(kg)", "Unnamed: 3")

_NAME = re.compile(r"^S_(?P<cohort>[A-Z]+)(?P<number>\d+)_(?:(?P<light>Bright|Med|Dim)_)?"
                   r"(?P<protocol>\w+)$")


@dataclass(frozen=True)
class SrmcRecord:
    """One video with its reference readings. No identifying fields."""

    video_id: str
    path: Path
    subject_id: str          # pseudonymous: cohort + number, e.g. "N44"
    cohort: str              # N or AB
    protocol: str            # Resting, Task1, ...
    lighting: str            # Bright / Med / Dim, or "unspecified"
    pulse_rate: float | None
    spo2: float | None
    age: float | None
    skin_tone: str | None

    @property
    def is_resting(self) -> bool:
        return self.protocol.lower().startswith("rest")


def _parse_name(stem: str) -> dict | None:
    match = _NAME.match(stem)
    if not match:
        return None
    parts = match.groupdict()
    return {
        "subject_id": f"{parts['cohort']}{parts['number']}",
        "cohort": parts["cohort"],
        "protocol": parts["protocol"],
        "lighting": parts["light"] or "unspecified",
    }


def _number(value) -> float | None:
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    import math
    return None if math.isnan(out) else out


def load_records(
    root: str | Path,
    labels: str | Path | None = None,
    sheets: tuple[str, ...] = ("Normal", "Abnormal"),
    require_reference: bool = True,
) -> list[SrmcRecord]:
    """Pair every video under ``root`` with its row in the spreadsheet.

    ``sheets`` deliberately excludes "Copy of Normal": the dataset README calls
    it an older 41-row draft using different IDs, and reading it would silently
    duplicate subjects under a second naming scheme.
    """
    import pandas as pd

    root = Path(root)
    labels = Path(labels) if labels else root / "PatientDetails_Normal.xlsx"
    if not labels.is_file():
        raise FileNotFoundError(f"reference spreadsheet not found: {labels}")

    reference: dict[str, dict] = {}
    for sheet in sheets:
        frame = pd.read_excel(labels, sheet_name=sheet)
        frame = frame.rename(columns={frame.columns[0]: "ID"})
        frame = frame.drop(columns=[c for c in DROPPED_COLUMNS if c in frame.columns])
        temp = next((c for c in frame.columns if c.upper().startswith("TEM")), None)
        for _, row in frame.iterrows():
            key = str(row.get("ID", "")).strip()
            if not key or key.lower() == "nan":
                continue
            reference[key] = {
                "pulse_rate": _number(row.get("PR")),
                "spo2": _number(row.get("SpO2")),
                "age": _number(row.get("AGE")),
                "skin_tone": (str(row["SKIN TONE"]).strip()
                              if "SKIN TONE" in frame.columns
                              and str(row["SKIN TONE"]) != "nan" else None),
                "_temp_column": temp,
            }

    records: list[SrmcRecord] = []
    for path in sorted(root.rglob("*")):
        if path.suffix.lower() not in {".mp4", ".mov", ".avi", ".mkv"}:
            continue
        parsed = _parse_name(path.stem)
        if parsed is None:
            continue
        row = reference.get(path.stem)
        if row is None and require_reference:
            continue
        row = row or {}
        records.append(SrmcRecord(
            video_id=path.stem,
            path=path,
            subject_id=parsed["subject_id"],
            cohort=parsed["cohort"],
            protocol=parsed["protocol"],
            lighting=parsed["lighting"],
            pulse_rate=row.get("pulse_rate"),
            spo2=row.get("spo2"),
            age=row.get("age"),
            skin_tone=row.get("skin_tone"),
        ))
    return records
