"""CHROM on forehead + both cheeks (R0): the first baseline. Formula: ``rppg/classical/chrom.py``."""

from __future__ import annotations

from collections.abc import Iterable

from facevitals.methods.classical import clip_hr
from facevitals.runtime.pipeline import FrameRecord

FORMULA, REGIONS = "chrom", ("forehead", "left_cheek", "right_cheek")


def estimate(records: Iterable[FrameRecord]) -> float | None:
    """HR of one recording (bpm), or None."""
    return clip_hr(records, FORMULA, REGIONS)
