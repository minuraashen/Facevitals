"""CHROM on the full-face skin (F1). Formula: ``rppg/classical/chrom.py``."""

from __future__ import annotations

from collections.abc import Iterable

from facevitals.methods.classical import clip_hr
from facevitals.runtime.pipeline import FrameRecord

FORMULA, REGIONS = "chrom", ("full_skin",)


def estimate(records: Iterable[FrameRecord]) -> float | None:
    """HR of one recording (bpm), or None."""
    return clip_hr(records, FORMULA, REGIONS)
