"""Shared by the simple formula methods: 10 s window every 1 s (frozen Round 1 settings), final HR = median."""

from __future__ import annotations

from collections.abc import Iterable, Sequence

import numpy as np

from facevitals.contracts import RoiId, RoiObservation
from facevitals.runtime.pipeline import FrameRecord, SignalStage, apply_overrides, load_config

__all__ = ["clip_hr", "subset", "updates"]


def subset(records: list[FrameRecord], ids: tuple[str, ...]) -> list[FrameRecord]:
    """The same records restricted to the given ROIs (raw values unchanged)."""
    out = []
    for r in records:
        o = r.obs
        if o is not None:
            k = [[x.value for x in o.roi_ids].index(i) for i in ids]
            o = RoiObservation(o.target_id, o.timestamp_s, o.sequence_id, tuple(RoiId(i) for i in ids), o.mean_rgb[k],
                               o.spatial_std_rgb[k], o.valid_pixel_count[k], o.visibility[k], o.valid[k], o.motion_px)
        out.append(FrameRecord(r.timestamp_s, r.sequence_id, r.target_id, r.epoch, r.target_state, o))
    return out


def updates(records: Iterable[FrameRecord], formula: str, regions: Sequence[str]) -> list[tuple[float, float]]:
    """(time, HR) of every valid 1 s update."""
    formulas = list(dict.fromkeys(["chrom", formula]))  # CHROM always runs: the frozen quality gate compares POS with it
    cfg = apply_overrides(load_config(), [f"roi.ids={list(regions)}", f"rppg.methods={formulas}"])
    up = SignalStage.from_config(cfg).replay(subset(records, regions))
    return [(u.output_timestamp_s, u.results[formula].value) for u in up if u.results[formula].value is not None]


def clip_hr(records: Iterable[FrameRecord], formula: str, regions: Sequence[str]) -> float | None:
    """One HR per recording, or None without a valid update."""
    v = [h for _, h in updates(records, formula, regions)]
    return float(np.median(v)) if v else None
