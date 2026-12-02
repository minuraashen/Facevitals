"""Cached per-clip traces: the expensive part of the pipeline, stored once.

Decoding, landmarks and ROI extraction cost about 50 ms per frame. Everything
after that -- detrend, band-pass, the projections, the spectral peak -- costs
well under a millisecond. So the stages are on opposite sides of a divide:

    decode + landmarks + ROI     ~50 ms/frame    changes almost never
    detrend, band, method, HR    <1 ms/frame     changes constantly

Re-running the first to answer a question about the second means every
experiment takes an hour. A trace holds the output of the first stage for one
clip, about 30 KB, so the whole dataset fits in roughly 9 MB and any later
question runs over all of it in seconds.

What is stored is raw: per-ROI channel means on the 0-255 scale with the DC
level intact, the per-ROI validity mask, the background reference and the
motion measurement. No filtering, no normalisation, no method applied -- those
are exactly the choices a trace exists to let you change.

Nothing identifying is written. The reference pulse rate and the pseudonymous
subject ID travel with the trace; names, wards and diagnoses do not.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from ..contracts import RoiId, RoiObservation

__all__ = ["Trace", "load_trace", "save_trace", "trace_paths"]

FORMAT_VERSION = 1


@dataclass
class Trace:
    """One clip's extracted signals, with the metadata needed to score it."""

    video_id: str
    roi_ids: tuple[RoiId, ...]
    timestamps_s: np.ndarray        # T
    mean_rgb: np.ndarray            # T x K x 3, NaN where invalid
    valid: np.ndarray               # T x K, bool
    motion_px: np.ndarray           # T, NaN where not measured
    background_rgb: np.ndarray      # T x 3, NaN where no reference
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def n_samples(self) -> int:
        return int(self.timestamps_s.shape[0])

    @property
    def effective_fps(self) -> float:
        if self.n_samples < 2:
            return float("nan")
        return float(1.0 / np.median(np.diff(self.timestamps_s)))

    @property
    def reference_pr(self) -> float | None:
        value = self.meta.get("reference_pr")
        return None if value is None else float(value)

    def observations(self) -> list[RoiObservation]:
        """Rebuild the per-frame records, so every downstream stage is reusable.

        Going back through ``RoiObservation`` rather than straight to a window
        keeps the buffer's own rules in play -- gap resets, identity checks,
        calmest-window selection -- instead of reimplementing them here.
        """
        out = []
        k = len(self.roi_ids)
        for i in range(self.n_samples):
            valid = self.valid[i]
            counts = np.where(valid, 1000, 0).astype(np.int64)
            motion = self.motion_px[i]
            out.append(RoiObservation(
                target_id=int(self.meta.get("target_id", 1)),
                timestamp_s=float(self.timestamps_s[i]),
                sequence_id=i,
                roi_ids=self.roi_ids,
                mean_rgb=self.mean_rgb[i],
                # Spatial std is not cached: no method here consumes it, and
                # it would double the file for the organizer baseline alone.
                spatial_std_rgb=np.where(valid[:, None], 0.0, np.nan)
                * np.ones((k, 3)),
                valid_pixel_count=counts,
                visibility=valid.astype(np.float64),
                valid=valid,
                motion_px=None if not np.isfinite(motion) else float(motion),
            ))
        return out

    def background_channel(self, channel: int = 1) -> np.ndarray:
        """One channel of the background reference, green by default."""
        return self.background_rgb[:, channel]


def save_trace(path: str | Path, trace: Trace) -> Path:
    """Write a trace to a compressed ``.npz``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        path,
        format_version=FORMAT_VERSION,
        video_id=trace.video_id,
        roi_ids=np.array([r.value for r in trace.roi_ids]),
        timestamps_s=trace.timestamps_s,
        mean_rgb=trace.mean_rgb,
        valid=trace.valid,
        motion_px=trace.motion_px,
        background_rgb=trace.background_rgb,
        meta_keys=np.array(list(trace.meta.keys()), dtype=object),
        meta_values=np.array([trace.meta[k] for k in trace.meta], dtype=object),
    )
    return path


def load_trace(path: str | Path) -> Trace:
    """Read a trace written by :func:`save_trace`."""
    with np.load(Path(path), allow_pickle=True) as data:
        version = int(data["format_version"])
        if version != FORMAT_VERSION:
            raise ValueError(
                f"trace format {version}, this build reads {FORMAT_VERSION}: "
                "re-extract rather than risk a silent mismatch"
            )
        meta = dict(zip(list(data["meta_keys"]), list(data["meta_values"]),
                        strict=True))
        return Trace(
            video_id=str(data["video_id"]),
            roi_ids=tuple(RoiId(r) for r in data["roi_ids"]),
            timestamps_s=data["timestamps_s"],
            mean_rgb=data["mean_rgb"],
            valid=data["valid"],
            motion_px=data["motion_px"],
            background_rgb=data["background_rgb"],
            meta=meta,
        )


def trace_paths(directory: str | Path) -> list[Path]:
    """Every trace file in a directory, sorted."""
    return sorted(Path(directory).glob("*.npz"))
