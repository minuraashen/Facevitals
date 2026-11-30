"""Shared pieces of frame sources: source info, timing statistics and the source protocol.

Every source (recorded file, live camera) yields the same ``Frame`` records and reports
timing problems in ``ReadStats`` instead of repairing them.
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Protocol, runtime_checkable

from facevitals.contracts import Frame

__all__ = ["GAP_FACTOR", "HIGH_SPEED_FPS", "FrameSource", "ReadStats", "SourceInfo"]

#: Nominal rates above this are treated as possible slow-motion (high-speed) recordings whose
#: container timestamps may be playback time, not capture time. Flag only; never corrected here.
HIGH_SPEED_FPS = 120.0

#: A frame interval longer than this multiple of the nominal period counts as a gap.
GAP_FACTOR = 1.5


@dataclass(frozen=True)
class SourceInfo:
    """Properties reported by the container or device when opened (not measured from frames).

    For a live camera ``path`` is ``"camera:<device>"`` and ``frame_count`` is 0 (unknown).
    """

    path: str
    source_id: str
    codec: str
    width: int
    height: int
    nominal_fps: float
    frame_count: int
    rotation_deg: int

    @property
    def nominal_duration_s(self) -> float:
        if self.nominal_fps <= 0 or self.frame_count <= 0:
            return float("nan")
        return self.frame_count / self.nominal_fps

    @property
    def possibly_high_speed(self) -> bool:
        """True for suspected slow-motion files; exclude from evaluation until confirmed."""
        return self.nominal_fps > HIGH_SPEED_FPS


@dataclass
class ReadStats:
    """Timing summary of one pass over a source. Bounded memory: no per-frame history."""

    frames_decoded: int = 0
    frames_yielded: int = 0
    skipped_non_increasing: int = 0
    skipped_retrieve_failed: int = 0
    gaps: int = 0
    max_interval_s: float = 0.0
    min_interval_s: float = float("inf")
    first_timestamp_s: float = float("nan")
    last_timestamp_s: float = float("nan")

    def record(self, t: float, nominal_period_s: float) -> None:
        """Account for one accepted frame at time ``t`` (already checked increasing)."""
        if self.frames_yielded == 0:
            self.first_timestamp_s = t
        else:
            interval = t - self.last_timestamp_s
            self.max_interval_s = max(self.max_interval_s, interval)
            self.min_interval_s = min(self.min_interval_s, interval)
            if math.isfinite(nominal_period_s) and interval > GAP_FACTOR * nominal_period_s:
                self.gaps += 1
        self.last_timestamp_s = t
        self.frames_yielded += 1

    @property
    def duration_s(self) -> float:
        """Time from first to last accepted frame; NaN if under 2 frames."""
        if self.frames_yielded < 2:
            return float("nan")
        return self.last_timestamp_s - self.first_timestamp_s

    @property
    def measured_fps(self) -> float:
        """Mean frame rate of accepted frames from their timestamps; NaN if under 2 frames."""
        span = self.duration_s
        if not span > 0:
            return float("nan")
        return (self.frames_yielded - 1) / span


@runtime_checkable
class FrameSource(Protocol):
    """Common interface of recorded and live sources."""

    info: SourceInfo
    stats: ReadStats

    def __iter__(self) -> Iterator[Frame]: ...

    def close(self) -> None: ...
