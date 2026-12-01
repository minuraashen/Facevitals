"""Bounded timestamped buffer of ROI observations for one target.

Three rules from AGENTS.md are structural here rather than advisory:

* **Bounded.** Storage is a ``deque`` with a hard ``maxlen``, so memory is
  constant however long the run lasts. Nothing accumulates full frames.
* **Reset on identity change.** Samples from two people must never share a
  window; the buffer clears instead of splicing them.
* **No interpolation across gaps.** A gap longer than ``max_gap_s`` means we
  cannot know what happened in between, so the buffer clears rather than
  joining two segments into one apparently continuous signal.

The buffer reports *why* it reset. Callers map that to a ``Validity`` and must
not report a value for the window that spans a reset.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..contracts import RoiObservation, SignalWindow

__all__ = ["AppendResult", "BufferEvent", "RoiRingBuffer"]


class BufferEvent(str, Enum):
    """What happened when an observation was offered to the buffer."""

    APPENDED = "appended"
    RESET_TARGET_CHANGED = "reset_target_changed"
    RESET_GAP = "reset_gap"
    RESET_ROI_LAYOUT_CHANGED = "reset_roi_layout_changed"
    REJECTED_NON_MONOTONIC = "rejected_non_monotonic"


@dataclass(frozen=True)
class AppendResult:
    event: BufferEvent
    n_samples: int
    duration_s: float

    @property
    def did_reset(self) -> bool:
        return self.event.name.startswith("RESET")

    @property
    def accepted(self) -> bool:
        return self.event is not BufferEvent.REJECTED_NON_MONOTONIC


class RoiRingBuffer:
    """Hold the most recent ``window_s`` of observations for a single target.

    Parameters
    ----------
    window_s:
        Observation span to retain. Samples older than this are evicted.
    max_gap_s:
        Longest acceptable interval between consecutive samples. A larger gap
        clears the buffer.
    max_fps:
        Only used to size the hard capacity. It is a memory guard, not an
        assumption about the source: a faster source simply loses its oldest
        samples sooner than the time-based rule would.
    min_samples:
        Below this, :meth:`window` returns ``None`` (the caller reports
        ``WARMING_UP`` or ``INSUFFICIENT_SAMPLES``).
    """

    def __init__(
        self,
        window_s: float = 20.0,
        max_gap_s: float = 0.5,
        max_fps: float = 60.0,
        min_samples: int = 2,
    ) -> None:
        if window_s <= 0:
            raise ValueError("window_s must be positive")
        if max_gap_s <= 0:
            raise ValueError("max_gap_s must be positive")
        self.window_s = float(window_s)
        self.max_gap_s = float(max_gap_s)
        self.min_samples = int(min_samples)
        # Hard bound: the deque can never hold more than this, whatever the
        # source does. This is what makes memory constant over a long run.
        self.capacity = max(int(np.ceil(window_s * max_fps)) + 1, min_samples)
        self._samples: deque[RoiObservation] = deque(maxlen=self.capacity)
        self._target_id: int | None = None
        self._roi_ids: tuple | None = None
        self._last_reset: BufferEvent | None = None

    # -- state -------------------------------------------------------------

    def __len__(self) -> int:
        return len(self._samples)

    @property
    def target_id(self) -> int | None:
        return self._target_id

    @property
    def duration_s(self) -> float:
        if len(self._samples) < 2:
            return 0.0
        return float(self._samples[-1].timestamp_s - self._samples[0].timestamp_s)

    @property
    def is_full(self) -> bool:
        """True once the buffer spans the requested observation window."""
        return self.duration_s >= self.window_s

    @property
    def last_reset(self) -> BufferEvent | None:
        """Why the buffer last cleared. ``None`` if it never has."""
        return self._last_reset

    def reset(self, reason: BufferEvent | None = None) -> None:
        self._samples.clear()
        self._target_id = None
        self._roi_ids = None
        if reason is not None:
            self._last_reset = reason

    # -- ingestion ---------------------------------------------------------

    def append(self, observation: RoiObservation) -> AppendResult:
        """Add one observation, clearing first if continuity is broken."""
        event = BufferEvent.APPENDED

        if self._samples:
            previous = self._samples[-1]

            if observation.target_id != self._target_id:
                self.reset(BufferEvent.RESET_TARGET_CHANGED)
                event = BufferEvent.RESET_TARGET_CHANGED
            elif observation.roi_ids != self._roi_ids:
                self.reset(BufferEvent.RESET_ROI_LAYOUT_CHANGED)
                event = BufferEvent.RESET_ROI_LAYOUT_CHANGED
            elif observation.timestamp_s <= previous.timestamp_s:
                # Out-of-order sample. Dropping it keeps the buffer strictly
                # increasing, which SignalWindow requires.
                return AppendResult(
                    BufferEvent.REJECTED_NON_MONOTONIC, len(self._samples), self.duration_s
                )
            elif observation.timestamp_s - previous.timestamp_s > self.max_gap_s:
                self.reset(BufferEvent.RESET_GAP)
                event = BufferEvent.RESET_GAP

        self._samples.append(observation)
        self._target_id = observation.target_id
        self._roi_ids = observation.roi_ids
        self._evict_old()

        return AppendResult(event, len(self._samples), self.duration_s)

    def _evict_old(self) -> None:
        """Drop samples that fall outside the observation window."""
        if not self._samples:
            return
        newest = self._samples[-1].timestamp_s
        while len(self._samples) > 1 and newest - self._samples[0].timestamp_s > self.window_s:
            self._samples.popleft()

    # -- output ------------------------------------------------------------

    def window(self, require_full: bool = False) -> SignalWindow | None:
        """Current contents as a ``SignalWindow``.

        Returns ``None`` when there is not enough to work with, so the caller
        reports an explicit invalid state instead of a value derived from a
        handful of samples.
        """
        if len(self._samples) < max(self.min_samples, 2):
            return None
        if require_full and not self.is_full:
            return None
        return SignalWindow.from_observations(list(self._samples))

    def coverage(self) -> float:
        """Fraction of buffered ROI samples that are valid, across all ROIs.

        Low coverage means the window is mostly interpolatable holes, which is
        a reason to withhold an estimate rather than to fill them in.
        """
        if not self._samples:
            return 0.0
        valid = np.stack([obs.valid for obs in self._samples])
        return float(valid.mean())
