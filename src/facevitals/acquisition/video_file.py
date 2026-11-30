"""Recorded-video frame source with per-frame container timestamps.

The reader returns the video exactly as stored: no resampling, frame skipping or
timestamp repair. Timing problems are counted in ``ReadStats`` and left to the
buffer/validity logic downstream.

Timestamps come from the container presentation time of each decoded frame
(OpenCV ``CAP_PROP_POS_MSEC`` after ``grab()``), never from ``index / nominal_fps``.
On organizer clips these matched ``ffprobe`` frame timestamps within 1.7 ms
(checked 2026-12-01). Values are kept as decoded; e.g. some MOV files report a
small negative first timestamp (-1.7 ms) from their edit list.
"""

from __future__ import annotations

import math
import os
from collections.abc import Iterator
from pathlib import Path
from typing import Self

import cv2

from facevitals.acquisition.base import ReadStats, SourceInfo
from facevitals.contracts import ContractError, Frame

__all__ = ["VideoFileSource", "fourcc_to_str"]


def fourcc_to_str(value: float) -> str:
    code = int(value)
    text = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4)).strip("\x00 ")
    return text if text.isprintable() else ""


class VideoFileSource:
    """Iterate a recorded video as RGB ``Frame`` records with container timestamps.

    Usage::

        with VideoFileSource(path, start_s=5.0, end_s=25.0) as src:
            for frame in src:
                ...
            print(src.stats.measured_fps)

    ``sequence_id`` is the decode index in the file (0-based, counting every decoded frame),
    so frames dropped by the reader leave visible holes in the sequence.
    ``start_s``/``end_s`` select frames with ``start_s <= timestamp < end_s``.
    Rotation metadata is applied by OpenCV (auto-orientation on) and recorded in ``info``.
    A source is single-pass: iterate it, or call ``scan()`` for timing statistics only.
    """

    def __init__(
        self,
        path: str | os.PathLike[str],
        *,
        source_id: str | None = None,
        start_s: float | None = None,
        end_s: float | None = None,
    ) -> None:
        self._path = Path(path)
        if not self._path.is_file():
            raise FileNotFoundError(f"video not found: {self._path}")
        if start_s is not None and end_s is not None and end_s <= start_s:
            raise ValueError(f"end_s ({end_s}) must be greater than start_s ({start_s})")
        self._start_s = start_s
        self._end_s = end_s

        cap = cv2.VideoCapture(str(self._path))
        if not cap.isOpened():
            cap.release()
            raise ContractError(f"cannot open video: {self._path}")
        cap.set(cv2.CAP_PROP_ORIENTATION_AUTO, 1)
        self._cap: cv2.VideoCapture | None = cap

        self.info = SourceInfo(
            path=str(self._path),
            source_id=source_id if source_id is not None else self._path.stem,
            codec=fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            nominal_fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            frame_count=int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
            rotation_deg=round(cap.get(cv2.CAP_PROP_ORIENTATION_META)) % 360,
        )
        self.stats = ReadStats()
        self._consumed = False

    # ------------------------------------------------------------------ lifecycle

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()
            self._cap = None

    # ------------------------------------------------------------------ iteration

    def __iter__(self) -> Iterator[Frame]:
        return self.frames()

    def frames(self) -> Iterator[Frame]:
        """Yield frames once. A second pass needs a new source (stats describe one pass)."""
        self._claim()
        return self._run(retrieve=True)  # type: ignore[return-value]

    def scan(self) -> ReadStats:
        """Read timestamps only (no pixel conversion) and return the timing statistics.

        Uses the same acceptance rules as ``frames()``; much cheaper for dataset inventories.
        """
        self._claim()
        for _ in self._run(retrieve=False):
            pass
        return self.stats

    def _claim(self) -> None:
        if self._consumed:
            raise RuntimeError("VideoFileSource can be iterated only once; open a new one")
        if self._cap is None:
            raise RuntimeError("VideoFileSource is closed")
        self._consumed = True

    def _run(self, retrieve: bool) -> Iterator[Frame | None]:
        cap = self._cap
        stats = self.stats
        fps = self.info.nominal_fps
        period = 1.0 / fps if fps > 0 else float("nan")
        last_t: float | None = None
        index = -1
        try:
            while cap is not None and cap.grab():
                index += 1
                stats.frames_decoded += 1
                t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
                if not math.isfinite(t) or (last_t is not None and t <= last_t):
                    stats.skipped_non_increasing += 1
                    continue
                last_t = t
                if self._start_s is not None and t < self._start_s:
                    continue
                if self._end_s is not None and t >= self._end_s:
                    break
                frame = None
                if retrieve:
                    ok, bgr = cap.retrieve()
                    if not ok or bgr is None:
                        stats.skipped_retrieve_failed += 1
                        continue
                    frame = Frame.from_bgr(bgr, t, index, self.info.source_id)
                stats.record(t, period)
                yield frame
                cap = self._cap  # closed mid-iteration -> stop cleanly
        finally:
            self.close()
