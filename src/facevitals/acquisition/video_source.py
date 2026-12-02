"""Frame sources: recorded video files and live cameras.

Both sources emit the same ``Frame`` stream so the offline and live paths run
identical downstream code (docs/ROUND1_WORKPLAN.md section 1).

Timing policy
-------------
Timestamps come from the container's presentation timestamps (PTS) whenever the
decoder reports them, never from ``frame_index / nominal_fps``. The official C5
constraint decimates frame rate, so a clip whose header still claims 30 fps may
actually carry 10 fps of frames; index-based timing would report the wrong
sampling rate and the HR estimate would be wrong by the same factor.

When a decoder does not supply usable PTS, the source falls back to nominal
spacing and says so: every frame carries ``metadata["timestamp_source"]`` and
the source exposes :meth:`VideoFileSource.timing_report`. Downstream code must
treat ``"nominal_fps"`` as degraded timing, not as measured truth.
"""

from __future__ import annotations

import time
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol, Self, runtime_checkable

import numpy as np

from ..contracts import ContractError, Frame

__all__ = [
    "FrameSource",
    "LiveCameraSource",
    "TimingReport",
    "VideoFileSource",
]


def _require_cv2():
    """Import OpenCV on demand so the package imports without the vision extra."""
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "OpenCV is required for frame sources. Install the vision extra: "
            'pip install -e ".[vision]"'
        ) from exc
    return cv2


@runtime_checkable
class FrameSource(Protocol):
    """Anything that yields ``Frame`` records in capture order."""

    def frames(self) -> Iterator[Frame]: ...

    def close(self) -> None: ...


@dataclass
class TimingReport:
    """How trustworthy this source's timestamps turned out to be.

    ``nominal_fallbacks`` counts frames whose container PTS was unusable (absent,
    repeated or going backwards) and was replaced by nominal spacing.
    """

    frames_emitted: int = 0
    nominal_fallbacks: int = 0
    decode_failures: int = 0
    first_timestamp_s: float | None = None
    last_timestamp_s: float | None = None
    intervals_s: list[float] = field(default_factory=list)

    @property
    def uses_measured_timestamps(self) -> bool:
        """True only when every emitted frame carried a usable container PTS."""
        return self.frames_emitted > 0 and self.nominal_fallbacks == 0

    @property
    def duration_s(self) -> float:
        if self.first_timestamp_s is None or self.last_timestamp_s is None:
            return 0.0
        return self.last_timestamp_s - self.first_timestamp_s

    @property
    def median_interval_s(self) -> float:
        """Median inter-frame interval; NaN with fewer than two frames."""
        if not self.intervals_s:
            return float("nan")
        return float(np.median(self.intervals_s))

    @property
    def effective_fps(self) -> float:
        """Robust sampling rate. Compare against the container's nominal fps."""
        interval = self.median_interval_s
        if not np.isfinite(interval) or interval <= 0:
            return float("nan")
        return float(1.0 / interval)

    @property
    def max_gap_s(self) -> float:
        return max(self.intervals_s) if self.intervals_s else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "frames_emitted": self.frames_emitted,
            "nominal_fallbacks": self.nominal_fallbacks,
            "decode_failures": self.decode_failures,
            "uses_measured_timestamps": self.uses_measured_timestamps,
            "duration_s": self.duration_s,
            "effective_fps": self.effective_fps,
            "max_gap_s": self.max_gap_s,
        }


class VideoFileSource:
    """Decode a recorded clip into ``Frame`` records with container timestamps.

    Frames are read sequentially; the class never seeks, because seeking by
    ``CAP_PROP_POS_FRAMES`` lands on the nearest keyframe with several backends
    and would silently return different frames than requested.

    Parameters
    ----------
    path:
        Video file to decode.
    source_id:
        Identifier recorded on every frame. Defaults to the file name.
    max_frames:
        Stop after this many frames. Useful for smoke tests.
    target_fps:
        Emit at most this many frames per second, skipping the rest. This is
        plain frame-skip decimation, which is what the official C5 recipe
        specifies, and it is also the cheapest way to cut processing cost:
        every stage downstream runs once per emitted frame.

        Decoding still happens for every frame, since the container does not
        allow otherwise, but decoding is the smallest cost in the chain.
        Timestamps stay the container's own, so the measured rate remains
        truthful rather than assumed.
    """

    def __init__(
        self,
        path: str | Path,
        source_id: str | None = None,
        max_frames: int | None = None,
        target_fps: float | None = None,
    ) -> None:
        self.path = Path(path)
        if not self.path.is_file():
            raise FileNotFoundError(f"Video file not found: {self.path}")
        self.source_id = source_id or self.path.name
        self.max_frames = max_frames
        self.target_fps = float(target_fps) if target_fps else None
        self._capture = None
        self._report = TimingReport()
        self.frames_skipped = 0

    # -- lifecycle ---------------------------------------------------------

    def _open(self):
        cv2 = _require_cv2()
        capture = cv2.VideoCapture(str(self.path))
        if not capture.isOpened():
            raise RuntimeError(f"Could not open video: {self.path}")
        self._capture = capture
        return capture

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    # -- container metadata ------------------------------------------------

    @property
    def nominal_fps(self) -> float:
        """Frame rate claimed by the container header. May disagree with reality."""
        cv2 = _require_cv2()
        capture = self._capture or self._open()
        fps = float(capture.get(cv2.CAP_PROP_FPS))
        return fps if fps > 0 else float("nan")

    @property
    def frame_count(self) -> int:
        """Frame count claimed by the container header. Often approximate."""
        cv2 = _require_cv2()
        capture = self._capture or self._open()
        return int(capture.get(cv2.CAP_PROP_FRAME_COUNT))

    def timing_report(self) -> TimingReport:
        """Timestamp quality observed so far. Complete only after iteration."""
        return self._report

    # -- iteration ---------------------------------------------------------

    def frames(self) -> Iterator[Frame]:
        """Yield frames in decode order with strictly increasing timestamps."""
        cv2 = _require_cv2()
        capture = self._capture or self._open()

        nominal_fps = float(capture.get(cv2.CAP_PROP_FPS))
        fallback_step = 1.0 / nominal_fps if nominal_fps > 0 else 1.0 / 30.0

        sequence_id = 0
        previous_ts: float | None = None
        last_emitted: float | None = None
        min_interval = 1.0 / self.target_fps if self.target_fps else None

        while True:
            if self.max_frames is not None and sequence_id >= self.max_frames:
                break

            ok, bgr = capture.read()
            if not ok or bgr is None:
                break

            # Query PTS *after* read(): with the FFMPEG backend this returns
            # the presentation timestamp of the frame just decoded. Querying
            # before read() instead lags by one frame and repeats at frame 0,
            # which silently shifts every sample by one interval. Verified
            # empirically against a 30 fps clip (frame i -> i * 33.333 ms).
            raw_ms = float(capture.get(cv2.CAP_PROP_POS_MSEC))

            timestamp_s = raw_ms / 1000.0
            timestamp_source = "container_pts"

            usable = np.isfinite(timestamp_s) and (
                previous_ts is None or timestamp_s > previous_ts
            )
            if not usable:
                # Absent, repeated or backwards PTS. Fall back to nominal
                # spacing and record that this frame's timing is not measured.
                base = previous_ts if previous_ts is not None else 0.0
                timestamp_s = base + fallback_step
                timestamp_source = "nominal_fps"
                self._report.nominal_fallbacks += 1

            try:
                frame = Frame.from_bgr(
                    bgr,
                    timestamp_s=timestamp_s,
                    sequence_id=sequence_id,
                    source_id=self.source_id,
                    metadata={
                        "timestamp_source": timestamp_source,
                        "nominal_fps": nominal_fps if nominal_fps > 0 else None,
                        "path": str(self.path),
                    },
                )
            except ContractError:
                self._report.decode_failures += 1
                sequence_id += 1
                continue

            # Decimate after timestamping, so the kept frames carry their real
            # presentation times and the measured rate stays honest.
            # The 0.95 tolerance matters: without it a 30 fps source asked
            # for 10 fps yields 7.5, because three intervals of 1/30 fall a
            # hair short of 1/10 and the fourth frame is taken instead.
            if (min_interval is not None and last_emitted is not None
                    and timestamp_s - last_emitted < min_interval * 0.95):
                self.frames_skipped += 1
                previous_ts = timestamp_s
                sequence_id += 1
                continue
            # Intervals are between *emitted* frames, not decoded ones, or a
            # decimated source would report the rate it was read at rather
            # than the rate everything downstream actually sees.
            previous_emitted, last_emitted = last_emitted, timestamp_s

            if previous_emitted is not None:
                self._report.intervals_s.append(timestamp_s - previous_emitted)
            if self._report.first_timestamp_s is None:
                self._report.first_timestamp_s = timestamp_s
            self._report.last_timestamp_s = timestamp_s
            self._report.frames_emitted += 1

            previous_ts = timestamp_s
            sequence_id += 1
            yield frame

        self.close()


class LiveCameraSource:
    """Capture from an attached camera, timestamped with a monotonic clock.

    Wall-clock time can jump backwards (NTP correction, manual change), which
    would violate the strictly-increasing requirement mid-recording, so the
    source uses ``time.monotonic()`` and reports time since the first frame.
    """

    def __init__(
        self,
        device_index: int = 0,
        source_id: str = "camera",
        request_width: int | None = None,
        request_height: int | None = None,
        request_fps: float | None = None,
        max_frames: int | None = None,
    ) -> None:
        self.device_index = device_index
        self.source_id = source_id
        self.request_width = request_width
        self.request_height = request_height
        self.request_fps = request_fps
        self.max_frames = max_frames
        self._capture = None
        self._report = TimingReport()

    def _open(self):
        cv2 = _require_cv2()
        capture = cv2.VideoCapture(self.device_index)
        if not capture.isOpened():
            raise RuntimeError(f"Could not open camera index {self.device_index}")
        if self.request_width:
            capture.set(cv2.CAP_PROP_FRAME_WIDTH, self.request_width)
        if self.request_height:
            capture.set(cv2.CAP_PROP_FRAME_HEIGHT, self.request_height)
        if self.request_fps:
            capture.set(cv2.CAP_PROP_FPS, self.request_fps)
        self._capture = capture
        return capture

    def close(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()

    def timing_report(self) -> TimingReport:
        return self._report

    def frames(self) -> Iterator[Frame]:
        capture = self._capture or self._open()

        sequence_id = 0
        start = time.monotonic()
        previous_ts: float | None = None

        try:
            while True:
                if self.max_frames is not None and sequence_id >= self.max_frames:
                    break

                ok, bgr = capture.read()
                capture_time = time.monotonic() - start
                if not ok or bgr is None:
                    self._report.decode_failures += 1
                    break

                # A monotonic clock can report the same value twice on coarse
                # timers; nudge forward so timestamps stay strictly increasing.
                if previous_ts is not None and capture_time <= previous_ts:
                    capture_time = previous_ts + 1e-6

                frame = Frame.from_bgr(
                    bgr,
                    timestamp_s=capture_time,
                    sequence_id=sequence_id,
                    source_id=self.source_id,
                    metadata={
                        "timestamp_source": "monotonic_clock",
                        "device_index": self.device_index,
                    },
                )

                if previous_ts is not None:
                    self._report.intervals_s.append(capture_time - previous_ts)
                if self._report.first_timestamp_s is None:
                    self._report.first_timestamp_s = capture_time
                self._report.last_timestamp_s = capture_time
                self._report.frames_emitted += 1

                previous_ts = capture_time
                sequence_id += 1
                yield frame
        finally:
            self.close()
