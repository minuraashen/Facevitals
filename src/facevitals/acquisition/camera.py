"""Live camera frame source (OpenCV backend) producing the same ``Frame`` records as files.

Timestamps are taken from a monotonic clock immediately after ``grab()`` returns, relative
to the first accepted frame, so the first frame is at 0 s like a recorded file. This is the
time the frame reached the application: it includes driver/buffer delay (roughly constant)
and its jitter, not the sensor exposure time. On the Raspberry Pi a Picamera2 source with
sensor timestamps can replace this later behind the same ``FrameSource`` interface.

Nothing is stored or written to disk; frames exist only while being processed.
"""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from typing import Self

import cv2

from facevitals.acquisition.base import ReadStats, SourceInfo
from facevitals.acquisition.video_file import fourcc_to_str
from facevitals.contracts import ContractError, Frame

__all__ = ["CameraSource"]


class CameraSource:
    """Iterate a live camera as RGB ``Frame`` records with monotonic-clock timestamps.

    Usage::

        with CameraSource(0, width=1280, height=720, fps=30, duration_s=60) as cam:
            for frame in cam:
                ...
            print(cam.stop_reason, cam.stats.measured_fps)

    Requested width/height/fps are hints; ``info`` holds what the device reports afterwards,
    and ``stats.measured_fps`` what was actually delivered. Iteration ends when
    ``max_frames`` or ``duration_s`` is reached, ``stop()`` is called, or the device fails
    ``max_consecutive_failures`` times in a row. ``stop_reason`` says which.
    ``sequence_id`` counts successfully grabbed frames, so skipped frames leave holes.
    """

    def __init__(
        self,
        device: int | str = 0,
        *,
        width: int | None = None,
        height: int | None = None,
        fps: float | None = None,
        max_frames: int | None = None,
        duration_s: float | None = None,
        source_id: str | None = None,
        max_consecutive_failures: int = 30,
        backend: int = cv2.CAP_ANY,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_frames is not None and max_frames <= 0:
            raise ValueError("max_frames must be positive")
        if duration_s is not None and duration_s <= 0:
            raise ValueError("duration_s must be positive")
        if max_consecutive_failures <= 0:
            raise ValueError("max_consecutive_failures must be positive")

        cap = cv2.VideoCapture(device, backend)
        if not cap.isOpened():
            cap.release()
            raise ContractError(f"cannot open camera: {device!r}")
        if width is not None:
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None:
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if fps is not None:
            cap.set(cv2.CAP_PROP_FPS, fps)
        self._cap: cv2.VideoCapture | None = cap

        self.info = SourceInfo(
            path=f"camera:{device}",
            source_id=source_id if source_id is not None else f"camera{device}",
            codec=fourcc_to_str(cap.get(cv2.CAP_PROP_FOURCC)),
            width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)),
            height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)),
            nominal_fps=float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
            frame_count=0,
            rotation_deg=0,
        )
        self.stats = ReadStats()
        self.stop_reason: str | None = None
        self._max_frames = max_frames
        self._duration_s = duration_s
        self._max_failures = max_consecutive_failures
        self._clock = clock
        self._stop_requested = False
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
        if self.stop_reason is None:
            self.stop_reason = "closed"

    def stop(self) -> None:
        """Request the end of iteration after the current frame (safe from another thread)."""
        self._stop_requested = True

    # ------------------------------------------------------------------ iteration

    def __iter__(self) -> Iterator[Frame]:
        if self._consumed:
            raise RuntimeError("CameraSource can be iterated only once; open a new one")
        if self._cap is None:
            raise RuntimeError("CameraSource is closed")
        self._consumed = True
        return self._run()

    def _finish(self, reason: str) -> None:
        if self.stop_reason is None:
            self.stop_reason = reason

    def _run(self) -> Iterator[Frame]:
        stats = self.stats
        fps = self.info.nominal_fps
        period = 1.0 / fps if fps > 0 else float("nan")
        t0: float | None = None
        last_t: float | None = None
        failures = 0
        index = -1
        try:
            while True:
                cap = self._cap
                if cap is None:
                    self._finish("closed")
                    return
                if self._stop_requested:
                    self._finish("stopped")
                    return
                if not cap.grab():
                    failures += 1
                    if failures >= self._max_failures:
                        self._finish("device_failure")
                        return
                    continue
                now = self._clock()
                failures = 0
                index += 1
                stats.frames_decoded += 1
                if t0 is None:
                    t0 = now
                t = now - t0
                if last_t is not None and t <= last_t:
                    stats.skipped_non_increasing += 1
                    continue
                if self._duration_s is not None and t >= self._duration_s:
                    self._finish("duration")
                    return
                ok, bgr = cap.retrieve()
                if not ok or bgr is None:
                    stats.skipped_retrieve_failed += 1
                    continue
                last_t = t
                stats.record(t, period)
                yield Frame.from_bgr(bgr, t, index, self.info.source_id)
                if self._max_frames is not None and stats.frames_yielded >= self._max_frames:
                    self._finish("max_frames")
                    return
        finally:
            self.close()
