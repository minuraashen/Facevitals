"""Face frontend: detector -> tracker -> designated target, one call per frame.

Outputs ``FaceTrack`` records (contract) for confirmed tracks that have a measured box on this
frame, the target among them, and the target state. When the target exists but has no
measured box this frame (detector missed it), ``target`` is None and the state stays LOCKED:
downstream ROI extraction marks the frame invalid and the buffer's gap rule applies. A change
of ``target_epoch`` means a new target lock: signal buffers must reset.

Every track carries the detector keypoints as landmarks (scheme ``keypoints_mediapipe6`` or
``keypoints_yunet5``). With a landmark model, the **target only** gets the model's landmarks
instead, recomputed every frame; if the model fails, the target keeps its box but has
``landmarks_xy = None`` (its ROIs are invalid for that frame). Old landmarks are never reused.
Before the first lock the model also checks every candidate, so that only a real face is chosen (D109).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field

from facevitals.contracts import FaceTrack, Frame
from facevitals.vision.detectors import FaceDetector
from facevitals.vision.landmarks import LandmarkModel, Landmarks
from facevitals.vision.target import TargetSelector, TargetState
from facevitals.vision.tracking import Track, Tracker

__all__ = ["FaceFrontend", "FrontendResult"]


@dataclass
class FrontendResult:
    timestamp_s: float
    tracks: list[FaceTrack]
    target: FaceTrack | None
    target_id: int | None
    target_state: TargetState
    target_reason: str
    target_epoch: int
    detector_ran: bool
    ms: dict[str, float] = field(default_factory=dict)
    landmarks: Landmarks | None = None  # target landmarks from the landmark model


class FaceFrontend:
    def __init__(self, detector: FaceDetector, tracker: Tracker,
                 selector: TargetSelector | None = None, detect_every_n: int = 1,
                 landmark_model: LandmarkModel | None = None):
        if detect_every_n < 1:
            raise ValueError("detect_every_n must be >= 1")
        self.detector, self.tracker = detector, tracker
        self.selector = selector or TargetSelector()
        self.detect_every_n = detect_every_n
        self.landmark_model = landmark_model
        self._count = 0

    def reset(self) -> None:
        self.tracker.reset()
        self.selector.reset()
        self._count = 0

    def _has_landmarks(self, frame: Frame, tr: Track) -> bool:
        return self.landmark_model.fit(frame.rgb, tuple(float(v) for v in tr.box), tr.keypoints) is not None

    def process(self, frame: Frame, detections=None) -> FrontendResult:
        """``detections`` may be supplied (cached) to skip running the detector."""
        run = self._count % self.detect_every_n == 0
        self._count += 1
        ms = {}
        dets = None
        if run:
            t0 = time.perf_counter()
            if detections is None:
                detections = self.detector.detect(frame.rgb)
            dets = [d for d in detections if d.score >= self.detector.default_threshold]
            ms["detect"] = (time.perf_counter() - t0) * 1e3
        t0 = time.perf_counter()
        tracks = self.tracker.update(dets, frame.timestamp_s, frame.rgb if self.tracker.uses_frames else None)
        target_id = self.selector.update(tracks, frame.timestamp_s, (frame.width, frame.height),
                                         None if self.landmark_model is None else lambda tr: self._has_landmarks(frame, tr))
        ms["track"] = (time.perf_counter() - t0) * 1e3

        out, lm = [], None
        for tr in tracks:
            if not (tr.confirmed and tr.observed):
                continue
            x, y, w, h = (float(v) for v in tr.box)
            if w <= 0 or h <= 0:
                continue
            is_target = tr.track_id == target_id
            points, scheme = tr.keypoints, _KEYPOINT_SCHEMES.get(None if tr.keypoints is None else len(tr.keypoints))
            if scheme is None:
                points = None
            if is_target and self.landmark_model is not None:
                t0 = time.perf_counter()
                lm = self.landmark_model.fit(frame.rgb, (x, y, w, h), tr.keypoints)
                ms["landmarks"] = (time.perf_counter() - t0) * 1e3
                points, scheme = (lm.points, lm.scheme) if lm is not None else (None, None)
            out.append(FaceTrack(
                track_id=tr.track_id, timestamp_s=frame.timestamp_s, bbox_xywh=(x, y, w, h),
                confidence=min(1.0, max(0.0, float(tr.score))),
                is_designated_target=is_target,
                landmarks_xy=points, landmark_scheme=scheme if points is not None else None,
            ))
        target = next((f for f in out if f.is_designated_target), None)
        s = self.selector
        return FrontendResult(frame.timestamp_s, out, target, target_id, s.state, s.reason, s.epoch, run, ms, lm)


_KEYPOINT_SCHEMES = {6: "keypoints_mediapipe6", 5: "keypoints_yunet5"}
