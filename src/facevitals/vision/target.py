"""Designated-target selection and identity persistence (constraint C3).

The official C3 condition puts a bystander in frame and requires the system to
keep measuring the *designated* person. The organizer's baseline re-decides
"largest face" on every frame with no memory, so the ROI can jump between
people mid-recording with nothing detecting it.

This module makes that failure impossible to miss: a target is designated once,
held by spatial association, and when association fails for longer than the
grace period the tracker reports ``TARGET_LOST`` and issues a *new* identity.
Downstream buffers key on ``track_id``, so a new identity forces a reset rather
than splicing two people's signals into one window.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

import numpy as np

from ..contracts import FaceTrack, Validity
from ..quality import landmark_motion
from .face_landmarks import FaceDetection

__all__ = ["DesignatedTargetTracker", "TargetPolicy", "TargetUpdate", "iou"]


class TargetPolicy(str, Enum):
    """How the measured subject is chosen when no target is held."""

    LARGEST_CENTRAL_AT_START = "largest_central_at_start"
    LARGEST = "largest"


def iou(a: tuple[float, float, float, float], b: tuple[float, float, float, float]) -> float:
    """Intersection over union of two (x, y, w, h) boxes."""
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    x1, y1 = max(ax, bx), max(ay, by)
    x2, y2 = min(ax + aw, bx + bw), min(ay + ah, by + bh)
    if x2 <= x1 or y2 <= y1:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    union = aw * ah + bw * bh - intersection
    return float(intersection / union) if union > 0 else 0.0


@dataclass(frozen=True)
class TargetUpdate:
    """Outcome of one tracker update.

    ``identity_changed`` is the signal buffers must honour: when it is True the
    samples held so far belong to a different person and must be discarded.
    """

    track: FaceTrack | None
    status: Validity
    identity_changed: bool = False
    n_faces: int = 0
    # Median landmark displacement since the previous frame of this same
    # target, in pixels. None on the first frame of a track, and after a
    # reset, because there is nothing to compare against.
    motion_px: float | None = None

    @property
    def has_target(self) -> bool:
        return self.track is not None


class DesignatedTargetTracker:
    """Hold one subject's identity across frames.

    Parameters
    ----------
    policy:
        How to choose a target when none is held.
    min_iou:
        Minimum overlap with the previous box to count as the same person.
        Too low and the tracker will happily jump to a bystander who walks
        past; too high and it drops the target on fast head motion.
    max_lost_s:
        How long association may fail before the target is abandoned. A new
        designation then gets a new ``track_id``, because we cannot prove the
        person who reappeared is the person who left.
    """

    def __init__(
        self,
        policy: TargetPolicy = TargetPolicy.LARGEST_CENTRAL_AT_START,
        min_iou: float = 0.3,
        max_lost_s: float = 0.5,
    ) -> None:
        self.policy = TargetPolicy(policy)
        self.min_iou = float(min_iou)
        self.max_lost_s = float(max_lost_s)

        self._next_track_id = 1
        self._target_id: int | None = None
        self._last_bbox: tuple[float, float, float, float] | None = None
        self._last_seen_s: float | None = None
        self._last_landmarks = None

    # -- state -------------------------------------------------------------

    @property
    def target_id(self) -> int | None:
        return self._target_id

    def reset(self) -> None:
        """Forget the current target. The next designation gets a fresh ID."""
        self._target_id = None
        self._last_bbox = None
        self._last_seen_s = None

    # -- designation -------------------------------------------------------

    def _designate(
        self, detections: list[FaceDetection], frame_size: tuple[int, int]
    ) -> FaceDetection:
        """Choose which face to measure. Called only when no target is held."""
        if self.policy is TargetPolicy.LARGEST:
            return max(detections, key=lambda d: d.area)

        width, height = frame_size
        cx, cy = width / 2.0, height / 2.0
        max_distance = float(np.hypot(cx, cy)) or 1.0

        def score(detection: FaceDetection) -> float:
            fx, fy = detection.center
            distance = float(np.hypot(fx - cx, fy - cy)) / max_distance
            # Area dominates; centrality breaks ties and demotes a large face
            # at the edge of frame in favour of the person facing the camera.
            return detection.area * (1.0 - 0.5 * min(distance, 1.0))

        return max(detections, key=score)

    # -- per-frame update --------------------------------------------------

    def update(
        self,
        detections: list[FaceDetection],
        timestamp_s: float,
        frame_size: tuple[int, int],
    ) -> TargetUpdate:
        """Associate detections with the held target, or designate a new one."""
        n_faces = len(detections)

        if not detections:
            if self._target_id is not None and self._last_seen_s is not None:
                lost_for = timestamp_s - self._last_seen_s
                if lost_for <= self.max_lost_s:
                    # Brief dropout. Keep the identity, report no measurement.
                    return TargetUpdate(None, Validity.NO_FACE, False, 0)
                self.reset()
                return TargetUpdate(None, Validity.TARGET_LOST, True, 0)
            return TargetUpdate(None, Validity.NO_FACE, False, 0)

        identity_changed = False

        if self._target_id is None or self._last_bbox is None:
            chosen = self._designate(detections, frame_size)
            self._target_id = self._next_track_id
            self._next_track_id += 1
            identity_changed = True
        else:
            overlaps = [iou(self._last_bbox, d.bbox_xywh) for d in detections]
            best = int(np.argmax(overlaps))
            if overlaps[best] >= self.min_iou:
                chosen = detections[best]
            else:
                # Nothing overlaps the target. Faces are present, but none of
                # them is demonstrably our subject, so do not adopt one.
                lost_for = (
                    timestamp_s - self._last_seen_s
                    if self._last_seen_s is not None
                    else 0.0
                )
                if lost_for <= self.max_lost_s:
                    return TargetUpdate(None, Validity.NO_FACE, False, n_faces)
                self.reset()
                chosen = self._designate(detections, frame_size)
                self._target_id = self._next_track_id
                self._next_track_id += 1
                identity_changed = True

        # Measured before the new landmarks replace the old ones, and only
        # within one identity: displacement across a target change is not
        # motion, it is a different person.
        motion = None if identity_changed else landmark_motion(
            self._last_landmarks, chosen.landmarks_xy, chosen.bbox_xywh[2])

        self._last_bbox = chosen.bbox_xywh
        self._last_seen_s = timestamp_s
        self._last_landmarks = chosen.landmarks_xy

        track = FaceTrack(
            track_id=self._target_id,
            timestamp_s=timestamp_s,
            bbox_xywh=chosen.bbox_xywh,
            confidence=chosen.confidence,
            is_designated_target=True,
            landmarks_xy=chosen.landmarks_xy,
        )
        return TargetUpdate(track, Validity.OK, identity_changed, n_faces, motion)
