"""Designated-target policy for C3 (one target among several faces, never switched).

States: ``SEARCHING`` -> ``LOCKED`` -> ``LOST``.

* Designation (automatic, ``largest_central_at_start``): once confirmed tracks have been
  visible for ``designation_window_s``, lock on the track with the best
  area x centrality score. With a landmark check (``has_landmarks``), only a track that was
  checked for a whole window and had face landmarks in more than half of those checks can be
  chosen, so a larger object that is not a face is passed over (D109). If there is none, keep
  searching. ``designate(track_id)`` is the operator override.
* Locked: the target track ID never changes to another face. Other faces are bystanders.
* Lost: the target track was deleted (no detection for the tracker's ``max_missed_s``).
  Re-acquisition only within ``reacquire_window_s``, and only if exactly one confirmed track
  that started *after* the target's last detection lies inside the gate around the target's
  last box (IoU >= ``gate_iou`` or centre distance <= ``gate_centre_frac`` x last width), and
  no other face lies in the gate. Otherwise the target stays lost until ``reset()`` or an
  operator ``designate()``; there is no automatic re-designation (that is how a system would
  latch onto a bystander after the patient leaves).
"""

from __future__ import annotations

import math
from collections.abc import Callable
from enum import Enum

import numpy as np

from facevitals.vision.tracking import Track, iou_xywh

__all__ = ["TargetSelector", "TargetState"]


class TargetState(str, Enum):
    SEARCHING = "searching"
    LOCKED = "locked"
    LOST = "lost"


class TargetSelector:
    def __init__(self, designation_window_s: float = 1.0, reacquire_window_s: float = 2.0,
                 gate_iou: float = 0.3, gate_centre_frac: float = 0.5, centre_weight: float = 0.5):
        self.designation_window_s = designation_window_s
        self.reacquire_window_s = reacquire_window_s
        self.gate_iou, self.gate_centre_frac = gate_iou, gate_centre_frac
        self.centre_weight = centre_weight
        self.reset()

    def reset(self) -> None:
        self.state = TargetState.SEARCHING
        self.target_id: int | None = None
        self.reason = "no_face"
        self._first_seen: float | None = None
        self._checks: dict[int, tuple[float, list[tuple[float, bool]]]] = {}  # track -> first time, last window of checks
        self._last_box: np.ndarray | None = None
        self._last_det_t: float | None = None
        self._lost_t: float | None = None
        self.epoch = 0  # increments on every new lock (buffers must reset when it changes)

    def designate(self, track_id: int) -> None:
        """Operator selection: lock on ``track_id`` immediately."""
        self.target_id, self.state, self.reason = track_id, TargetState.LOCKED, "operator"
        self.epoch += 1

    def _score(self, tr: Track, frame_wh: tuple[int, int]) -> float:
        w, h = frame_wh
        x, y, bw, bh = tr.box
        d = math.hypot(x + bw / 2 - w / 2, y + bh / 2 - h / 2) / (0.5 * math.hypot(w, h))
        return bw * bh * (1.0 - self.centre_weight * min(d, 1.0))

    def _in_gate(self, box) -> bool:
        lb = self._last_box
        if iou_xywh(box, lb) >= self.gate_iou:
            return True
        d = math.hypot(box[0] + box[2] / 2 - lb[0] - lb[2] / 2, box[1] + box[3] / 2 - lb[1] - lb[3] / 2)
        return d <= self.gate_centre_frac * lb[2]

    def _faces(self, confirmed: list[Track], t: float, has_landmarks: Callable[[Track], bool]) -> list[Track]:
        """Check every measured track on this frame; returns those that proved to be a face over the last window."""
        out, checks = [], {}
        for tr in confirmed:
            first, seen = self._checks.get(tr.track_id, (t, []))
            if tr.observed:
                seen = [*seen, (t, has_landmarks(tr))]
            seen = [s for s in seen if s[0] >= t - self.designation_window_s]
            checks[tr.track_id] = first, seen
            if t - first >= self.designation_window_s and 2 * sum(ok for _, ok in seen) > len(seen):
                out.append(tr)
        self._checks = checks
        return out

    def update(self, tracks: list[Track], t: float, frame_wh: tuple[int, int],
               has_landmarks: Callable[[Track], bool] | None = None) -> int | None:
        """Advance the policy for one frame; returns the target track ID (or None).

        ``has_landmarks``: does the landmark model find a face in this track's box on this frame? Only asked
        while searching. None = no landmark model, every confirmed track counts as a face.
        """
        confirmed = [tr for tr in tracks if tr.confirmed]
        by_id = {tr.track_id: tr for tr in tracks}
        just_locked = False

        if self.state == TargetState.SEARCHING:
            if not confirmed:
                self._first_seen, self.reason, self._checks = None, "no_face", {}
                return None
            if self._first_seen is None:
                self._first_seen = t
            faces = confirmed if has_landmarks is None else self._faces(confirmed, t, has_landmarks)
            if t - self._first_seen < self.designation_window_s:
                self.reason = "designating"
                return None
            if not faces:
                self.reason = "no_landmarks"
                return None
            best = max(faces, key=lambda tr: self._score(tr, frame_wh))
            self.target_id, self.state, self.reason = best.track_id, TargetState.LOCKED, "designated"
            self.epoch += 1
            just_locked = True

        if self.state == TargetState.LOCKED:
            tr = by_id.get(self.target_id)
            if tr is None:
                self.state, self.reason, self._lost_t = TargetState.LOST, "track_deleted", t
            else:
                if tr.source == "detection":
                    self._last_det_t = tr.last_det_t
                self._last_box = np.array(tr.box, float)
                if not just_locked:
                    self.reason = "tracking" if tr.observed else "target_missed"
                return self.target_id

        # LOST
        if self._last_box is None or self._lost_t is None:
            return None
        if t - self._lost_t > self.reacquire_window_s:
            self.reason = "lost_permanent"
            return None
        last_det = self._last_det_t if self._last_det_t is not None else -math.inf
        in_gate = [tr for tr in confirmed if self._in_gate(tr.box)]
        new_in_gate = [tr for tr in in_gate if tr.first_t > last_det]
        if len(in_gate) == 1 and len(new_in_gate) == 1:
            self.target_id, self.state, self.reason = new_in_gate[0].track_id, TargetState.LOCKED, "reacquired"
            self._last_box = np.array(new_in_gate[0].box, float)
            self.epoch += 1
            return self.target_id
        self.reason = "ambiguous" if len(in_gate) > 1 else "lost"
        return None
