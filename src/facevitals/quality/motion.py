"""Frame-to-frame motion, measured from the landmarks we already have.

de Haan & Jeanne (2013, III-C) do not run their method over a whole recording.
They select the 500 consecutive frames with the least inter-frame motion:

    i_s = argmin_n  sum_{i=n}^{n+499} | I_i(x) - I_{i+1}(x) |            (17)

so their published CHROM figures come from the calmest stretch of each clip,
not from wherever it happens to start. Skipping that while implementing the
rest of the method faithfully would compare against a different experiment.

Their metric is a full-frame intensity difference. This uses landmark
displacement instead, for two reasons: the landmarks are already computed, so
it is free, and a whole-frame difference also responds to things behind the
subject, which is not the motion that matters.

Displacement stays in pixels, as ``RoiObservation.motion_px`` promises. Within
one clip the face size barely changes, so pixels order the frames correctly;
``normalised`` divides by face width when comparing across clips.
"""

from __future__ import annotations

from itertools import pairwise

import numpy as np

__all__ = ["landmark_motion", "motion_series"]


def landmark_motion(
    previous_xy: np.ndarray | None,
    current_xy: np.ndarray | None,
    face_width: float | None = None,
) -> float | None:
    """Median landmark displacement between two frames, in pixels.

    The median, not the mean: a handful of landmarks jump when the mesh
    refits around a blink or an expression, and those should not read as
    whole-head motion.

    Returns ``None`` when there is nothing to compare, which is the honest
    answer for the first frame of a track rather than a zero that would look
    like perfect stillness.
    """
    if previous_xy is None or current_xy is None:
        return None
    previous = np.asarray(previous_xy, dtype=np.float64)
    current = np.asarray(current_xy, dtype=np.float64)
    if previous.shape != current.shape or previous.ndim != 2:
        return None

    displacement = np.hypot(*(current - previous).T)
    motion = float(np.median(displacement))
    if face_width and face_width > 0:
        return motion / float(face_width)
    return motion


def motion_series(landmarks: list[np.ndarray | None]) -> list[float | None]:
    """Motion for each frame in a sequence; the first is ``None``."""
    out: list[float | None] = [None]
    for previous, current in pairwise(landmarks):
        out.append(landmark_motion(previous, current))
    return out
