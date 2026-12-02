"""Background patches: what the camera does when there is no pulse.

A facial ROI trace mixes three things: the pulse, the subject moving, and the
scene's illumination drifting or the camera's gain adjusting. On SRMC_N the
third dominates -- a forehead green trace drifts several times the pulse
amplitude across thirty seconds -- and nothing in a single ROI can separate it,
because every facial pixel carries all three.

Patches of background beside the face carry the last two and not the first.
They are the control: whatever appears in them is, by construction, not
cardiac. Tarassenko et al. and Li et al. use exactly this, and the team's own
`base_architecture` keeps the same two patches plus the global frame mean.

This module only *measures* the references. Removing them from a facial signal
is a regression that belongs in the signal stage, where the window length and
the filter are decided.

Two findings from measuring that regression on SRMC_N, so the signal stage does
not have to rediscover them. Band power 0-0.5 Hz is drift, 0.7-3 Hz is where a
pulse would be:

    clip                 none    raw bg   low-passed bg
    S_N34  drift        0.287     0.185           0.166
           pulse band 0.05770   0.08911         0.05634
    S_N44  drift        1.228     0.154           0.134
    (Dim)  pulse band 0.33349   0.44598         0.33744

**Low-pass the reference before subtracting it.** Subtracting the raw
background injects its own broadband shot noise straight into the pulse band -
power there rose by 35-55 % on every clip. Removing only the slow part takes
out *more* drift and leaves the pulse band intact.

**Check that the reference correlates before trusting it.** Where background
and face shared illumination (r = 0.63-0.76) drift fell by up to 87 %. Where
they did not (r = -0.01) the regression was correctly inert. On one clip drift
*rose* despite a high correlation, so a gate on the low-frequency correlation
belongs in front of this, not blind subtraction.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contracts import ContractError, FaceTrack, Frame

__all__ = ["ReferenceExtractor", "ReferenceObservation"]

PATCH_IDS: tuple[str, ...] = ("background_left", "background_right")


def _overlaps(a: tuple[int, int, int, int], b: tuple[float, float, float, float]) -> bool:
    """Does an x0,y0,x1,y1 patch intersect an x,y,w,h box?"""
    ax0, ay0, ax1, ay1 = a
    bx0, by0 = b[0], b[1]
    bx1, by1 = b[0] + b[2], b[1] + b[3]
    return not (ax1 <= bx0 or bx1 <= ax0 or ay1 <= by0 or by1 <= ay0)


@dataclass(frozen=True)
class ReferenceObservation:
    """Per-frame background means, aligned with a ``RoiObservation``.

    Invalid patches carry NaN, never a substituted value: a reference that was
    quietly filled in would subtract something that never happened.
    """

    timestamp_s: float
    sequence_id: int
    patch_ids: tuple[str, ...]
    mean_rgb: np.ndarray        # P x 3, NaN where invalid
    valid: np.ndarray           # P, bool
    pixel_count: np.ndarray     # P
    frame_mean_rgb: np.ndarray  # 3, always finite

    def __post_init__(self) -> None:
        p = len(self.patch_ids)
        mean = np.array(self.mean_rgb, dtype=np.float64)
        valid = np.array(self.valid, dtype=bool)
        counts = np.array(self.pixel_count, dtype=np.int64)
        frame_mean = np.array(self.frame_mean_rgb, dtype=np.float64)

        if mean.shape != (p, 3):
            raise ContractError(f"mean_rgb must be ({p}, 3), got {mean.shape}")
        if valid.shape != (p,) or counts.shape != (p,):
            raise ContractError(f"per-patch vectors must have shape ({p},)")
        if frame_mean.shape != (3,) or not np.all(np.isfinite(frame_mean)):
            raise ContractError("frame_mean_rgb must be 3 finite values")
        if not np.all(np.isfinite(mean[valid])):
            raise ContractError("valid patches must have finite means")
        mean[~valid] = np.nan

        for name, arr in (("mean_rgb", mean), ("valid", valid),
                          ("pixel_count", counts), ("frame_mean_rgb", frame_mean)):
            arr.flags.writeable = False
            object.__setattr__(self, name, arr)

    @property
    def any_valid(self) -> bool:
        return bool(self.valid.any())

    def pooled_mean_rgb(self) -> np.ndarray:
        """Pixel-weighted mean over valid patches; the frame mean if none are."""
        if not self.any_valid:
            return self.frame_mean_rgb
        weights = self.pixel_count[self.valid].astype(np.float64)
        return np.average(self.mean_rgb[self.valid], axis=0, weights=weights)


class ReferenceExtractor:
    """Sample background either side of the face.

    Patches sit level with the face so they see broadly the same illumination,
    and are placed outside the face box with a gap. A patch is invalidated when
    it leaves the frame or touches *any* detected face, the target's or a
    bystander's: background containing a person is not background.

    Parameters
    ----------
    gap_fraction, width_fraction, height_fraction:
        Patch placement, as fractions of the face box.
    min_pixels:
        Below this a patch is reported invalid rather than measured.
    """

    def __init__(
        self,
        patch_ids: tuple[str, ...] = PATCH_IDS,
        gap_fraction: float = 0.12,
        width_fraction: float = 0.40,
        height_fraction: float = 0.70,
        min_pixels: int = 200,
        clip_low: int = 5,
        clip_high: int = 250,
        frame_mean_stride: int = 8,
    ) -> None:
        if len(patch_ids) != 2:
            raise ValueError("two patches are expected, one each side")
        self.patch_ids = tuple(patch_ids)
        self.gap_fraction = float(gap_fraction)
        self.width_fraction = float(width_fraction)
        self.height_fraction = float(height_fraction)
        self.min_pixels = int(min_pixels)
        self.clip_low = int(clip_low)
        self.clip_high = int(clip_high)
        # The fallback reference is a mean over two million pixels, and it was
        # costing a fifth of the whole per-frame budget. Every 8th pixel in
        # each direction is 1/64 of the work; for a mean over that many
        # samples the difference is far below the drift being measured.
        self.frame_mean_stride = max(int(frame_mean_stride), 1)

    def patches(self, frame: Frame, track: FaceTrack) -> dict[str, tuple[int, int, int, int]]:
        """Patch boxes as x0, y0, x1, y1, clamped to the frame."""
        fx, fy, fw, fh = track.bbox_xywh
        gap = self.gap_fraction * fw
        width = self.width_fraction * fw
        height = self.height_fraction * fh
        top = fy + (fh - height) / 2.0

        boxes = {
            self.patch_ids[0]: (fx - gap - width, top, fx - gap, top + height),
            self.patch_ids[1]: (fx + fw + gap, top, fx + fw + gap + width, top + height),
        }
        clamped = {}
        for name, (x0, y0, x1, y1) in boxes.items():
            cx0 = max(round(x0), 0)
            cy0 = max(round(y0), 0)
            cx1 = min(round(x1), frame.width)
            cy1 = min(round(y1), frame.height)
            clamped[name] = (cx0, cy0, max(cx1, cx0), max(cy1, cy0))
        return clamped

    def extract(
        self,
        frame: Frame,
        track: FaceTrack,
        face_boxes: tuple[tuple[float, float, float, float], ...] = (),
    ) -> ReferenceObservation:
        """Measure both patches.

        ``face_boxes`` should carry every face detected this frame, so a patch
        that lands on a bystander is rejected rather than treated as scene.
        """
        boxes = (*face_boxes, track.bbox_xywh)
        p = len(self.patch_ids)
        mean = np.full((p, 3), np.nan)
        counts = np.zeros(p, dtype=np.int64)
        valid = np.zeros(p, dtype=bool)

        for i, name in enumerate(self.patch_ids):
            x0, y0, x1, y1 = self.patches(frame, track)[name]
            if x1 - x0 < 1 or y1 - y0 < 1:
                continue
            if any(_overlaps((x0, y0, x1, y1), box) for box in boxes):
                continue

            pixels = frame.rgb[y0:y1, x0:x1].reshape(-1, 3)
            usable = np.all(
                (pixels >= self.clip_low) & (pixels <= self.clip_high), axis=1
            )
            counts[i] = int(usable.sum())
            if counts[i] < self.min_pixels:
                continue
            mean[i] = pixels[usable].astype(np.float64).mean(axis=0)
            valid[i] = True

        return ReferenceObservation(
            timestamp_s=track.timestamp_s,
            sequence_id=frame.sequence_id,
            patch_ids=self.patch_ids,
            mean_rgb=mean,
            valid=valid,
            pixel_count=counts,
            # The whole-frame mean is a cruder reference but never unavailable,
            # so it is the fallback when both patches are rejected.
            frame_mean_rgb=frame.rgb[::self.frame_mean_stride,
                                     ::self.frame_mean_stride]
            .reshape(-1, 3).astype(np.float64).mean(axis=0),
        )
