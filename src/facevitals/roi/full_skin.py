"""Full-face geometric skin region (D50 research candidate F1).

Ported from teammate branch ``origin/round1-preprocessing`` (``roi/regions.py`` ``FULL_SKIN`` and
the geometry in ``roi/face_regions.py``): the MediaPipe face-oval ring, filled in boundary order
(not as a hull, so the cut-outs are not swallowed), minus the convex hulls of each eye together
with its brow and of the lips; then an elliptical erosion of radius
round(0.02 x min(bbox width, height)) to pull the region off the silhouette, keeping the
uneroded mask if erosion would leave fewer than ``min_valid_pixels``.

Differences from the source (D50): pixel membership uses our exact sub-pixel centre rule
(``extract._rasterise``) instead of integer-rounded ``fillPoly``; erosion runs on the region's own
bounding box before clipping to the frame; the per-pixel colour gate / skin model are not ported.
Clipped pixels and validity follow ``RoiExtractor`` as for every ROI. Geometry only, so the pixel
set follows the landmarks and never re-decides per pixel from colour.
"""

from __future__ import annotations

import cv2
import numpy as np

from facevitals.roi.extract import RoiStats, _rasterise, mask_stats

__all__ = ["FACE_OVAL", "LEFT_EYE_BROW", "LIPS", "RIGHT_EYE_BROW", "full_skin_mask", "full_skin_stats"]

SCHEME = "mediapipe_478"
ERODE_FRACTION = 0.02

FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
)
RIGHT_EYE_BROW = (
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
)
LEFT_EYE_BROW = (
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
)
LIPS = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    409, 270, 269, 267, 0, 37, 39, 40, 185,
)
_NAN3 = np.full(3, np.nan)


def full_skin_mask(points: np.ndarray, frame_hw: tuple[int, int], min_valid_pixels: int = 50
                   ) -> tuple[np.ndarray, int, int] | None:
    """(bool mask over the oval's bounding box, x0, y0), or None for unusable landmarks."""
    pts = np.asarray(points, float)
    if pts.ndim != 2 or pts.shape[0] < 468 or not np.all(np.isfinite(pts[list(FACE_OVAL)])):
        return None
    oval = pts[list(FACE_OVAL)]
    x0, y0 = np.floor(oval.min(0)).astype(int)
    x1, y1 = np.ceil(oval.max(0)).astype(int)
    bw, bh = int(x1 - x0 + 1), int(y1 - y0 + 1)
    if bw * bh > 4 * frame_hw[0] * frame_hw[1]:
        return None
    mask = _rasterise(oval, x0, y0, bw, bh) > 0
    for ring in (RIGHT_EYE_BROW, LEFT_EYE_BROW, LIPS):
        cut = pts[list(ring)]
        if not np.all(np.isfinite(cut)):
            continue
        hull = cv2.convexHull(cut.astype(np.float32)).reshape(-1, 2).astype(float)
        mask &= ~(_rasterise(hull, x0, y0, bw, bh) > 0)
    radius = round(min(bw, bh) * ERODE_FRACTION)
    if radius >= 1:
        k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        eroded = cv2.erode(mask.astype(np.uint8), k, borderType=cv2.BORDER_CONSTANT, borderValue=0) > 0
        if int(eroded.sum()) >= min_valid_pixels:
            mask = eroded
    return mask, int(x0), int(y0)


def full_skin_stats(rgb: np.ndarray, points: np.ndarray | None, scheme: str | None, dark_max: int = 5,
                    bright_min: int = 250, min_valid_pixels: int = 50) -> RoiStats:
    """Raw RGB stats of the full-face region; empty stats unless the landmarks are MediaPipe 478."""
    if points is None or scheme != SCHEME:
        return RoiStats(_NAN3, _NAN3, 0, 0.0)
    m = full_skin_mask(points, rgb.shape[:2], min_valid_pixels)
    if m is None:
        return RoiStats(_NAN3, _NAN3, 0, 0.0)
    mask, x0, y0 = m
    return mask_stats(rgb, mask.astype(np.uint8) * 255, x0, y0, dark_max, bright_min)
