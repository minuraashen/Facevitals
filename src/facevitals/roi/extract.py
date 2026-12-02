"""Per-frame raw RGB statistics of the target's forehead and cheek polygons.

Coordinates are continuous native-frame pixels: pixel (i, j) covers [i, i+1) x [j, j+1), so a
pixel is inside a polygon when its centre (i + 0.5, j + 0.5) is (even-odd rule, half-open
edges, so adjacent polygons never share a pixel). Each polygon is rasterised only over its own
bounding box (never a full-frame mask), with exact sub-pixel vertices.

Per ROI:
- ``visibility`` = polygon pixels inside the frame / all polygon pixels;
- clipped pixels (any channel <= ``dark_max`` or >= ``bright_min``) are excluded: they carry
  no pulse and bias the mean;
- ``mean_rgb`` / ``spatial_std_rgb`` (population std) over the remaining pixels, raw 0-255,
  no normalisation;
- valid only if ``valid_pixel_count >= min_valid_pixels`` and ``visibility >= min_visibility``.
  Invalid ROIs carry NaN (contract), never a stale or guessed value.

Pooled ROIs (``pools``: output id -> component region ids, e.g. the 21 face-frame patches of
D33/D38): exact pixel-weighted pool of the components' unclipped pixels (mean, and SD from the
pooled second moments); count = sum of component counts; visibility = minimum component
visibility; valid only when **every** component is valid in that frame (the composition never
changes from frame to frame). Components are disjoint by the half-open pixel rule, so the pool
equals the mean over the union of their pixels. Benchmarks use the same ``pool_stats``.

``full_skin`` (D50 research) is a mask, not a polygon: the MediaPipe 478 face oval minus the
eye/brow and lip hulls, eroded (``roi/full_skin.py``); invalid for other landmark schemes.

A frame where the target has no landmarks gives an observation with every ROI invalid.
``motion_px`` is the target box-centre displacement since the previous observation of the
same target and epoch (None for the first one, or after a frame without a box).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import NamedTuple

import cv2
import numpy as np

from facevitals.contracts import FaceTrack, Frame, RoiId, RoiObservation
from facevitals.vision.landmarks import extra_polygons, roi_polygons

__all__ = ["RoiExtractor", "RoiStats", "mask_moments", "mask_stats", "polygon_mask", "polygon_stats", "pool_stats"]

class RoiStats(NamedTuple):
    mean: np.ndarray  # 3, raw RGB, NaN when no pixel counted
    std: np.ndarray  # 3
    count: int  # unclipped pixels inside the polygon and the frame
    visibility: float  # polygon pixels inside the frame / all polygon pixels


_NAN3 = np.full(3, np.nan)


def _rasterise(poly: np.ndarray, x0: int, y0: int, bw: int, bh: int) -> np.ndarray:
    """uint8 mask (bh x bw, 255 inside) of pixels whose centres lie inside ``poly``.

    Vectorised scanline fill: per pixel row, the x where each edge crosses the row centre
    (edge counted when y_low <= yc < y_high), sorted and paired; pixel i is in a span
    [xa, xb) when xa <= i + 0.5 < xb.
    """
    yc = y0 + np.arange(bh)[:, None] + 0.5
    p, q = poly, np.roll(poly, -1, axis=0)
    lo, hi = np.minimum(p[:, 1], q[:, 1]), np.maximum(p[:, 1], q[:, 1])
    cross = (yc >= lo) & (yc < hi)  # rows x edges; horizontal edges never cross
    dy = np.where(q[:, 1] != p[:, 1], q[:, 1] - p[:, 1], 1.0)
    xs = np.where(cross, p[:, 0] + (yc - p[:, 1]) * (q[:, 0] - p[:, 0]) / dy, np.inf)
    if xs.shape[1] % 2:  # odd edge count: pad so crossings pair up
        xs = np.hstack([xs, np.full((bh, 1), np.inf)])
    xs.sort(axis=1)
    xa, xb = xs[:, 0::2], xs[:, 1::2]
    keep = np.isfinite(xa) & np.isfinite(xb)
    start = np.clip(np.ceil(xa - 0.5) - x0, 0, bw).astype(np.int64)
    end = np.clip(np.ceil(xb - 0.5) - x0, 0, bw).astype(np.int64)
    rows = np.broadcast_to(np.arange(bh)[:, None], xa.shape)
    edges = np.zeros((bh, bw + 1), np.int32)
    np.add.at(edges, (rows[keep], start[keep]), 1)
    np.add.at(edges, (rows[keep], end[keep]), -1)
    return (np.cumsum(edges[:, :bw], axis=1) > 0).astype(np.uint8) * 255


def polygon_stats(rgb: np.ndarray, polygon: np.ndarray, dark_max: int = 5, bright_min: int = 250) -> RoiStats:
    """Raw RGB mean/std of the unclipped pixels inside ``polygon`` (N x 2, native px)."""
    poly = np.asarray(polygon, float)
    if poly.ndim != 2 or poly.shape[0] < 3 or not np.all(np.isfinite(poly)):
        return RoiStats(_NAN3, _NAN3, 0, 0.0)
    h, w = rgb.shape[:2]
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bw * bh > 4 * h * w:  # degenerate landmarks far outside the frame
        return RoiStats(_NAN3, _NAN3, 0, 0.0)
    return mask_stats(rgb, _rasterise(poly, x0, y0, bw, bh), x0, y0, dark_max, bright_min)


def mask_stats(rgb: np.ndarray, mask: np.ndarray, x0: int, y0: int, dark_max: int = 5,
               bright_min: int = 250) -> RoiStats:
    """Raw RGB mean/std of the unclipped pixels of a region mask (uint8/bool, bh x bw) whose
    top-left pixel is (x0, y0) in the frame; the mask may extend beyond the frame."""
    h, w = rgb.shape[:2]
    bh, bw = mask.shape
    x1, y1 = x0 + bw - 1, y0 + bh - 1
    total = int(np.count_nonzero(mask))
    if total == 0:
        return RoiStats(_NAN3, _NAN3, 0, 0.0)
    # intersect the bounding box with the frame
    fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x1 + 1, w), min(y1 + 1, h)
    if fx0 >= fx1 or fy0 >= fy1:
        return RoiStats(_NAN3, _NAN3, 0, 0.0)
    m = mask[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0]
    inside = int(np.count_nonzero(m))
    crop = rgb[fy0:fy1, fx0:fx1]
    ok = (crop.min(axis=2) > dark_max) & (crop.max(axis=2) < bright_min)
    m = np.where(ok & (m > 0), 255, 0).astype(np.uint8)
    count = int(np.count_nonzero(m))
    if count == 0:
        return RoiStats(_NAN3, _NAN3, 0, inside / total)
    mean, std = cv2.meanStdDev(np.ascontiguousarray(crop), mask=m)
    return RoiStats(mean.ravel().astype(float), std.ravel().astype(float), count, inside / total)


def mask_moments(rgb: np.ndarray, mask: np.ndarray, x0: int, y0: int, dark_max: int = 5,
                 bright_min: int = 250) -> tuple[int, np.ndarray, np.ndarray]:
    """(count, mean RGB, RGB correlation V^T V / N) over exactly the pixels ``mask_stats`` uses
    (inside the frame, unclipped). Research use (2SR, D54); NaN when no pixel counts."""
    h, w = rgb.shape[:2]
    bh, bw = mask.shape
    fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x0 + bw, w), min(y0 + bh, h)
    if fx0 >= fx1 or fy0 >= fy1:
        return 0, np.full(3, np.nan), np.full((3, 3), np.nan)
    m = mask[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] > 0
    crop = rgb[fy0:fy1, fx0:fx1]
    ok = m & (crop.min(axis=2) > dark_max) & (crop.max(axis=2) < bright_min)
    v = crop[ok].astype(np.float64)
    if v.shape[0] == 0:
        return 0, np.full(3, np.nan), np.full((3, 3), np.nan)
    return int(v.shape[0]), v.mean(0), (v.T @ v) / v.shape[0]


def polygon_mask(polygon: np.ndarray, frame_hw: tuple[int, int]) -> tuple[np.ndarray, int, int] | None:
    """(uint8 mask over the polygon's bounding box, x0, y0) by the pixel-centre rule, or None."""
    poly = np.asarray(polygon, float)
    if poly.ndim != 2 or poly.shape[0] < 3 or not np.all(np.isfinite(poly)):
        return None
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bw * bh > 4 * frame_hw[0] * frame_hw[1]:
        return None
    return _rasterise(poly, x0, y0, bw, bh), int(x0), int(y0)


def pool_stats(mean: np.ndarray, std: np.ndarray, count: np.ndarray, vis: np.ndarray,
               valid: np.ndarray) -> tuple[np.ndarray, np.ndarray, int, float, bool]:
    """Pixel-weighted pool of K components (K x 3 mean / std, K counts, visibility, validity).

    Returns (mean, std, count, visibility, valid); mean / std are NaN unless every component is
    valid and the total count is positive.
    """
    c = np.asarray(count, float)
    total, v = float(c.sum()), float(np.min(vis)) if len(vis) else 0.0
    if not (len(valid) and np.all(valid) and total > 0):
        return np.full(3, np.nan), np.full(3, np.nan), int(total), v, False
    w = c / total
    m = np.asarray(mean, float)
    pooled = (w[:, None] * m).sum(0)
    second = (w[:, None] * (np.asarray(std, float) ** 2 + m**2)).sum(0)
    return pooled, np.sqrt(np.maximum(second - pooled**2, 0.0)), int(total), v, True


class RoiExtractor:
    """Target landmarks -> ``RoiObservation`` (one per frame while a target exists)."""

    def __init__(self, roi_ids: Sequence[str | RoiId] = (RoiId.FOREHEAD, RoiId.LEFT_CHEEK, RoiId.RIGHT_CHEEK),
                 min_valid_pixels: int = 50, min_visibility: float = 0.5,
                 dark_max: int = 5, bright_min: int = 250, pools: Mapping[str, Sequence[str]] | None = None):
        self.roi_ids = tuple(RoiId(r) for r in roi_ids)
        self.pools = {RoiId(k): tuple(RoiId(c) for c in v) for k, v in (pools or {}).items()}
        if any(not v for v in self.pools.values()):
            raise ValueError("a pool needs at least one component")
        if not self.roi_ids or len(set(self.roi_ids)) != len(self.roi_ids):
            raise ValueError("roi_ids must be non-empty and unique")
        if min_valid_pixels < 1 or not 0.0 <= min_visibility <= 1.0 or not 0 <= dark_max < bright_min <= 255:
            raise ValueError("bad ROI thresholds")
        self.min_valid_pixels, self.min_visibility = int(min_valid_pixels), float(min_visibility)
        self.dark_max, self.bright_min = int(dark_max), int(bright_min)
        self._last: tuple[int, int, np.ndarray] | None = None  # (target_id, epoch, box centre)
        base = {RoiId.FOREHEAD, RoiId.LEFT_CHEEK, RoiId.RIGHT_CHEEK, RoiId.FULL_SKIN}
        needed = [c for r in self.roi_ids for c in self.pools.get(r, (r,))]
        self._needs_extra = any(r not in base for r in needed)

    @classmethod
    def from_config(cls, cfg: Mapping) -> RoiExtractor:
        keys = ("min_valid_pixels", "min_visibility", "dark_max", "bright_min", "pools")
        return cls(roi_ids=cfg.get("ids", ("forehead", "left_cheek", "right_cheek")),
                   **{k: cfg[k] for k in keys if k in cfg})

    def reset(self) -> None:
        self._last = None

    def extract(self, frame: Frame, target_id: int, polygons: Mapping[str, np.ndarray] | None,
                motion_px: float | None = None, landmarks: np.ndarray | None = None,
                scheme: str | None = None) -> RoiObservation:
        k = len(self.roi_ids)
        mean, std = np.full((k, 3), np.nan), np.full((k, 3), np.nan)
        count, vis, valid = np.zeros(k, np.int64), np.zeros(k), np.zeros(k, bool)
        cache: dict[RoiId, tuple] = {}

        def single(rid: RoiId) -> tuple:
            if rid not in cache:
                poly = None if polygons is None else polygons.get(rid.value)
                if rid is RoiId.FULL_SKIN:
                    from facevitals.roi.full_skin import full_skin_stats

                    s = full_skin_stats(frame.rgb, landmarks if polygons is not None else None, scheme,
                                        self.dark_max, self.bright_min, self.min_valid_pixels)
                    ok = s.count >= self.min_valid_pixels and s.visibility >= self.min_visibility
                    cache[rid] = (s.mean if ok else np.full(3, np.nan), s.std if ok else np.full(3, np.nan),
                                  s.count, min(1.0, max(0.0, s.visibility)), ok)
                elif poly is None:
                    cache[rid] = (np.full(3, np.nan), np.full(3, np.nan), 0, 0.0, False)
                else:
                    s = polygon_stats(frame.rgb, poly, self.dark_max, self.bright_min)
                    v = min(1.0, max(0.0, s.visibility))
                    ok = s.count >= self.min_valid_pixels and s.visibility >= self.min_visibility
                    cache[rid] = (s.mean if ok else np.full(3, np.nan), s.std if ok else np.full(3, np.nan),
                                  s.count, v, ok)
            return cache[rid]

        for i, rid in enumerate(self.roi_ids):
            if rid in self.pools:
                comps = [single(c) for c in self.pools[rid]]
                m, sd, n, v, ok = pool_stats(np.array([c[0] for c in comps]), np.array([c[1] for c in comps]),
                                             np.array([c[2] for c in comps]), np.array([c[3] for c in comps]),
                                             np.array([c[4] for c in comps]))
            else:
                m, sd, n, v, ok = single(rid)
            count[i], vis[i], valid[i] = n, v, ok
            if ok:
                mean[i], std[i] = m, sd
        return RoiObservation(target_id=target_id, timestamp_s=frame.timestamp_s, sequence_id=frame.sequence_id,
                              roi_ids=self.roi_ids, mean_rgb=mean, spatial_std_rgb=std,
                              valid_pixel_count=count, visibility=vis, valid=valid, motion_px=motion_px)

    def process(self, frame: Frame, target_id: int | None, target: FaceTrack | None,
                epoch: int = 0) -> RoiObservation | None:
        """One frontend step -> observation. None when there is no target at all.

        ``target`` is the target's ``FaceTrack`` this frame, or None when it was not measured
        (all ROIs invalid). Polygons come from the target's own landmarks and scheme.
        """
        if target_id is None:
            self._last = None
            return None
        motion, polygons, points, scheme = None, None, None, None
        if target is not None:
            x, y, w, h = target.bbox_xywh
            c = np.array([x + w / 2, y + h / 2])
            if self._last is not None and self._last[:2] == (target_id, epoch):
                motion = float(np.linalg.norm(c - self._last[2]))
            self._last = (target_id, epoch, c)
            if target.landmarks_xy is not None:
                polygons = roi_polygons(target.landmarks_xy, target.landmark_scheme)
                points, scheme = target.landmarks_xy, target.landmark_scheme
                if self._needs_extra and polygons is not None:
                    extra = extra_polygons(target.landmarks_xy, target.landmark_scheme)
                    polygons = polygons | (extra or {})
        else:
            self._last = None
        return self.extract(frame, target_id, polygons, motion, points, scheme)
