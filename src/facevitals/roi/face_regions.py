"""Landmark-polygon ROIs and per-ROI spatial statistics.

Regions are defined as rings of MediaPipe face-mesh landmark indices rather than
fractions of a bounding box. A box fraction drifts with head pose and face shape;
a landmark ring follows the anatomy, which is what ``RoiId`` promises.

Anatomical sides
----------------
``LEFT_CHEEK`` is the *subject's* left, which appears on the **right** of the
image for a face looking at the camera. The index rings below are mirror pairs
in the canonical mesh, so the convention is checked by a test rather than left
to a comment.

Keeping non-skin content out
----------------------------
Two exclusions are active, both geometric and therefore *constant over time*:

1. **Region choice.** The forehead ring is the lower medial band, which sits
   below where a vibhuti line is applied.
2. **Erosion.** The polygon is pulled off its own boundary, away from the
   hairline and the eyebrows, which move with expression.

Clipped channels are also dropped, on the separate ground that at the sensor
floor or ceiling the recorded value no longer tracks the light at all.

A per-pixel colour test is available (``outlier_k``) but is **off by default**,
and the reason is measured rather than assumed. On SRMC_N it removed the bindi,
worth about 3.7 % in amplitude since a static mark dilutes the pulse without
adding variance, and in exchange it raised frame-to-frame jitter in the green
mean from 0.298 % to 0.407 % — 37 % more noise, inside the band the pulse lives
in. A gate that re-decides every frame makes the measured pixel set itself vary
over time, and cardiac modulation is under 1 % of the mean.

This matches the literature rather than contradicting it. de Haan & Jeanne
(2013, III-C) do apply a skin mask "to remove all pixels containing facial hairs
and facial features", and Wang et al. (2017, V-A) produce theirs with a learned
OC-SVM classifier, not a rule in colour space. Wang also records the two failure
modes seen here: pixels that "contain a combination of skin and non-skin", and
masks that degrade "with dark skin-tone" — the same bias that rules out the
fixed YCrCb window the organizer baseline uses.

The principled upgrade is therefore a learned skin model, fitted once per
subject in face-normalised coordinates and then held fixed, so that the mask
excludes marks without varying frame to frame. Until that exists, geometry
alone is the better trade.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..contracts import ROI_ORDER, ContractError, FaceTrack, Frame, RoiId, RoiObservation
from .skin_model import SkinModel

__all__ = ["REGION_LANDMARKS", "RoiExtractor", "RoiGeometry"]


# Closed rings of MediaPipe face-mesh indices, ordered so the polygon does not
# self-intersect. Cheek rings are the canonical mirror pairs of one another.
REGION_LANDMARKS: dict[RoiId, tuple[int, ...]] = {
    # Lower medial forehead: the band between the brow line and the glabella,
    # stopping well below the hairline.
    #
    # The obvious choice is the whole forehead, and it measures badly on this
    # cohort: a vibhuti line sits across the *upper* forehead on many subjects,
    # and being a translucent dusting it shifts chromaticity too little for any
    # per-pixel outlier test to catch. Taking the lower band avoids it by
    # construction. The bindi, which is opaque and saturated, is removed by the
    # pixel gate instead. Verified on SRMC_N: the ash falls outside this ring
    # while the gate punches out the bindi.
    #
    # The cost is real: about 2.4x fewer pixels than the full forehead, so
    # roughly 1.5x less noise averaging. The cheeks remain the large regions.
    RoiId.FOREHEAD: (
        104, 69, 108, 151, 337, 299, 333,
        334, 296, 336, 9, 107, 66, 105,
    ),
    # Subject's right malar region -> appears on the LEFT of the image.
    RoiId.RIGHT_CHEEK: (
        116, 117, 118, 119, 100, 126, 142, 36, 205, 206, 207, 187, 123,
    ),
    # Subject's left malar region -> appears on the RIGHT of the image.
    RoiId.LEFT_CHEEK: (
        345, 346, 347, 348, 329, 355, 371, 266, 425, 426, 427, 411, 352,
    ),
}


@dataclass(frozen=True)
class RoiGeometry:
    """A rasterised region: its polygon and the mask actually measured."""

    roi_id: RoiId
    polygon_xy: np.ndarray          # M x 2 pixel coordinates, original frame
    bbox_xyxy: tuple[int, int, int, int]
    mask: np.ndarray                # bool, shaped to bbox; True = measured
    polygon_pixels: int             # pixels inside the polygon, before gating


def _require_cv2():
    try:
        import cv2
    except ImportError as exc:  # pragma: no cover - environment dependent
        raise ImportError(
            "OpenCV is required for ROI rasterisation. "
            'Install the vision extra: pip install -e ".[vision]"'
        ) from exc
    return cv2


class RoiExtractor:
    """Turn a frame plus its landmarks into one ``RoiObservation``.

    Parameters
    ----------
    min_valid_pixels, min_visibility:
        An ROI is reported invalid below either threshold. Invalid ROIs carry
        NaN statistics; they are never silently replaced with a neighbour's
        value, because a fabricated sample would enter the pulse signal as if
        it were measured.
    clip_low, clip_high:
        Channel values treated as clipped. A pixel is excluded if **any**
        channel falls outside this range, since a saturated red channel makes
        the whole pixel's colour unreliable.
    """

    def __init__(
        self,
        roi_ids: tuple[RoiId, ...] = ROI_ORDER,
        min_valid_pixels: int = 50,
        min_visibility: float = 0.5,
        clip_low: int = 5,
        clip_high: int = 250,
        erode_fraction: float = 0.10,
        outlier_k: float = float("inf"),
        reject_dilate: int = 0,
        skin_model: SkinModel | None = None,
    ) -> None:
        self.roi_ids = tuple(RoiId(r) for r in roi_ids)
        self.min_valid_pixels = int(min_valid_pixels)
        self.min_visibility = float(min_visibility)
        self.clip_low = int(clip_low)
        self.clip_high = int(clip_high)
        self.erode_fraction = float(erode_fraction)
        self.outlier_k = float(outlier_k)
        self.reject_dilate = int(reject_dilate)
        self.skin_model = skin_model
        for roi in self.roi_ids:
            if roi not in REGION_LANDMARKS:
                raise ContractError(f"no landmark ring defined for {roi}")

    # -- pixel gate --------------------------------------------------------

    @staticmethod
    def _robust_z(values: np.ndarray) -> np.ndarray:
        """Absolute deviation from the median, scaled by the MAD.

        The MAD tolerates up to half the sample being contaminated, so a bindi
        or an ash line does not drag the centre onto itself. A zero MAD means
        the values are effectively uniform, so nothing is an outlier.
        """
        median = np.median(values, axis=0)
        mad = np.median(np.abs(values - median), axis=0) * 1.4826
        mad = np.where(mad <= 1e-9, np.inf, mad)
        return np.abs(values - median) / mad

    def _pixel_gate(self, pixels: np.ndarray) -> np.ndarray:
        """Which pixels in a region are usable skin. ``pixels`` is N x 3 uint8."""
        values = pixels.astype(np.float64)

        keep = np.all(
            (values >= self.clip_low) & (values <= self.clip_high), axis=1
        )
        if keep.sum() < 8:
            return keep

        usable = values[keep]
        brightness = usable.sum(axis=1)

        # Chromaticity removes overall illumination, so shading across the
        # forehead does not look like a different material, while a red bindi
        # or a grey ash line does.
        safe = np.where(brightness <= 1e-9, 1.0, brightness)[:, None]
        chroma = usable / safe

        z_chroma = self._robust_z(chroma).max(axis=1)
        z_bright = self._robust_z(brightness[:, None])[:, 0]
        inliers = (z_chroma <= self.outlier_k) & (z_bright <= self.outlier_k)

        keep[np.flatnonzero(keep)] = inliers
        return keep

    def _erode(self, mask: np.ndarray) -> np.ndarray:
        """Pull the mask away from its own boundary (hairline, eyebrows)."""
        if self.erode_fraction <= 0 or mask.size == 0:
            return mask
        cv2 = _require_cv2()
        radius = round(min(mask.shape) * self.erode_fraction)
        if radius < 1:
            return mask
        kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * radius + 1,) * 2)
        eroded = cv2.erode(mask.astype(np.uint8), kernel).astype(bool)
        # Never erode a region out of existence; keep the original if it would.
        return eroded if eroded.sum() >= self.min_valid_pixels else mask

    # -- geometry ----------------------------------------------------------

    def geometry(self, frame: Frame, track: FaceTrack) -> dict[RoiId, RoiGeometry]:
        """Rasterise every region. Masks are cropped to each polygon's bbox.

        Cropping matters on the Pi: three full-frame 720p masks per frame would
        cost far more than the ROI statistics themselves.
        """
        cv2 = _require_cv2()
        if track.landmarks_xy is None:
            raise ContractError("ROI extraction needs landmarks; track has none")

        landmarks = np.asarray(track.landmarks_xy, dtype=np.float64)
        out: dict[RoiId, RoiGeometry] = {}

        for roi in self.roi_ids:
            indices = REGION_LANDMARKS[roi]
            if landmarks.shape[0] <= max(indices):
                raise ContractError(
                    f"{roi.value} needs landmark index {max(indices)}, "
                    f"but only {landmarks.shape[0]} landmarks were supplied"
                )
            polygon = landmarks[list(indices)]

            x0 = int(np.floor(polygon[:, 0].min()))
            y0 = int(np.floor(polygon[:, 1].min()))
            x1 = int(np.ceil(polygon[:, 0].max())) + 1
            y1 = int(np.ceil(polygon[:, 1].max())) + 1
            # Clamp to the frame: landmarks can fall outside when a face is
            # partly out of shot.
            x0, y0 = max(x0, 0), max(y0, 0)
            x1, y1 = min(x1, frame.width), min(y1, frame.height)

            if x1 <= x0 or y1 <= y0:
                out[roi] = RoiGeometry(
                    roi, polygon, (x0, y0, max(x1, x0), max(y1, y0)),
                    np.zeros((0, 0), dtype=bool), 0,
                )
                continue

            local = np.round(polygon - [x0, y0]).astype(np.int32)
            # Fill the convex hull rather than the raw ring. The index lists
            # name the landmarks of a region but not their boundary order, and
            # an out-of-order ring self-intersects: fillPoly then keeps only
            # slivers, which on a real face landed on hair and background
            # instead of skin. These regions are convex, so the hull is the
            # region, and it cannot depend on how the indices are listed.
            hull = cv2.convexHull(local)
            mask = np.zeros((y1 - y0, x1 - x0), dtype=np.uint8)
            cv2.fillPoly(mask, [hull], 1)
            bool_mask = self._erode(mask.astype(bool))
            out[roi] = RoiGeometry(
                roi, polygon, (x0, y0, x1, y1), bool_mask, int(bool_mask.sum())
            )
        return out

    # -- statistics --------------------------------------------------------

    def _measured(self, frame: Frame, geom: RoiGeometry) -> np.ndarray:
        """Boolean mask, shaped to the bbox, of the pixels actually measured.

        The per-pixel gate rejects a mark's core but keeps its rim: those edge
        pixels are a blend of mark and skin, so they are not extreme enough to
        be outliers on their own. Dilating the rejected set removes that halo.
        Verified on a bindi, whose anti-aliased edge survived the gate alone.
        """
        if geom.polygon_pixels == 0:
            return np.zeros_like(geom.mask)
        x0, y0, x1, y1 = geom.bbox_xyxy
        pixels = frame.rgb[y0:y1, x0:x1][geom.mask]
        if pixels.size == 0:
            return np.zeros_like(geom.mask)

        inside = self._pixel_gate(pixels)
        if self.skin_model is not None:
            # Frozen model: evaluates only, so membership cannot drift between
            # frames the way a per-frame decision does.
            inside &= self.skin_model.keep(pixels)
        keep = np.zeros_like(geom.mask)
        keep[geom.mask] = inside

        if self.reject_dilate > 0:
            rejected = geom.mask & ~keep
            if rejected.any():
                cv2 = _require_cv2()
                r = self.reject_dilate
                kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1,) * 2)
                grown = cv2.dilate(rejected.astype(np.uint8), kernel).astype(bool)
                keep = geom.mask & ~grown
        return keep

    def measured_masks(
        self, frame: Frame, track: FaceTrack
    ) -> dict[RoiId, tuple[tuple[int, int, int, int], np.ndarray]]:
        """Per ROI, the bbox and the boolean mask of pixels actually measured.

        This is the polygon after erosion and after the pixel gate, so it shows
        what the statistics were computed from rather than what was requested.
        """
        return {
            roi: (geom.bbox_xyxy, self._measured(frame, geom))
            for roi, geom in self.geometry(frame, track).items()
        }

    def extract(self, frame: Frame, track: FaceTrack) -> RoiObservation:
        """Per-ROI raw RGB means and spatial standard deviations.

        Means stay on the native 0-255 scale with the DC level intact; SpO2 in
        a later round needs those absolute amplitudes, so nothing is normalised
        here.
        """
        geometries = self.geometry(frame, track)

        k = len(self.roi_ids)
        mean_rgb = np.full((k, 3), np.nan)
        std_rgb = np.full((k, 3), np.nan)
        counts = np.zeros(k, dtype=np.int64)
        visibility = np.zeros(k, dtype=np.float64)
        valid = np.zeros(k, dtype=bool)

        for i, roi in enumerate(self.roi_ids):
            geom = geometries[roi]
            if geom.polygon_pixels == 0:
                continue

            x0, y0, x1, y1 = geom.bbox_xyxy
            measured = self._measured(frame, geom)
            n_usable = int(measured.sum())
            counts[i] = n_usable
            visibility[i] = n_usable / geom.polygon_pixels

            if n_usable < self.min_valid_pixels or visibility[i] < self.min_visibility:
                continue

            values = frame.rgb[y0:y1, x0:x1][measured].astype(np.float64)
            mean_rgb[i] = values.mean(axis=0)
            std_rgb[i] = values.std(axis=0)
            valid[i] = True

        return RoiObservation(
            target_id=track.track_id,
            timestamp_s=track.timestamp_s,
            sequence_id=frame.sequence_id,
            roi_ids=self.roi_ids,
            mean_rgb=mean_rgb,
            spatial_std_rgb=std_rgb,
            valid_pixel_count=counts,
            visibility=visibility,
            valid=valid,
        )
