"""Which MediaPipe mesh landmarks define each ROI.

Two shapes of region are needed.

*Patches* (forehead, cheeks) are small and convex, so a convex hull of their
landmarks is the region. The index lists name the landmarks of an area but not
their boundary order, and an out-of-order ring self-intersects; taking the hull
removes that dependency.

*Full skin* is the face oval with the eyes, brows and mouth cut out. It is not
convex and it has holes, so its outline is filled as an ordered ring and the
excluded areas are subtracted.
"""

from __future__ import annotations

from dataclasses import dataclass, field

from ..contracts import RoiId

__all__ = ["REGION_LANDMARKS", "RegionSpec"]


@dataclass(frozen=True)
class RegionSpec:
    """How to rasterise one region from mesh landmarks.

    ``erode_fraction`` is per region because the right inset depends on the
    region's size: a tenth of a thin forehead band is a few pixels, while a
    tenth of the face oval would remove the cheeks entirely.
    """

    outline: tuple[int, ...]
    exclusions: tuple[tuple[int, ...], ...] = ()
    use_hull: bool = True
    erode_fraction: float | None = None
    landmarks: tuple[int, ...] = field(init=False)

    def __post_init__(self) -> None:
        used = set(self.outline)
        for excl in self.exclusions:
            used |= set(excl)
        object.__setattr__(self, "landmarks", tuple(sorted(used)))


# Canonical MediaPipe rings, in boundary order where order matters.
_FACE_OVAL = (
    10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365,
    379, 378, 400, 377, 152, 148, 176, 149, 150, 136, 172, 58, 132, 93,
    234, 127, 162, 21, 54, 103, 67, 109,
)
# Eye plus brow together, so the gap between them is cut out as well.
_RIGHT_EYE_BROW = (
    33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246,
    70, 63, 105, 66, 107, 55, 65, 52, 53, 46,
)
_LEFT_EYE_BROW = (
    263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466,
    300, 293, 334, 296, 336, 285, 295, 282, 283, 276,
)
_LIPS = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291,
    409, 270, 269, 267, 0, 37, 39, 40, 185,
)


REGION_LANDMARKS: dict[RoiId, RegionSpec] = {
    # Lower medial forehead: the band between the brow line and the glabella,
    # stopping well below the hairline.
    #
    # The obvious choice is the whole forehead, and it measures badly on this
    # cohort: a vibhuti line sits across the *upper* forehead on many subjects,
    # and being a translucent dusting it shifts chromaticity too little for any
    # per-pixel outlier test to catch. Taking the lower band avoids it by
    # construction; the bindi, opaque and saturated, is removed by the skin
    # model instead.
    RoiId.FOREHEAD: RegionSpec(
        outline=(104, 69, 108, 151, 337, 299, 333, 334, 296, 336, 9, 107, 66, 105),
    ),
    # Subject's right malar region -> appears on the LEFT of the image.
    RoiId.RIGHT_CHEEK: RegionSpec(
        outline=(116, 117, 118, 119, 100, 126, 142, 36, 205, 206, 207, 187, 123),
    ),
    # Subject's left malar region -> appears on the RIGHT of the image.
    RoiId.LEFT_CHEEK: RegionSpec(
        outline=(345, 346, 347, 348, 329, 355, 371, 266, 425, 426, 427, 411, 352),
    ),
    # All visible facial skin. Pulse modulation is about 1 % of the mean, so
    # signal-to-noise improves as the square root of the pixel count: this
    # region carries roughly an order of magnitude more pixels than the three
    # patches together. It is also what measured best on SRMC_N in the team's
    # own experiments, and what Wang et al. (2017) and de Haan & Jeanne (2013)
    # both use, each with a skin mask over the whole face rather than a chosen
    # patch.
    #
    # The oval is filled in boundary order, not as a hull, or the cut-outs
    # would be swallowed by the convex closure. Erosion is a smaller fraction
    # here because the inset should pull off the silhouette, not eat the face.
    RoiId.FULL_SKIN: RegionSpec(
        outline=_FACE_OVAL,
        exclusions=(_RIGHT_EYE_BROW, _LEFT_EYE_BROW, _LIPS),
        use_hull=False,
        erode_fraction=0.02,
    ),
}
