"""Tests for the full-skin region: an outline with holes cut out of it.

Pulse modulation is about 1% of the mean, so noise averaging down as the square
root of the pixel count is the single biggest lever on signal quality. This
region exists to carry an order of magnitude more pixels than the patches, and
it only works if the cut-outs survive rasterisation.
"""

import numpy as np
import pytest
from test_roi_extraction import make_track

from facevitals.contracts import ROI_ORDER, Frame, RoiId
from facevitals.roi import REGION_LANDMARKS, RegionSpec, RoiExtractor

pytest.importorskip("cv2", reason="OpenCV is required for ROI rasterisation")

H, W = 400, 400
N_LANDMARKS = 478

OVAL = REGION_LANDMARKS[RoiId.FULL_SKIN].outline
EXCLUSIONS = REGION_LANDMARKS[RoiId.FULL_SKIN].exclusions


def _ellipse(centre, radii, n):
    a = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([centre[0] + radii[0] * np.cos(a),
                     centre[1] + radii[1] * np.sin(a)], axis=1)


def synthetic_face():
    """A big oval with three small holes placed where the real ones sit."""
    pts = np.full((N_LANDMARKS, 2), [W / 2, H / 2], dtype=np.float64)
    pts[list(OVAL)] = _ellipse((200, 200), (120, 160), len(OVAL))
    holes = [((150, 150), (35, 20)),   # right eye + brow
             ((250, 150), (35, 20)),   # left eye + brow
             ((200, 290), (45, 22))]   # mouth
    for indices, (centre, radii) in zip(EXCLUSIONS, holes, strict=True):
        pts[list(indices)] = _ellipse(centre, radii, len(indices))
    return pts


def frame_of(colour=(150, 120, 100)):
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:] = colour
    return Frame(rgb, 0.0, 0, "synthetic")


@pytest.fixture
def setup():
    return frame_of(), make_track(landmarks=synthetic_face())


# -- the region spec ---------------------------------------------------------


def test_full_skin_is_not_in_the_default_roi_order():
    """Opt-in, so existing callers and the contract's K stay unchanged."""
    assert RoiId.FULL_SKIN not in ROI_ORDER


def test_full_skin_fills_its_outline_in_order_not_as_a_hull():
    """A convex closure would swallow the cut-outs."""
    assert REGION_LANDMARKS[RoiId.FULL_SKIN].use_hull is False


def test_patches_still_use_a_hull():
    for roi in ROI_ORDER:
        assert REGION_LANDMARKS[roi].use_hull is True


def test_spec_collects_every_landmark_it_references():
    spec = REGION_LANDMARKS[RoiId.FULL_SKIN]
    expected = set(spec.outline)
    for excl in spec.exclusions:
        expected |= set(excl)
    assert set(spec.landmarks) == expected


def test_full_skin_erodes_less_than_a_patch():
    """A tenth of the face oval would remove the cheeks entirely."""
    full = REGION_LANDMARKS[RoiId.FULL_SKIN].erode_fraction
    assert full is not None and full < 0.05


# -- rasterisation -----------------------------------------------------------


def test_cut_outs_are_removed_from_the_mask(setup):
    frame, track = setup
    geom = RoiExtractor(roi_ids=(RoiId.FULL_SKIN,)).geometry(frame, track)[RoiId.FULL_SKIN]
    x0, y0, _, _ = geom.bbox_xyxy

    for centre in [(150, 150), (250, 150), (200, 290)]:
        local = (centre[1] - y0, centre[0] - x0)
        assert not geom.mask[local], f"hole at {centre} was filled in"


def test_skin_between_the_holes_is_kept(setup):
    frame, track = setup
    geom = RoiExtractor(roi_ids=(RoiId.FULL_SKIN,)).geometry(frame, track)[RoiId.FULL_SKIN]
    x0, y0, _, _ = geom.bbox_xyxy
    # The nose bridge, between the two eye holes, is skin.
    assert geom.mask[200 - y0, 200 - x0]


def test_full_skin_has_far_more_pixels_than_the_patches(setup):
    frame, track = setup
    ex = RoiExtractor(roi_ids=(*ROI_ORDER, RoiId.FULL_SKIN))
    geom = ex.geometry(frame, track)
    patches = sum(geom[r].polygon_pixels for r in ROI_ORDER)
    assert geom[RoiId.FULL_SKIN].polygon_pixels > 3 * patches


def test_holes_actually_reduce_the_area(setup):
    """Without the cut-outs the mask would simply be the filled oval."""
    frame, track = setup
    spec = REGION_LANDMARKS[RoiId.FULL_SKIN]
    no_holes = RegionSpec(outline=spec.outline, use_hull=False,
                          erode_fraction=spec.erode_fraction)
    ex = RoiExtractor(roi_ids=(RoiId.FULL_SKIN,))

    with_holes = ex.geometry(frame, track)[RoiId.FULL_SKIN].polygon_pixels
    REGION_LANDMARKS[RoiId.FULL_SKIN] = no_holes
    try:
        without = ex.geometry(frame, track)[RoiId.FULL_SKIN].polygon_pixels
    finally:
        REGION_LANDMARKS[RoiId.FULL_SKIN] = spec
    assert with_holes < without


def test_statistics_come_out_valid(setup):
    frame, track = setup
    obs = RoiExtractor(roi_ids=(RoiId.FULL_SKIN,)).extract(frame, track)
    assert obs.valid[0]
    np.testing.assert_array_equal(obs.mean_rgb[0], [150.0, 120.0, 100.0])
