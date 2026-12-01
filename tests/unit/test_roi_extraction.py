"""ROI acceptance checks (docs/ROUND1_WORKPLAN.md section 1).

A synthetic image with known colours must give exact means, and an unusable
region must come back invalid with NaN rather than a plausible-looking number.

Scope note: these verify the *rasterisation and statistics*. Whether the index
rings land on real anatomy can only be confirmed against a real face, which is
outstanding until the first SRMC clip is run.
"""

import numpy as np
import pytest

from facevitals.contracts import ContractError, FaceTrack, Frame, RoiId
from facevitals.roi import REGION_LANDMARKS, RoiExtractor

pytest.importorskip("cv2", reason="OpenCV is required for ROI rasterisation")

H, W = 240, 320
N_LANDMARKS = 478

FOREHEAD_RGB = (200, 100, 50)
RIGHT_CHEEK_RGB = (60, 180, 90)
LEFT_CHEEK_RGB = (120, 90, 210)
BACKGROUND_RGB = (30, 30, 30)

# Each region's ellipse sits wholly inside a uniformly painted block, so the
# measured mean must equal that block's colour exactly.
PLACEMENT = {
    RoiId.FOREHEAD: {"centre": (160, 60), "radii": (50, 20),
                     "block": (100, 30, 220, 90), "colour": FOREHEAD_RGB},
    RoiId.RIGHT_CHEEK: {"centre": (90, 150), "radii": (25, 20),
                        "block": (55, 120, 125, 180), "colour": RIGHT_CHEEK_RGB},
    RoiId.LEFT_CHEEK: {"centre": (230, 150), "radii": (25, 20),
                       "block": (195, 120, 265, 180), "colour": LEFT_CHEEK_RGB},
}


def _ellipse(centre, radii, n):
    cx, cy = centre
    rx, ry = radii
    angles = np.linspace(0.0, 2.0 * np.pi, n, endpoint=False)
    return np.stack([cx + rx * np.cos(angles), cy + ry * np.sin(angles)], axis=1)


def make_landmarks():
    """A synthetic mesh where each region's indices form a clean ellipse."""
    points = np.zeros((N_LANDMARKS, 2), dtype=np.float64)
    points[:] = [W / 2, H / 2]
    for roi, spec in PLACEMENT.items():
        indices = list(REGION_LANDMARKS[roi].outline)
        points[indices] = _ellipse(spec["centre"], spec["radii"], len(indices))
    return points


def make_frame(overrides=None):
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:] = BACKGROUND_RGB
    for roi, spec in PLACEMENT.items():
        x0, y0, x1, y1 = spec["block"]
        colour = (overrides or {}).get(roi, spec["colour"])
        rgb[y0:y1, x0:x1] = colour
    return Frame(rgb, timestamp_s=1.0, sequence_id=7, source_id="synthetic")


def make_track(landmarks=None):
    return FaceTrack(
        track_id=3,
        timestamp_s=1.0,
        bbox_xywh=(50.0, 20.0, 230.0, 180.0),
        confidence=1.0,
        is_designated_target=True,
        landmarks_xy=make_landmarks() if landmarks is None else landmarks,
    )


# -- exact statistics --------------------------------------------------------


def test_known_colours_give_exact_means():
    obs = RoiExtractor().extract(make_frame(), make_track())

    for roi, spec in PLACEMENT.items():
        i = obs.roi_ids.index(roi)
        assert obs.valid[i], f"{roi.value} should be valid"
        np.testing.assert_array_equal(obs.mean_rgb[i], np.array(spec["colour"], float))


def test_uniform_region_has_zero_spatial_std():
    obs = RoiExtractor().extract(make_frame(), make_track())
    np.testing.assert_allclose(obs.spatial_std_rgb[obs.valid], 0.0, atol=1e-12)


def test_spatial_std_is_measured_not_assumed():
    """Half the forehead block a different colour -> non-zero std, known mean."""
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:] = BACKGROUND_RGB
    for spec in PLACEMENT.values():
        x0, y0, x1, y1 = spec["block"]
        rgb[y0:y1, x0:x1] = spec["colour"]
    # Repaint the left half of the forehead block. The colour must differ in
    # every channel, or a channel that happens to match will have zero variance.
    rgb[30:90, 100:160] = (90, 160, 210)
    frame = Frame(rgb, 1.0, 0, "synthetic")

    obs = RoiExtractor().extract(frame, make_track())
    i = obs.roi_ids.index(RoiId.FOREHEAD)
    assert obs.valid[i]
    assert np.all(obs.spatial_std_rgb[i] > 0.0)


def test_means_keep_the_dc_level_on_the_0_255_scale():
    """Nothing here may normalise: SpO2 needs absolute channel amplitudes."""
    obs = RoiExtractor().extract(make_frame(), make_track())
    valid_means = obs.mean_rgb[obs.valid]
    assert valid_means.min() >= 0.0
    assert valid_means.max() <= 255.0
    assert valid_means.max() > 1.0, "means look normalised to [0, 1]"


# -- invalid regions ---------------------------------------------------------


def test_clipped_black_region_is_invalid_with_nan():
    """An unusable ROI must report NaN, never a fabricated value."""
    frame = make_frame(overrides={RoiId.LEFT_CHEEK: (0, 0, 0)})
    obs = RoiExtractor().extract(frame, make_track())

    i = obs.roi_ids.index(RoiId.LEFT_CHEEK)
    assert not obs.valid[i]
    assert np.all(np.isnan(obs.mean_rgb[i]))
    assert np.all(np.isnan(obs.spatial_std_rgb[i]))
    assert obs.valid_pixel_count[i] == 0


def test_saturated_region_is_invalid():
    frame = make_frame(overrides={RoiId.FOREHEAD: (255, 255, 255)})
    obs = RoiExtractor().extract(frame, make_track())

    i = obs.roi_ids.index(RoiId.FOREHEAD)
    assert not obs.valid[i]
    assert obs.visibility[i] == 0.0


def test_one_bad_region_does_not_invalidate_the_others():
    frame = make_frame(overrides={RoiId.FOREHEAD: (0, 0, 0)})
    obs = RoiExtractor().extract(frame, make_track())

    assert not obs.valid[obs.roi_ids.index(RoiId.FOREHEAD)]
    assert obs.valid[obs.roi_ids.index(RoiId.LEFT_CHEEK)]
    assert obs.valid[obs.roi_ids.index(RoiId.RIGHT_CHEEK)]


def test_visibility_tracks_the_usable_fraction():
    """Black out the lower half of the forehead block: visibility must drop."""
    rgb = make_frame().rgb.copy()
    rgb[60:90, 100:220] = (0, 0, 0)
    frame = Frame(rgb, 1.0, 0, "synthetic")

    obs = RoiExtractor(min_visibility=0.0, min_valid_pixels=1).extract(frame, make_track())
    i = obs.roi_ids.index(RoiId.FOREHEAD)
    assert 0.2 < obs.visibility[i] < 0.8, obs.visibility[i]


def test_min_visibility_threshold_rejects_partly_covered_regions():
    rgb = make_frame().rgb.copy()
    rgb[60:90, 100:220] = (0, 0, 0)
    frame = Frame(rgb, 1.0, 0, "synthetic")

    obs = RoiExtractor(min_visibility=0.9).extract(frame, make_track())
    assert not obs.valid[obs.roi_ids.index(RoiId.FOREHEAD)]


def test_min_valid_pixels_threshold_is_enforced():
    obs = RoiExtractor(min_valid_pixels=10**6).extract(make_frame(), make_track())
    assert not obs.valid.any()


# -- geometry ----------------------------------------------------------------


def test_cheek_rings_are_mirror_pairs():
    """Internal consistency of the left/right convention.

    Absolute anatomical correctness still needs a real face; this only proves
    the two rings are the same region mirrored, so one cannot drift from the
    other unnoticed.
    """
    mirror = {116: 345, 117: 346, 118: 347, 119: 348, 100: 329, 126: 355,
              142: 371, 36: 266, 205: 425, 206: 426, 207: 427, 187: 411, 123: 352}
    right = REGION_LANDMARKS[RoiId.RIGHT_CHEEK].outline
    left = REGION_LANDMARKS[RoiId.LEFT_CHEEK].outline

    assert len(right) == len(left)
    assert tuple(mirror[i] for i in right) == left


def test_regions_do_not_share_landmarks():
    patches = (RoiId.FOREHEAD, RoiId.LEFT_CHEEK, RoiId.RIGHT_CHEEK)
    seen = set()
    for roi in patches:
        indices = set(REGION_LANDMARKS[roi].outline)
        assert not (seen & indices), f"{roi.value} overlaps another patch"
        seen |= indices


def test_geometry_masks_stay_inside_the_frame():
    extractor = RoiExtractor()
    frame, track = make_frame(), make_track()
    for geom in extractor.geometry(frame, track).values():
        x0, y0, x1, y1 = geom.bbox_xyxy
        assert 0 <= x0 < x1 <= frame.width
        assert 0 <= y0 < y1 <= frame.height
        assert geom.mask.shape == (y1 - y0, x1 - x0)
        assert geom.polygon_pixels > 0


def test_landmarks_partly_outside_the_frame_do_not_crash():
    points = make_landmarks()
    points[list(REGION_LANDMARKS[RoiId.RIGHT_CHEEK].outline)] -= [200.0, 0.0]  # push off-frame
    obs = RoiExtractor().extract(make_frame(), make_track(landmarks=points))
    assert not obs.valid[obs.roi_ids.index(RoiId.RIGHT_CHEEK)]


# -- contract conformance ----------------------------------------------------


def test_observation_satisfies_the_contract():
    obs = RoiExtractor().extract(make_frame(), make_track())

    assert obs.target_id == 3
    assert obs.timestamp_s == 1.0
    assert obs.sequence_id == 7
    assert obs.mean_rgb.shape == (3, 3)
    assert not obs.mean_rgb.flags.writeable, "raw values must be read-only"
    assert not obs.valid.flags.writeable


def test_missing_landmarks_is_rejected():
    track = FaceTrack(1, 0.0, (0.0, 0.0, 10.0, 10.0), 1.0, True, landmarks_xy=None)
    with pytest.raises(ContractError, match="landmarks"):
        RoiExtractor().extract(make_frame(), track)


def test_too_few_landmarks_is_rejected():
    track = make_track(landmarks=np.zeros((68, 2)))
    with pytest.raises(ContractError, match="landmark index"):
        RoiExtractor().extract(make_frame(), track)
