"""ROI statistics on synthetic images with known colours (no real faces)."""

import numpy as np
import pytest

from facevitals.contracts import FaceTrack, Frame, RoiId
from facevitals.roi import RoiExtractor, polygon_stats


def _frame(rgb, t=0.0, i=0):
    return Frame(rgb=rgb, timestamp_s=t, sequence_id=i, source_id="synthetic")


def _rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def test_uniform_colour_gives_exact_raw_mean_and_zero_std():
    rgb = np.full((100, 120, 3), (200, 100, 50), np.uint8)
    s = polygon_stats(rgb, _rect(10, 10, 30, 20))
    np.testing.assert_array_equal(s.mean, (200, 100, 50))  # raw 0-255, no normalisation
    np.testing.assert_array_equal(s.std, 0)
    assert s.count == 20 * 10 and s.visibility == 1.0  # pixel centres 10.5..29.5 x 10.5..19.5


def test_two_colours_mean_and_population_std():
    rgb = np.zeros((60, 60, 3), np.uint8)
    rgb[:, :30] = (100, 120, 140)
    rgb[:, 30:] = (110, 130, 150)
    s = polygon_stats(rgb, _rect(20, 10, 40, 30))  # half of each colour
    np.testing.assert_allclose(s.mean, (105, 125, 145))
    np.testing.assert_allclose(s.std, 5)


def test_only_pixels_inside_the_polygon_count():
    rgb = np.full((80, 80, 3), 60, np.uint8)
    rgb[20:40, 20:40] = 180
    s = polygon_stats(rgb, np.array([[30, 22], [38, 38], [22, 38]], float))  # triangle inside the patch
    np.testing.assert_array_equal(s.mean, 180)
    area = 0.5 * 16 * 16
    assert abs(s.count - area) < 16 + 16 + 23  # within about one perimeter of pixels


def test_clipped_pixels_are_excluded():
    rgb = np.full((50, 50, 3), 120, np.uint8)
    rgb[10:20, 10:15] = (255, 200, 200)  # saturated red channel
    rgb[10:20, 15:20] = (3, 90, 90)  # near-black red channel
    s = polygon_stats(rgb, _rect(10, 10, 30, 20))
    assert s.count == 200 - 100
    np.testing.assert_array_equal(s.mean, 120)


@pytest.mark.parametrize("polygon", [np.zeros((2, 2)), np.array([[0, 0], [np.nan, 1], [1, 1]]),
                                     _rect(500, 500, 520, 520)])
def test_degenerate_or_off_frame_polygon_has_no_pixels(polygon):
    s = polygon_stats(np.full((50, 50, 3), 100, np.uint8), polygon)
    assert s.count == 0 and np.all(np.isnan(s.mean))


def test_visibility_is_fraction_inside_frame():
    rgb = np.full((40, 40, 3), 100, np.uint8)
    s = polygon_stats(rgb, _rect(30, 10, 50, 20))  # half outside on the right
    assert s.visibility == pytest.approx(0.5) and s.count == 100


def test_extract_validity_rules_and_nan():
    rgb = np.full((40, 40, 3), 100, np.uint8)
    ex = RoiExtractor(min_valid_pixels=50, min_visibility=0.6)
    pg = {"forehead": _rect(5, 5, 25, 15),  # 200 px, fully visible -> valid
          "left_cheek": _rect(30, 10, 50, 20),  # visibility 0.5 < 0.6 -> invalid
          "right_cheek": _rect(5, 30, 10, 35)}  # 25 px < 50 -> invalid
    o = ex.extract(_frame(rgb), 1, pg)
    assert o.roi_ids == (RoiId.FOREHEAD, RoiId.LEFT_CHEEK, RoiId.RIGHT_CHEEK)
    assert o.valid.tolist() == [True, False, False]
    np.testing.assert_array_equal(o.mean_rgb[0], 100)
    assert np.all(np.isnan(o.mean_rgb[1:])) and np.all(np.isnan(o.spatial_std_rgb[1:]))
    assert o.valid_pixel_count.tolist() == [200, 100, 25]


def test_missing_landmarks_give_all_invalid():
    o = RoiExtractor().extract(_frame(np.full((40, 40, 3), 100, np.uint8)), 3, None)
    assert not o.valid.any() and np.all(np.isnan(o.mean_rgb)) and o.target_id == 3


def _track(box, landmarks=True):
    x, y, w, h = box
    kp = np.array([[x + .3 * w, y + .35 * h], [x + .7 * w, y + .35 * h], [x + .5 * w, y + .55 * h],
                   [x + .5 * w, y + .75 * h], [x + .05 * w, y + .4 * h], [x + .95 * w, y + .4 * h]])
    return FaceTrack(track_id=1, timestamp_s=0.0, bbox_xywh=box, confidence=0.9, is_designated_target=True,
                     landmarks_xy=kp if landmarks else None,
                     landmark_scheme="keypoints_mediapipe6" if landmarks else None)


def test_process_motion_and_failure_states():
    rgb = np.full((480, 640, 3), 150, np.uint8)
    ex = RoiExtractor()
    assert ex.process(_frame(rgb), None, None) is None  # no target at all -> no observation
    a = ex.process(_frame(rgb, 0.0, 0), 1, _track((200, 100, 200, 240)))
    assert a.valid.all() and a.motion_px is None
    np.testing.assert_array_equal(a.mean_rgb, 150)
    b = ex.process(_frame(rgb, 0.033, 1), 1, _track((203, 104, 200, 240)))
    assert b.motion_px == pytest.approx(5.0)
    c = ex.process(_frame(rgb, 0.066, 2), 1, None)  # target not measured this frame
    assert not c.valid.any() and c.motion_px is None
    d = ex.process(_frame(rgb, 0.1, 3), 1, _track((203, 104, 200, 240)))
    assert d.motion_px is None  # no displacement across a missing frame
    e = ex.process(_frame(rgb, 0.133, 4), 1, _track((203, 104, 200, 240), landmarks=False))
    assert not e.valid.any() and e.motion_px == 0.0
    f = ex.process(_frame(rgb, 0.166, 5), 1, _track((210, 104, 200, 240)), epoch=1)
    assert f.motion_px is None  # new target lock -> no motion across epochs


def test_from_config_and_bad_thresholds():
    ex = RoiExtractor.from_config({"ids": ["forehead"], "min_valid_pixels": 10, "bright_min": 240})
    assert ex.roi_ids == (RoiId.FOREHEAD,) and ex.bright_min == 240
    with pytest.raises(ValueError):
        RoiExtractor(min_visibility=1.5)
    with pytest.raises(ValueError):
        RoiExtractor(roi_ids=("forehead", "forehead"))


@pytest.mark.parametrize("seed", range(6))
def test_rasteriser_matches_pixel_centre_rule(seed):
    import cv2

    from facevitals.roi.extract import _rasterise

    rng = np.random.default_rng(seed)
    n = rng.integers(3, 12)
    ang = np.sort(rng.uniform(0, 2 * np.pi, n))
    rad = rng.uniform(5, 25, n) if seed % 2 else np.full(n, 20.0)  # odd seeds non-convex
    poly = np.c_[40.3 + rad * np.cos(ang), 35.7 + rad * np.sin(ang)]
    m = _rasterise(poly, 0, 0, 80, 70) > 0
    pts = poly.astype(np.float32).reshape(-1, 1, 2)
    ref = np.array([[cv2.pointPolygonTest(pts, (i + 0.5, j + 0.5), True) for i in range(80)] for j in range(70)])
    clear = np.abs(ref) > 1e-3  # skip centres lying on an edge (float32 reference)
    np.testing.assert_array_equal(m[clear], ref[clear] > 0)


def test_adjacent_polygons_share_no_pixel():
    from facevitals.roi.extract import _rasterise

    a = _rasterise(np.array([[2.0, 2], [20, 2], [11, 18]]), 0, 0, 30, 30) > 0
    b = _rasterise(np.array([[20.0, 2], [11, 18], [29, 18]]), 0, 0, 30, 30) > 0
    assert not (a & b).any()
