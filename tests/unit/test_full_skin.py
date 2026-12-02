"""Full-face geometric region (D50) on synthetic landmarks and images only."""

import numpy as np

from facevitals.contracts import Frame, RoiId
from facevitals.roi.extract import RoiExtractor
from facevitals.roi.full_skin import (
    FACE_OVAL,
    LEFT_EYE_BROW,
    LIPS,
    RIGHT_EYE_BROW,
    full_skin_mask,
    full_skin_stats,
)

H, W = 480, 640
SKIN, EYE, LIP, BG = (180, 120, 100), (30, 30, 30), (200, 60, 60), (0, 200, 0)


def _ring(cx, cy, rx, ry, n):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) - np.pi / 2
    return np.c_[cx + rx * np.cos(a), cy + ry * np.sin(a)]


def scene():
    pts = np.full((478, 2), 320.0)
    pts[list(FACE_OVAL)] = _ring(320, 240, 120, 160, len(FACE_OVAL))  # clockwise ring in boundary order
    pts[list(RIGHT_EYE_BROW)] = _ring(270, 190, 30, 20, len(RIGHT_EYE_BROW))[np.random.default_rng(0).permutation(26)]
    pts[list(LEFT_EYE_BROW)] = _ring(370, 190, 30, 20, len(LEFT_EYE_BROW))
    pts[list(LIPS)] = _ring(320, 320, 40, 15, len(LIPS))
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = BG
    yy, xx = np.mgrid[:H, :W] + 0.5
    inside = lambda cx, cy, rx, ry: ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1
    img[inside(320, 240, 120, 160)] = SKIN
    img[inside(270, 190, 30, 20) | inside(370, 190, 30, 20)] = EYE
    img[inside(320, 320, 40, 15)] = LIP
    return pts, img


def test_mask_excludes_eyes_lips_and_border():
    pts, img = scene()
    mask, x0, y0 = full_skin_mask(pts, (H, W))
    full = np.zeros((H, W), bool)
    full[y0:y0 + mask.shape[0], x0:x0 + mask.shape[1]] = mask
    for cx, cy in ((270, 190), (370, 190), (320, 320)):  # hole centres (eye order shuffled: hull handles it)
        assert not full[cy, cx]
    assert full[240, 320] and full[260, 230]  # nose and cheek
    r = round(min(mask.shape) * 0.02)
    assert r >= 1 and not full[240, 320 - 120 + r - 1]  # eroded off the silhouette
    s = full_skin_stats(img, pts, "mediapipe_478")
    assert np.allclose(s.mean, SKIN, atol=1.0) and s.visibility == 1.0 and s.count > 40000


def test_other_schemes_and_bad_landmarks_are_empty():
    pts, img = scene()
    assert full_skin_stats(img, pts, "keypoints_mediapipe6").count == 0
    assert full_skin_stats(img, None, "mediapipe_478").count == 0
    bad = pts.copy()
    bad[10] = np.nan
    assert full_skin_stats(img, bad, "mediapipe_478").count == 0


def test_partly_out_of_frame_visibility():
    pts, img = scene()
    s = full_skin_stats(img, pts + [-260, 0], "mediapipe_478")  # oval x in [-60, 180]: ~80 % in frame
    assert 0.7 < s.visibility < 0.9
    s = full_skin_stats(img, pts + [-360, 0], "mediapipe_478")  # x in [-160, 80]: under half in frame
    assert 0.0 < s.visibility < 0.5


def test_extractor_reports_full_skin_with_other_rois():
    pts, img = scene()
    ex = RoiExtractor(roi_ids=["forehead", "full_skin"])
    obs = ex.extract(Frame(img, 0.0, 0, "synthetic"), 1, {"forehead": _ring(320, 120, 30, 10, 8)}, None, pts,
                     "mediapipe_478")
    k = obs.roi_ids.index(RoiId.FULL_SKIN)
    assert obs.valid[k] and np.allclose(obs.mean_rgb[k], SKIN, atol=1.0)
    obs = ex.extract(Frame(img, 0.0, 0, "synthetic"), 1, None)  # no landmarks: all invalid, NaN
    assert not obs.valid.any() and np.isnan(obs.mean_rgb).all()
