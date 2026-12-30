"""Experiment 2 regions and OMIT (synthetic geometry / signals only)."""

import numpy as np

from facevitals.contracts import RoiId
from facevitals.rppg.classical import omit
from facevitals.signal.filters import bandpass
from facevitals.signal.spectrum import dominant_frequency
from facevitals.vision.landmarks import TEMPLATE, extra_polygons, patch_template


def _kp():  # keypoints_mediapipe6: right eye, left eye, nose, mouth, ...
    return np.array([[100.0, 100.0], [200.0, 100.0], [150.0, 150.0], [150.0, 200.0], [60, 110], [240, 110]])


def test_patch_layout_and_ids():
    t = patch_template()
    assert len(t) == 21 and all(RoiId(k) for k in t)
    polys = extra_polygons(_kp(), "keypoints_mediapipe6")
    assert set(polys) == {"glabella", "nasal_dorsum", *t}
    g = polys["glabella"]  # between the eyebrows: above the eye line (y < 100) and central
    assert g[:, 1].max() < 100 and abs(g[:, 0].mean() - 150) < 1
    nose = polys["nasal_dorsum"]  # below the eye line, above the mouth (y = 200)
    assert 100 < nose[:, 1].min() and nose[:, 1].max() < 200


def test_patches_lie_inside_the_template_regions_bounding_boxes():
    for k, q in patch_template().items():
        q = np.array(q)
        i = int(k[-2:])
        if i < 6:
            box = np.array(TEMPLATE["forehead"])
        elif i < 12:
            box = np.array(TEMPLATE["right_cheek"])
        elif i < 18:
            box = np.array(TEMPLATE["left_cheek"])
        else:
            continue
        assert np.all(q.min(0) >= box.min(0) - 1e-9) and np.all(q.max(0) <= box.max(0) + 1e-9)


def test_omit_recovers_pulse_under_intensity_change():
    fs = 30.0
    t = np.arange(300) / fs
    skin = np.array([0.8, 0.5, 0.4])
    light = 1 + 0.05 * np.sin(2 * np.pi * 0.25 * t)               # slow intensity change
    pulse = 0.003 * np.sin(2 * np.pi * 1.3 * t)                   # 78 bpm
    rgb = 150 * light[:, None] * (skin[None] + pulse[:, None] * np.array([0.3, 0.8, 0.2])[None])
    f = dominant_frequency(bandpass(omit(rgb, fs), fs), fs)
    assert abs(f * 60 - 78) < 1.5
    assert omit(np.ones((2, 3)), fs).shape == (2,)


def test_pooled_projection_is_exact_pixel_weighted_pool():
    from facevitals.benchmarks.round1.hr_spatial import project
    from facevitals.contracts import RoiObservation

    ids = (RoiId("forehead"), RoiId("left_cheek"))
    mean = np.array([[100.0, 80.0, 60.0], [120.0, 90.0, 70.0]])
    std = np.array([[2.0, 2.0, 2.0], [4.0, 4.0, 4.0]])
    obs = RoiObservation(1, 0.0, 0, ids, mean, std, np.array([100, 300]), np.ones(2), np.array([True, True]), None)
    p = project(obs, [("skin_pooled", ["forehead", "left_cheek"])])
    assert np.allclose(p.mean_rgb[0], 0.25 * mean[0] + 0.75 * mean[1]) and p.valid_pixel_count[0] == 400
    # pooled SD from the pixel-level second moments: sqrt(E[x^2] - E[x]^2)
    ex2 = 0.25 * (std[0] ** 2 + mean[0] ** 2) + 0.75 * (std[1] ** 2 + mean[1] ** 2)
    assert np.allclose(p.spatial_std_rgb[0], np.sqrt(ex2 - p.mean_rgb[0] ** 2))
    bad = RoiObservation(1, 0.0, 0, ids, mean, std, np.array([100, 300]), np.ones(2), np.array([True, False]), None)
    assert not project(bad, [("skin_pooled", ["forehead", "left_cheek"])]).valid[0]  # no switching composition
