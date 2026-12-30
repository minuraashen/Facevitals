"""Synthetic checks of the ideas ported from origin/round1-preprocessing: the frozen skin model (adapted from its
tests/unit/test_skin_model.py) and the correlation gate on the artefact references. No real data."""
import numpy as np
import pytest

from facevitals import dsp
from facevitals.hr import estimate
from facevitals.pipeline import load_frozen
from facevitals.roi import ALL_NAMES, RoiSampler
from facevitals.skin_model import SkinModel, skin_features

from test_ported_baselines import scene, synthetic_traces

rng = np.random.default_rng(7)


def skin_pixels(n=2000, base=(185, 130, 110), spread=12.0):
    shade = rng.normal(1.0, 0.12, size=(n, 1))
    return np.clip(np.array(base) * shade + rng.normal(0.0, spread, size=(n, 3)), 0, 255).astype(np.uint8)


def _patch(colour, n=400, spread=4.0):
    return np.clip(np.array(colour) + rng.normal(0, spread, size=(n, 3)), 0, 255).astype(np.uint8)


# ------------------------------------------------------------------ skin model (source test_skin_model.py)
def test_features_are_illumination_normalised():
    fb, fd = skin_features(np.array([[200, 140, 120]])), skin_features(np.array([[100, 70, 60]]))
    np.testing.assert_allclose(fb[0, :2], fd[0, :2], atol=1e-6)
    assert fb[0, 2] > fd[0, 2]
    assert np.all(np.isfinite(skin_features(np.zeros((5, 3)))))
    with pytest.raises(ValueError, match="N x 3"):
        skin_features(np.zeros((10, 4)))


def test_fit_guards_and_training_pixels_kept():
    with pytest.raises(ValueError, match="at least"):
        SkinModel.fit(skin_pixels(50))
    with pytest.raises(ValueError, match="quantile"):
        SkinModel.fit(skin_pixels(), quantile=1.5)
    m = SkinModel.fit(skin_pixels())
    assert m.columns == (0, 1) and m.keep(skin_pixels()).mean() > 0.95


@pytest.mark.parametrize("colour", [(170, 25, 35), (225, 225, 220)])     # bindi, vibhuti ash
def test_forehead_marks_are_rejected(colour):
    assert SkinModel.fit(skin_pixels()).keep(_patch(colour)).mean() < 0.1


def test_shading_kept_and_dark_hair_is_a_documented_limit():
    m = SkinModel.fit(skin_pixels())
    assert m.keep(np.clip(skin_pixels() * 0.7, 0, 255).astype(np.uint8)).mean() > 0.5
    assert m.keep(_patch((35, 33, 32))).mean() > 0.1                       # not rejected by chromaticity
    assert SkinModel.fit(skin_pixels(), use_brightness=True).keep(_patch((35, 33, 32))).mean() < 0.1


def test_model_is_frozen_after_first_keyframe():
    pts, img = scene()
    s = RoiSampler(crop_face_px=10_000)
    *_, aux0 = s.sample(img, pts, update_gate=True)
    first = s.frozen
    assert first is not None and np.allclose(aux0["skin_frozen"], [180, 120, 100], atol=1.0)
    img2 = img.copy()
    img2[img2[..., 2] == 180] = (90, 130, 200)                               # skin changes colour later
    *_, aux1 = s.sample(img2, pts, update_gate=True)
    assert s.frozen is first                                                 # never refitted
    assert aux1["skin_frozen_cnt"] > 0                                       # rejects most: falls back to the polygon


def test_frozen_skin_switch():
    tr = synthetic_traces(72)
    tr["skin_frozen"] = tr["rgb"][:, 0].copy()
    tr["rgb"][:, 0] = 120.0
    cfg = load_frozen()[0].back
    cfg.skin_roi = "frozen"
    assert abs(estimate(tr, cfg).clip_hr_raw - 72) < 1.5


# ------------------------------------------------------------------ correlation gate on the references
def test_gate_drops_uncorrelated_references_and_keeps_shared_artefact():
    n, fs = 300, 30.0
    t = np.arange(n) / fs
    pulse = np.sin(2 * np.pi * 1.2 * t)
    artefact = np.sin(2 * np.pi * 2.0 * t + 0.4)
    noise_refs = rng.standard_normal((n, 6))
    s = pulse + 0.8 * artefact
    M = np.column_stack([artefact + 0.05 * rng.standard_normal(n), noise_refs])
    gated = dsp.regress_out(s, M, 0.0, min_abs_corr=0.2)
    assert np.corrcoef(gated, pulse)[0, 1] > 0.99                            # artefact removed
    only_noise = dsp.regress_out(pulse, noise_refs, 0.0, min_abs_corr=0.3)
    assert np.array_equal(only_noise, pulse)                                 # nothing correlates: inert
    assert np.allclose(dsp.regress_out(s, M, 0.05, 0.0), dsp.regress_out(s, M, 0.05))   # 0 = off (unchanged)


def test_gate_option_runs_in_estimator():
    cfg = load_frozen()[0].back
    cfg.ref_min_corr = 0.2
    assert abs(estimate(synthetic_traces(90), cfg).clip_hr_raw - 90) < 1.5
