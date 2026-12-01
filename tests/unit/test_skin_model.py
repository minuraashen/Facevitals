"""Tests for the frozen skin model (Wang et al. 2017 V-A, adapted).

The property that matters is that it is *frozen*: identical input must give
identical output every time, because a decision that drifts between frames
injects noise into a signal whose modulation is under 1% of the mean.
"""

import numpy as np
import pytest

from facevitals.contracts import RoiId
from facevitals.roi import RoiExtractor, SkinModel, skin_features

rng = np.random.default_rng(7)


def skin_pixels(n=2000, base=(185, 130, 110), spread=12.0):
    """Skin-like pixels: one hue, varying mostly in brightness (shading)."""
    shade = rng.normal(1.0, 0.12, size=(n, 1))
    noise = rng.normal(0.0, spread, size=(n, 3))
    return np.clip(np.array(base) * shade + noise, 0, 255).astype(np.uint8)


# -- features ----------------------------------------------------------------


def test_features_are_illumination_normalised():
    """The same colour at two brightnesses must share its chromaticity."""
    bright = np.array([[200, 140, 120]], dtype=np.uint8)
    dim = np.array([[100, 70, 60]], dtype=np.uint8)
    f_bright, f_dim = skin_features(bright), skin_features(dim)

    np.testing.assert_allclose(f_bright[0, :2], f_dim[0, :2], atol=1e-6)
    assert f_bright[0, 2] > f_dim[0, 2], "brightness coordinate should differ"


def test_features_reject_wrong_shape():
    with pytest.raises(ValueError, match="N x 3"):
        skin_features(np.zeros((10, 4)))


def test_features_survive_black_pixels():
    assert np.all(np.isfinite(skin_features(np.zeros((5, 3), dtype=np.uint8))))


# -- fitting -----------------------------------------------------------------


def test_fit_requires_enough_pixels():
    with pytest.raises(ValueError, match="at least"):
        SkinModel.fit(skin_pixels(50))


def test_fit_rejects_impossible_quantile():
    with pytest.raises(ValueError, match="quantile"):
        SkinModel.fit(skin_pixels(), quantile=1.5)


def test_most_training_pixels_are_kept():
    model = SkinModel.fit(skin_pixels(), quantile=0.995)
    assert model.keep(skin_pixels()).mean() > 0.95


# -- discrimination ----------------------------------------------------------


def _patch(colour, n=400, spread=4.0):
    return np.clip(np.array(colour) + rng.normal(0, spread, size=(n, 3)),
                   0, 255).astype(np.uint8)


@pytest.mark.parametrize(
    ("name", "colour"),
    [("bindi (saturated red)", (170, 25, 35)),
     ("vibhuti (neutral ash)", (225, 225, 220))],
)
def test_marks_are_rejected(name, colour):
    """The forehead marks differ in hue, which is what the model measures."""
    model = SkinModel.fit(skin_pixels())
    assert model.keep(_patch(colour)).mean() < 0.1, f"{name} should be rejected"


def test_dark_neutral_hair_is_not_reliably_rejected_by_chromaticity():
    """A documented limit, not an oversight.

    Chromaticity divides by the pixel's own sum, so at low intensity the
    estimate is noisy and dark neutral hair spreads into a cloud that overlaps
    skin. Hair is therefore excluded geometrically - the face oval and the
    erosion inset - rather than by colour. Asserted so that a future change
    claiming to fix it has to prove it.
    """
    model = SkinModel.fit(skin_pixels())
    kept = model.keep(_patch((35, 33, 32))).mean()
    assert kept > 0.1, (
        "chromaticity alone now rejects dark neutral hair; if that is real, "
        "revisit whether geometry still has to carry it"
    )


def test_brightness_option_does_reject_dark_hair():
    """Available where hair intrusion matters more than shadowed skin.

    Off by default: across six SRMC clips it dropped a third of one face and
    doubled the lit/shadow gap, while leaving mark rejection unchanged.
    """
    model = SkinModel.fit(skin_pixels(), use_brightness=True)
    assert model.keep(_patch((35, 33, 32))).mean() < 0.1
    assert model.columns == (0, 1, 2)


def test_default_model_ignores_brightness():
    assert SkinModel.fit(skin_pixels()).columns == (0, 1)


def test_shading_alone_is_not_rejected():
    """A darker but same-hue region is still skin, and must survive."""
    model = SkinModel.fit(skin_pixels())
    shaded = np.clip(skin_pixels() * 0.7, 0, 255).astype(np.uint8)
    assert model.keep(shaded).mean() > 0.5


def test_model_is_tone_agnostic():
    """Fitted to dark skin it accepts dark skin, which a fixed window would not."""
    dark = skin_pixels(base=(85, 58, 48))
    model = SkinModel.fit(dark)
    assert model.keep(dark).mean() > 0.95


# -- frozen ------------------------------------------------------------------


def test_model_is_deterministic():
    model = SkinModel.fit(skin_pixels())
    probe = skin_pixels(500)
    np.testing.assert_array_equal(model.keep(probe), model.keep(probe))


def test_model_does_not_adapt_to_what_it_sees():
    """Evaluating on new pixels must not move the boundary."""
    model = SkinModel.fit(skin_pixels())
    before = model.threshold, model.centre.copy()
    model.keep(np.full((5000, 3), 250, dtype=np.uint8))
    assert model.threshold == before[0]
    np.testing.assert_array_equal(model.centre, before[1])


# -- integration -------------------------------------------------------------


def test_extractor_applies_the_model():
    from test_roi_extraction import PLACEMENT, make_frame, make_track

    frame = make_frame()
    track = make_track()
    model = SkinModel.fit(
        np.clip(np.array(PLACEMENT[RoiId.FOREHEAD]["colour"])
                + rng.normal(0, 3, size=(2000, 3)), 0, 255).astype(np.uint8)
    )
    gated = RoiExtractor(skin_model=model).extract(frame, track)
    plain = RoiExtractor().extract(frame, track)

    fi = gated.roi_ids.index(RoiId.FOREHEAD)
    ci = gated.roi_ids.index(RoiId.LEFT_CHEEK)
    # Forehead matches the model's colour and survives; the cheek does not.
    assert gated.valid[fi]
    assert gated.valid_pixel_count[fi] == plain.valid_pixel_count[fi]
    assert gated.valid_pixel_count[ci] < plain.valid_pixel_count[ci]
