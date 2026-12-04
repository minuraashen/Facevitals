"""D71 low-light frontend mode (synthetic images only)."""

import numpy as np
import pytest

from facevitals.vision.lowlight import (
    LowLightConfig,
    LowLightGate,
    enhance_for_detection,
    frame_p99_luma,
)

CFG = LowLightConfig()


def _img(v, shape=(240, 320)):
    return np.full((*shape, 3), v, np.uint8)


def test_config_off_unless_enabled():
    assert LowLightConfig.from_config(None) is None
    assert LowLightConfig.from_config({"enabled": False}) is None
    assert LowLightConfig.from_config({"enabled": True}) == CFG


def test_gate_initial_state_and_hysteresis():
    g = LowLightGate(CFG)
    assert g.update(_img(5)) is False and g.active  # first frame sets the mode, no switch
    assert g.update(_img(50)) is False and g.active  # 50 is inside the 40-60 band: stay
    assert g.update(_img(70)) is True and not g.active  # above 60: leave
    assert g.update(_img(50)) is False and not g.active  # band: stay out
    assert g.update(_img(30)) is True and g.active
    g2 = LowLightGate(CFG)
    assert g2.update(_img(150)) is False and not g2.active


def test_gate_rejects_bad_thresholds():
    with pytest.raises(ValueError):
        LowLightGate(LowLightConfig(enter_p99=60, exit_p99=40))


def test_enhancement_brightens_dark_frame_and_keeps_shape():
    rng = np.random.default_rng(0)
    img = np.zeros((480, 640, 3), np.uint8)
    img[120:360, 220:420] = 4  # dim "face" on black
    img = np.clip(img + rng.poisson(1.0, img.shape), 0, 255).astype(np.uint8)
    out = enhance_for_detection(img, CFG)
    assert out.shape == img.shape and out.dtype == np.uint8
    assert frame_p99_luma(out) > 100
    assert out[240, 320].mean() > out[20, 20].mean() + 50  # face region stands out from the background


def test_frontend_stage_has_no_gate_by_default():
    from facevitals.runtime.pipeline import FrontendStage

    class _X:
        dark_max = 5

    st = FrontendStage(object(), _X())
    assert st.gate is None and st.low_light is None


def test_low_light_linear_matches_definition():
    from facevitals.degradation.simulate import low_light_linear

    img = np.full((200, 200, 3), 150, np.uint8)
    a = low_light_linear(img, np.random.default_rng(3))
    b = low_light_linear(img, np.random.default_rng(3))
    assert np.array_equal(a, b) and a.dtype == np.uint8
    # 150 -> linear 0.305 x 1/40 -> sRGB about 21 DN
    assert 19 < a.mean() < 23 and 1 < a.std() < 4
    with pytest.raises(ValueError):
        low_light_linear(img, np.random.default_rng(0), lux=0)
