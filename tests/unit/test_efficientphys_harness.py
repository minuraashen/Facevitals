"""D56 harness pieces that do not depend on data (toolbox-dependent tests skip without the pinned clone)."""

import numpy as np
import pytest

from facevitals.benchmarks.round1 import hr_efficientphys as ep

HAVE_TOOLBOX = (ep.TOOLBOX / ep.CKPT).is_file()


def test_resample_uniform_30_identity_on_30fps_grid():
    t = np.arange(90) / 30.0
    c = np.random.default_rng(0).integers(0, 255, (90, ep.SIZE, ep.SIZE, 3), dtype=np.uint8)
    x = ep.resample_uniform_30(c, t)
    assert x.shape == c.shape
    assert np.allclose(x, c.astype(np.float32))


def test_resample_uniform_30_interpolates_20fps_on_timestamps():
    t = np.arange(40) / 20.0  # 20 fps, 1.95 s
    val = np.sin(2 * np.pi * 1.2 * t)
    c = np.broadcast_to(val[:, None, None, None], (40, ep.SIZE, ep.SIZE, 3)).astype(np.float32)
    x = ep.resample_uniform_30(c, t)
    g = np.arange(x.shape[0]) / 30.0
    assert x.shape[0] == int(np.floor(t[-1] * 30 + 1e-9)) + 1
    assert np.allclose(x[:, 0, 0, 0], np.interp(g, t, val), atol=1e-6)


def test_standardize_whole_array():
    x = np.random.default_rng(1).normal(3, 2, (10, 4, 4, 3))
    z = ep.standardize(x)
    assert abs(z.mean()) < 1e-12 and abs(z.std() - 1) < 1e-12
    assert not np.isnan(ep.standardize(np.ones((2, 2, 2, 3)))).any()


def test_crop_resize_shape_and_clamp():
    rgb = np.zeros((100, 120, 3), np.uint8)
    out = ep.crop_resize(rgb, np.array([-5, 10, 200, 50]))
    assert out.shape == (ep.SIZE, ep.SIZE, 3) and out.dtype == np.uint8


@pytest.mark.skipif(not HAVE_TOOLBOX, reason="pinned rPPG-Toolbox clone not present")
def test_model_chunks_and_causality():
    net, pp = ep.load_model(), ep.post_process()
    x = np.random.default_rng(2).normal(size=(2 * ep.CHUNK + 17, ep.SIZE, ep.SIZE, 3))
    assert ep.forward_chunks(net, x).shape == (2 * ep.CHUNK,)
    c = ep.causality_check(net, pp)
    assert c["first_window_identical"] and c["later_windows_changed"]


@pytest.mark.skipif(not HAVE_TOOLBOX, reason="pinned rPPG-Toolbox clone not present")
def test_hr_conversion_synthetic():
    assert ep.hr_conversion_check(ep.post_process())["max_abs_err_bpm"] <= 1.0
