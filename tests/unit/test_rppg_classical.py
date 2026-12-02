"""Synthetic frequency tests for GREEN, POS and CHROM.

The synthetic skin model is a test fixture, not physiology: RGB means = skin DC level x
illumination x (1 + small pulsatile change along a blood-volume direction) + sensor noise.
Passing these tests shows the maths works; it is not evidence of accuracy on real video.
"""

import numpy as np
import pytest

from facevitals.contracts import ROI_ORDER, RoiId, SignalWindow
from facevitals.rppg.classical import METHODS, POS_PROJECTION, chrom, extract_waveform, green, pos
from facevitals.signal import dominant_frequency

SKIN_DC = np.array([150.0, 100.0, 80.0])  # R, G, B means of a lit skin patch (arbitrary)
PBV = np.array([0.33, 0.77, 0.53])  # blood-volume pulse direction quoted in Wang et al. 2017
PULSE_AMP = 0.005  # 0.5 % pulsatile modulation
BPM_TOL = 1.0


def synth_rgb(f_hz, fs, duration=20.0, *, timestamps=None, noise=0.05, light=None, seed=0):
    """T x 3 synthetic RGB means. ``light(t)`` multiplies all channels (illumination/motion)."""
    t = np.arange(round(duration * fs)) / fs if timestamps is None else np.asarray(timestamps)
    pulse = np.sin(2 * np.pi * f_hz * t)
    illum = np.ones_like(t) if light is None else light(t)
    rgb = SKIN_DC * illum[:, None] * (1.0 + PULSE_AMP * PBV * pulse[:, None])
    rgb += np.random.default_rng(seed).normal(0.0, noise, rgb.shape)
    return t, rgb


# GREEN+SSA (D48) keeps only components with a 2:1 harmonic partner; a pure sine has none, so it
# is excluded from the pure-sine recovery tests (documented limitation, D49; see test_green_ssa.py)
SINE_METHODS = sorted(m for m in METHODS if not m.startswith("green_ssa"))


def window_from(t, rgb, roi_valid=True):
    k = len(ROI_ORDER)
    mean = np.repeat(rgb[:, None, :], k, axis=1)
    valid = np.ones((len(t), k), dtype=bool)
    if not roi_valid:
        valid[len(t) // 2, 1] = False
        mean[len(t) // 2, 1] = np.nan
    return SignalWindow(7, ROI_ORDER, t, mean, valid)


def estimate_bpm(method, f_hz, fs, **kw):
    t, rgb = synth_rgb(f_hz, fs, **kw)
    cand = extract_waveform(window_from(t, rgb), method, RoiId.FOREHEAD)
    return 60.0 * dominant_frequency(cand.values, cand.metadata["fs_hz"])


# ---------------------------------------------------------------- frequency recovery


@pytest.mark.parametrize("method", SINE_METHODS)
@pytest.mark.parametrize("fs", [30.0, 10.0])
@pytest.mark.parametrize("f_hz", [0.75, 1.2, 2.0, 2.9])
def test_recovers_pulse_rate_within_1_bpm(method, fs, f_hz):
    assert estimate_bpm(method, f_hz, fs) == pytest.approx(60.0 * f_hz, abs=BPM_TOL)


@pytest.mark.parametrize("method", SINE_METHODS)
def test_recovers_pulse_rate_with_jittered_timestamps(method):
    fs = 30.0
    rng = np.random.default_rng(1)
    t = np.arange(600) / fs + rng.uniform(-0.005, 0.005, 600)  # +-5 ms capture jitter
    t, rgb = synth_rgb(1.4, fs, timestamps=t)
    cand = extract_waveform(window_from(t, rgb), method, RoiId.LEFT_CHEEK)
    bpm = 60.0 * dominant_frequency(cand.values, cand.metadata["fs_hz"])
    assert bpm == pytest.approx(84.0, abs=BPM_TOL)


# ---------------------------------------------------------------- illumination disturbance


def in_band_flicker(t):
    """Common intensity change at 1.9 Hz, ~5x the pulse in the green channel."""
    return 1.0 + 0.02 * np.sin(2 * np.pi * 1.9 * t)


@pytest.mark.parametrize("method", ["pos", "chrom"])
def test_pos_and_chrom_cancel_common_intensity_change(method):
    assert estimate_bpm(method, 1.2, 30.0, light=in_band_flicker) == pytest.approx(72.0, abs=BPM_TOL)


def test_green_is_fooled_by_common_intensity_change():
    """Characterizes why POS/CHROM are needed: GREEN locks onto the 1.9 Hz disturbance."""
    assert estimate_bpm("green", 1.2, 30.0, light=in_band_flicker) == pytest.approx(114.0, abs=BPM_TOL)


# ---------------------------------------------------------------- degenerate input


@pytest.mark.parametrize("method", sorted(METHODS))
def test_constant_input_gives_finite_zero_and_is_flagged(method):
    t = np.arange(300) / 30.0
    rgb = np.tile(SKIN_DC, (300, 1))
    raw = METHODS[method](rgb, 30.0)
    assert np.all(np.isfinite(raw)) and np.allclose(raw, 0.0)
    cand = extract_waveform(window_from(t, rgb), method, RoiId.FOREHEAD)
    assert cand.metadata["flat"] and cand.quality == 0.0
    assert np.all(np.isfinite(cand.values))
    assert np.isnan(dominant_frequency(cand.values, 30.0))


@pytest.mark.parametrize("fn", [pos, chrom])
def test_input_shorter_than_one_window_gives_zeros(fn):
    _, rgb = synth_rgb(1.2, 30.0, duration=1.0)  # 30 samples < 48 (1.6 s)
    assert np.all(fn(rgb, 30.0) == 0.0)


@pytest.mark.parametrize("fn", [green, pos, chrom])
def test_black_input_does_not_divide_by_zero(fn):
    out = fn(np.zeros((200, 3)), 30.0)
    assert np.all(np.isfinite(out)) and np.allclose(out, 0.0)


@pytest.mark.parametrize("fn", [green, pos, chrom])
def test_rejects_bad_shapes_and_nan(fn):
    with pytest.raises(ValueError):
        fn(np.ones((100, 4)), 30.0)
    bad = np.ones((100, 3))
    bad[5, 1] = np.nan
    with pytest.raises(ValueError):
        fn(bad, 30.0)


# ---------------------------------------------------------------- method properties


def test_pos_projection_is_orthogonal_to_unit_skin_tone():
    np.testing.assert_allclose(POS_PROJECTION @ np.ones(3), 0.0)


def test_methods_do_not_modify_raw_input():
    _, rgb = synth_rgb(1.2, 30.0)
    before = rgb.copy()
    for fn in (green, pos, chrom):
        fn(rgb, 30.0)
    np.testing.assert_array_equal(rgb, before)


def test_pos_window_length_follows_paper_at_20_fps():
    # Wang et al.: l = 32 at 20 fps (1.6 s). An input of 31 samples is shorter than one window.
    _, rgb = synth_rgb(1.2, 20.0, duration=31 / 20)
    assert np.all(pos(rgb, 20.0) == 0.0)
    _, rgb = synth_rgb(1.2, 20.0, duration=32 / 20)
    assert np.any(pos(rgb, 20.0) != 0.0)


# ---------------------------------------------------------------- extraction adapter


def test_candidate_fields_and_raw_window_untouched():
    t, rgb = synth_rgb(1.2, 30.0)
    win = window_from(t, rgb)
    cand = extract_waveform(win, "pos", "right_cheek", window_s=1.6)
    assert cand.method == "pos" and cand.roi_ids == (RoiId.RIGHT_CHEEK,)
    assert cand.target_id == 7 and cand.valid.all() and cand.quality is None
    assert cand.metadata["fs_hz"] == pytest.approx(30.0)
    assert cand.metadata["param_window_s"] == 1.6 and not cand.metadata["flat"]
    assert win.mean_rgb.flags.writeable is False


def test_roi_with_invalid_samples_gives_all_invalid_candidate():
    t, rgb = synth_rgb(1.2, 30.0)
    cand = extract_waveform(window_from(t, rgb, roi_valid=False), "pos", RoiId.LEFT_CHEEK)
    assert not cand.valid.any() and np.all(np.isnan(cand.values))
    assert cand.metadata["reason"] == "roi_invalid_samples"
    other = extract_waveform(window_from(t, rgb, roi_valid=False), "pos", RoiId.FOREHEAD)
    assert other.valid.all()  # other ROIs unaffected


def test_unknown_method_rejected():
    t, rgb = synth_rgb(1.2, 30.0)
    with pytest.raises(ValueError):
        extract_waveform(window_from(t, rgb), "ica", RoiId.FOREHEAD)
