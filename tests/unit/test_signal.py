"""Unit tests for signal utilities. Synthetic signals only; no clinical meaning."""

import numpy as np
import pytest

from facevitals.signal import HR_BAND_HZ, bandpass, dominant_frequency, resample_uniform


def tone(f, fs, duration=20.0, amp=1.0, phase=0.0):
    t = np.arange(int(duration * fs)) / fs
    return amp * np.sin(2 * np.pi * f * t + phase)


def gain(f, fs, **kw):
    x = tone(f, fs, duration=60.0)
    y = bandpass(x, fs, **kw)
    mid = slice(len(x) // 4, 3 * len(x) // 4)
    return np.std(y[mid]) / np.std(x[mid])


# ---------------------------------------------------------------- bandpass


@pytest.mark.parametrize("fs", [30.0, 10.0])
def test_bandpass_passes_hr_band_and_rejects_outside(fs):
    assert gain(1.5, fs) > 0.9
    assert gain(0.15, fs) < 0.1  # slow drift / respiration-like
    if fs > 2 * 6.0:
        assert gain(6.0, fs) < 0.25


def test_bandpass_short_and_degenerate_inputs():
    assert bandpass(np.ones(5), 30.0).shape == (5,)
    assert np.all(bandpass(np.ones(1), 30.0) == 0)
    np.testing.assert_allclose(bandpass(np.full(300, 7.0), 30.0), 0.0, atol=1e-9)


def test_bandpass_rejects_bad_settings():
    with pytest.raises(ValueError):
        bandpass(np.zeros(100), 1.0)  # 0.7 Hz not below Nyquist 0.5 Hz
    with pytest.raises(ValueError):
        bandpass(np.zeros(100), 30.0, band=(3.0, 0.7))


def test_bandpass_upper_cut_limited_below_nyquist_at_6_fps():
    y = bandpass(tone(1.2, 6.0), 6.0)  # band 0.7-3.0 Hz does not fit; must not raise
    assert np.all(np.isfinite(y))


# ---------------------------------------------------------------- dominant_frequency


@pytest.mark.parametrize("fs", [30.0, 10.0])
@pytest.mark.parametrize("f", [0.75, 1.37, 2.9])
def test_dominant_frequency_of_tone(f, fs):
    assert dominant_frequency(tone(f, fs), fs) == pytest.approx(f, abs=1 / 60)  # within 1 bpm


def test_dominant_frequency_prefers_fundamental_over_weaker_harmonic():
    fs = 30.0
    x = tone(1.1, fs) + tone(2.2, fs, amp=0.5)
    assert dominant_frequency(x, fs) == pytest.approx(1.1, abs=1 / 60)


def test_dominant_frequency_ignores_strong_out_of_band_component():
    fs = 30.0
    x = tone(0.25, fs, amp=10.0) + tone(1.5, fs, amp=0.3)
    assert dominant_frequency(x, fs) == pytest.approx(1.5, abs=1 / 60)


@pytest.mark.parametrize("x", [np.zeros(600), np.full(600, 3.0), np.array([1.0]), np.r_[np.ones(9), np.nan]])
def test_dominant_frequency_flat_or_bad_input_is_nan(x):
    assert np.isnan(dominant_frequency(x, 30.0))


def test_hr_band_is_official():
    assert HR_BAND_HZ == (0.7, 3.0)


# ---------------------------------------------------------------- resample_uniform


def test_resample_linear_signal_exact_and_grid_uniform():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.uniform(0.028, 0.038, 300))
    x = np.column_stack([2 * t + 1, -t])
    grid, xu, fs = resample_uniform(t, x, fs=30.0)
    assert fs == 30.0 and grid[0] == t[0] and grid[-1] <= t[-1]
    np.testing.assert_allclose(np.diff(grid), 1 / 30.0)
    np.testing.assert_allclose(xu, np.column_stack([2 * grid + 1, -grid]), atol=1e-9)


def test_resample_default_fs_is_median_rate():
    t = np.arange(100) / 20.0
    _, xu, fs = resample_uniform(t, np.sin(t))
    assert fs == pytest.approx(20.0) and xu.shape == (100,)


@pytest.mark.parametrize(
    "t,x",
    [([0.0], [1.0]), ([0.0, 0.0], [1.0, 2.0]), ([0.0, 1.0], [1.0]), ([0.0, 1.0], [1.0, np.nan])],
)
def test_resample_rejects_bad_input(t, x):
    with pytest.raises(ValueError):
        resample_uniform(np.array(t), np.array(x))
