"""Tests for resampling, detrending and band-pass."""

import numpy as np
import pytest

from facevitals.signal import (
    bandpass,
    detrend,
    effective_rate,
    longest_valid_run,
    uniform_resample,
)

# -- valid runs --------------------------------------------------------------


def test_all_valid_is_one_run():
    t = np.arange(10) / 30.0
    assert longest_valid_run(np.ones(10, bool), t, 0.5) == (0, 10)


def test_invalid_samples_split_the_run():
    valid = np.array([1, 1, 1, 0, 1, 1, 1, 1, 1, 1], bool)
    t = np.arange(10) / 30.0
    assert longest_valid_run(valid, t, 0.5) == (4, 10)


def test_a_time_gap_splits_the_run_even_when_valid():
    """A gap means unknown, and bridging it would invent samples."""
    t = np.array([0.0, 0.03, 0.06, 5.0, 5.03, 5.06, 5.09])
    assert longest_valid_run(np.ones(7, bool), t, 0.5) == (3, 7)


def test_nothing_valid_gives_an_empty_run():
    assert longest_valid_run(np.zeros(5, bool), np.arange(5) / 30.0, 0.5) == (0, 0)


def test_ties_resolve_to_the_earlier_run():
    valid = np.array([1, 1, 1, 0, 1, 1, 1], bool)
    assert longest_valid_run(valid, np.arange(7) / 30.0, 0.5) == (0, 3)


# -- resampling --------------------------------------------------------------


def test_uniform_input_is_left_alone():
    t = np.arange(50) / 25.0
    v = np.sin(t)
    grid, out, fs = uniform_resample(t, v)
    assert fs == pytest.approx(25.0)
    np.testing.assert_allclose(grid, t, atol=1e-9)
    np.testing.assert_allclose(out, v, atol=1e-9)


def test_jittered_timestamps_are_regularised():
    rng = np.random.default_rng(0)
    t = np.cumsum(rng.normal(1 / 30.0, 0.002, 200))
    v = np.sin(2 * np.pi * 1.2 * t)
    grid, out, fs = uniform_resample(t, v)
    assert np.allclose(np.diff(grid), 1 / fs)
    # the sinusoid survives
    assert np.corrcoef(out, np.sin(2 * np.pi * 1.2 * grid))[0, 1] > 0.999


def test_multichannel_resampling_keeps_columns():
    t = np.arange(40) / 20.0
    v = np.column_stack([t, 2 * t, 3 * t])
    _, out, _ = uniform_resample(t, v)
    assert out.shape[1] == 3
    np.testing.assert_allclose(out[:, 1], 2 * out[:, 0], atol=1e-9)


def test_effective_rate_uses_the_median_not_the_mean():
    """One long gap must not drag the reported rate down."""
    t = np.concatenate([np.arange(20) / 30.0, [5.0]])
    assert effective_rate(t) == pytest.approx(30.0, rel=1e-6)


# -- detrend -----------------------------------------------------------------


def test_detrend_removes_a_quadratic():
    x = np.arange(200.0)
    trend = 100 + 0.5 * x + 0.002 * x ** 2
    assert np.abs(detrend(trend)).max() < 1e-6


def test_detrend_keeps_an_oscillation():
    t = np.arange(600) / 30.0
    signal = np.sin(2 * np.pi * 1.2 * t)
    out = detrend(signal + np.linspace(0, 20, t.size))
    assert np.corrcoef(out, signal)[0, 1] > 0.99


def test_detrend_handles_a_window_shorter_than_its_order():
    out = detrend(np.array([1.0, 2.0, 3.0]), order=5)
    assert out.mean() == pytest.approx(0.0)


# -- bandpass ----------------------------------------------------------------


def test_bandpass_keeps_the_band_and_removes_the_rest():
    fs = 30.0
    t = np.arange(600) / fs
    wanted = np.sin(2 * np.pi * 1.2 * t)
    out = bandpass(wanted + 3 * np.sin(2 * np.pi * 0.05 * t)
                   + 2 * np.sin(2 * np.pi * 8.0 * t), fs)
    # Judge the interior: the 0.05 Hz tone has a 20 s period, the same length
    # as the window, so filtfilt leaves a transient at each edge.
    mid = slice(120, 480)
    assert np.corrcoef(out[mid], wanted[mid])[0, 1] > 0.99


def test_causal_and_zero_phase_differ_in_phase():
    """filtfilt uses future samples; a live run cannot, and must say so."""
    fs = 30.0
    t = np.arange(600) / fs
    x = np.sin(2 * np.pi * 1.2 * t)
    zero_phase = bandpass(x, fs, causal=False)
    causal = bandpass(x, fs, causal=True)
    mid = slice(200, 400)
    assert np.corrcoef(zero_phase[mid], x[mid])[0, 1] > 0.99
    assert np.corrcoef(causal[mid], x[mid])[0, 1] < 0.99


def test_band_above_nyquist_is_clipped_not_an_error():
    out = bandpass(np.random.default_rng(0).normal(size=200), 8.0, 0.7, 3.0)
    assert np.all(np.isfinite(out))


def test_an_empty_band_is_rejected():
    with pytest.raises(ValueError, match="empty band"):
        bandpass(np.zeros(200), 30.0, low_hz=3.0, high_hz=3.0)


def test_an_invalid_rate_is_rejected():
    with pytest.raises(ValueError, match="invalid sampling rate"):
        bandpass(np.zeros(200), 0.0)
