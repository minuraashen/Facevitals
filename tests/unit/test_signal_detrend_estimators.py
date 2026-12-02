"""Detrending and HR frequency estimators on synthetic signals (not clinical evidence)."""

import numpy as np
import pytest

from facevitals.signal.detrend import (
    _smoothness_priors_trend,
    detrend_signal,
    smoothness_priors_lambda,
)
from facevitals.signal.filters import bandpass
from facevitals.signal.spectrum import estimate_frequency, peak_count_frequency, welch_frequency
from facevitals.vitals import HrEstimator


@pytest.mark.parametrize("fs", [30.0, 10.0])
@pytest.mark.parametrize("cutoff", [0.3, 0.5])
def test_lambda_gives_half_gain_at_the_cutoff(fs, cutoff):
    t = np.arange(int(120 * fs)) / fs  # long signal: judge the interior, away from the ends
    x = np.sin(2 * np.pi * cutoff * t)
    trend = _smoothness_priors_trend(x, smoothness_priors_lambda(cutoff, fs))
    mid = slice(len(t) // 4, 3 * len(t) // 4)
    gain = np.std(trend[mid]) / np.std(x[mid])
    assert gain == pytest.approx(0.5, abs=0.02)


def test_detrend_keeps_the_pulse_and_removes_slow_drift():
    fs = 30.0
    t = np.arange(300) / fs
    pulse, drift = 0.1 * np.sin(2 * np.pi * 1.2 * t), 3 * np.sin(2 * np.pi * 0.1 * t) + 0.5 * t
    x = pulse + drift
    before = x.copy()
    y = detrend_signal(x, fs, "smoothness_priors", 0.5)
    np.testing.assert_array_equal(x, before)  # input untouched
    mid = slice(60, 240)
    assert np.std(y[mid] - pulse[mid]) < 0.05 * np.std(drift)
    assert np.allclose(detrend_signal(x, fs, "none"), x)
    lin = detrend_signal(pulse + 0.5 * t, fs, "linear")
    assert abs(np.polyfit(t, lin, 1)[0]) < 1e-3
    with pytest.raises(ValueError):
        detrend_signal(x, fs, "bogus")
    with pytest.raises(ValueError):
        smoothness_priors_lambda(20.0, fs)


def test_energy_just_below_the_band_fools_plain_estimate_but_not_smoothness_priors():
    # the failure seen on real GREEN estimates: a component just under 0.7 Hz leaks through the
    # band-pass and wins at the band edge (42 bpm)
    fs = 30.0
    t = np.arange(300) / fs
    x = 0.1 * np.sin(2 * np.pi * 1.2 * t) + np.sin(2 * np.pi * 0.6 * t)
    plain = estimate_frequency(bandpass(x, fs), fs) * 60
    fixed = estimate_frequency(bandpass(detrend_signal(x, fs, "smoothness_priors", 0.5), fs), fs) * 60
    assert plain < 45 and abs(fixed - 72) < 1


@pytest.mark.parametrize("fs", [30.0, 10.0])
@pytest.mark.parametrize("f_hz", [0.8, 1.2, 2.5])
@pytest.mark.parametrize("method", ["periodogram", "welch", "peak_count"])
def test_estimators_recover_known_frequency(fs, f_hz, method):
    t = np.arange(int(10 * fs)) / fs
    x = np.sin(2 * np.pi * f_hz * t) + 0.3 * np.sin(2 * np.pi * 2 * f_hz * t + 1.0)  # with a harmonic
    tol = 3.0 if method == "peak_count" else 1.0  # bpm; peak timing is coarse at 10 fps
    assert abs(estimate_frequency(x, fs, method) * 60 - f_hz * 60) < tol


def test_estimator_failures_are_nan():
    fs = 30.0
    assert np.isnan(welch_frequency(np.zeros(300), fs))
    assert np.isnan(peak_count_frequency(np.zeros(300), fs))
    assert np.isnan(peak_count_frequency(np.sin(2 * np.pi * 0.5 * np.arange(45) / fs), fs))  # < 3 peaks
    with pytest.raises(ValueError):
        estimate_frequency(np.ones(10), fs, "bogus")
    with pytest.raises(ValueError):
        HrEstimator(detrend="bogus")
    with pytest.raises(ValueError):
        HrEstimator(spectral_method="fft")


# ---------------------------------------------------------------- band-pass order (D28)


@pytest.mark.parametrize("fs", [30.0, 10.0])
@pytest.mark.parametrize("order", [2, 4, 6])
def test_bandpass_order_gain_matches_design(fs, order):
    from scipy.signal import butter, sosfreqz

    t = np.arange(int(120 * fs)) / fs
    hi = min(3.0, 0.95 * fs / 2)
    sos = butter(order, [0.7, hi], btype="bandpass", fs=fs, output="sos")
    for f in (0.5, 0.6, 1.2):
        y = bandpass(np.sin(2 * np.pi * f * t), fs, order=order)
        mid = slice(len(t) // 4, 3 * len(t) // 4)
        measured = np.std(y[mid]) / np.std(np.sin(2 * np.pi * f * t[mid]))
        expected = abs(sosfreqz(sos, worN=[f], fs=fs)[1][0]) ** 2  # zero-phase: |H|^2
        assert measured == pytest.approx(expected, rel=0.02, abs=1e-3)


@pytest.mark.parametrize("order", [2, 4, 6])
@pytest.mark.parametrize("bpm", [45.0, 175.0])
def test_band_edge_pulses_survive_every_order(order, bpm):
    fs = 30.0
    t = np.arange(300) / fs
    w = bandpass(np.sin(2 * np.pi * bpm / 60 * t), fs, order=order)
    assert abs(estimate_frequency(w, fs) * 60 - bpm) < 1.5


def test_higher_order_removes_the_leak_below_the_band():
    fs = 30.0
    t = np.arange(300) / fs
    x = 0.1 * np.sin(2 * np.pi * 1.2 * t) + np.sin(2 * np.pi * 0.6 * t)
    assert estimate_frequency(bandpass(x, fs, order=2), fs) * 60 < 45
    assert abs(estimate_frequency(bandpass(x, fs, order=4), fs) * 60 - 72) < 1


def test_invalid_bandpass_order_rejected():
    for bad in (0, 9, 2.5):
        with pytest.raises(ValueError):
            HrEstimator(bandpass_order=bad)
