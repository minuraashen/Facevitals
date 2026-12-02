"""Acceptance checks for the HR estimator (docs/ROUND1_WORKPLAN.md section 2).

Every refusal must be reachable, and no refusal may carry a value.
"""

import numpy as np
import pytest

from facevitals.contracts import RoiId, Validity, VitalParameter, WaveformCandidate
from facevitals.vitals import HeartRateEstimator, spectral_peak


def waveform(values, fs=30.0, method="pos", start=0.0):
    t = start + np.arange(len(values)) / fs
    return WaveformCandidate(
        target_id=1, method=method, roi_ids=(RoiId.FOREHEAD,),
        timestamps_s=t, values=np.asarray(values, float),
        valid=np.ones(len(values), bool),
    )


def sine(bpm, fs=30.0, duration=20.0, amplitude=1.0, noise=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration, 1.0 / fs)
    v = amplitude * np.sin(2 * np.pi * (bpm / 60.0) * t)
    return v + rng.normal(0.0, noise, t.size) if noise else v


# -- accuracy ----------------------------------------------------------------


@pytest.mark.parametrize("fs", [30.0, 20.0, 10.0])
@pytest.mark.parametrize("bpm", [45.0, 67.3, 101.7, 175.0])
def test_within_one_bpm(fs, bpm):
    """The official check. Rates sit off the bin grid deliberately.

    A 20 s window has 3 bpm between FFT bins, so taking the largest bin cannot
    pass this at any frame rate; the peak has to be interpolated.
    """
    result = HeartRateEstimator().estimate(waveform(sine(bpm, fs), fs))
    assert result.is_valid
    assert abs(result.value - bpm) < 1.0


def test_accuracy_holds_on_a_ten_second_window():
    """6 bpm between bins here, so this is the harder case."""
    result = HeartRateEstimator().estimate(waveform(sine(83.4, 30.0, 10.0), 30.0))
    assert abs(result.value - 83.4) < 1.0


def test_noise_does_not_break_recovery():
    result = HeartRateEstimator().estimate(waveform(sine(72.0, noise=0.5), 30.0))
    assert result.is_valid
    assert abs(result.value - 72.0) < 1.0


def test_the_fundamental_beats_its_harmonic():
    """A strong second harmonic must not be read as the rate."""
    t = np.arange(0.0, 20.0, 1 / 30.0)
    v = np.sin(2 * np.pi * 1.2 * t) + 0.6 * np.sin(2 * np.pi * 2.4 * t)
    result = HeartRateEstimator().estimate(waveform(v, 30.0))
    assert abs(result.value - 72.0) < 1.0


# -- refusals ----------------------------------------------------------------


def test_too_few_samples():
    result = HeartRateEstimator().estimate(waveform([1.0]))
    assert result.validity is Validity.INSUFFICIENT_SAMPLES
    assert result.value is None


def test_a_short_window_is_still_warming_up():
    result = HeartRateEstimator().estimate(waveform(sine(72.0, 30.0, 3.0), 30.0))
    assert result.validity is Validity.WARMING_UP
    assert result.value is None


def test_a_rate_below_nyquist_for_the_band_is_unsupported():
    """At 5 fps the 3 Hz edge is above Nyquist, so a peak there is an alias."""
    result = HeartRateEstimator().estimate(waveform(sine(72.0, 5.0, 20.0), 5.0))
    assert result.validity is Validity.UNSUPPORTED_SAMPLING
    assert result.value is None


def test_a_rate_outside_the_plausible_range_is_refused():
    estimator = HeartRateEstimator(low_hz=0.5, high_hz=4.0, min_bpm=40.0, max_bpm=180.0)
    result = estimator.estimate(waveform(sine(200.0, 30.0), 30.0))
    assert result.validity is Validity.OUT_OF_RANGE
    assert result.value is None


def test_a_flat_signal_is_refused():
    result = HeartRateEstimator().estimate(waveform(np.zeros(600), 30.0))
    assert not result.is_valid
    assert result.value is None


def test_the_snr_gate_is_off_until_it_has_been_fitted():
    """A threshold chosen by eye would be tuned on the test set by accident."""
    assert HeartRateEstimator().min_snr_db is None


def test_the_snr_gate_rejects_noise_when_enabled():
    rng = np.random.default_rng(3)
    estimator = HeartRateEstimator(min_snr_db=0.0)
    result = estimator.estimate(waveform(rng.normal(size=600), 30.0))
    assert result.validity is Validity.LOW_QUALITY
    assert result.value is None


@pytest.mark.parametrize("duration", [3.0, 20.0])
def test_no_refusal_ever_carries_a_value(duration):
    estimator = HeartRateEstimator(min_snr_db=99.0)
    result = estimator.estimate(waveform(sine(72.0, 30.0, duration), 30.0))
    if not result.is_valid:
        assert result.value is None


# -- the result record -------------------------------------------------------


def test_result_describes_its_own_provenance():
    candidate = waveform(sine(72.0), 30.0, method="chrom")
    result = HeartRateEstimator(config_version="test-1").estimate(candidate)
    assert result.parameter is VitalParameter.HR
    assert result.unit == "bpm"
    assert result.method == "chrom"
    assert result.config_version == "test-1"
    assert result.target_id == 1


def test_output_time_never_precedes_the_window_end():
    """No look-ahead: a live result cannot be dated before its own data."""
    result = HeartRateEstimator().estimate(waveform(sine(72.0), 30.0, start=100.0))
    assert result.output_timestamp_s >= result.window_end_s
    assert result.window_start_s == pytest.approx(100.0)


def test_quality_is_reported_within_range():
    result = HeartRateEstimator().estimate(waveform(sine(72.0), 30.0))
    assert 0.0 <= result.quality <= 1.0


# -- the peak finder ---------------------------------------------------------


def test_peak_refinement_beats_the_bin_grid():
    """Without interpolation the answer would land on a 3 bpm grid."""
    fs, bpm = 30.0, 67.3
    peak = spectral_peak(sine(bpm, fs, 20.0), fs)
    assert abs(peak.frequency_hz * 60.0 - bpm) < 0.5


def test_a_clean_tone_scores_better_than_noise():
    fs = 30.0
    clean = spectral_peak(sine(72.0, fs), fs)
    noisy = spectral_peak(np.random.default_rng(1).normal(size=600), fs)
    assert clean.snr_db > noisy.snr_db
    assert clean.power_fraction > noisy.power_fraction


def test_peak_returns_nothing_for_an_empty_or_flat_input():
    assert spectral_peak(np.zeros(600), 30.0) is None
    assert spectral_peak(np.zeros(2), 30.0) is None
