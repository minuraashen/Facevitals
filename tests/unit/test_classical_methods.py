"""Acceptance checks for GREEN, POS and CHROM (docs/ROUND1_WORKPLAN.md section 2).

Synthetic signals only. These prove the mathematics, not that the methods
recover a pulse from a real face.
"""

import numpy as np
import pytest

from facevitals.contracts import ROI_ORDER, RoiId, SignalWindow
from facevitals.rppg.classical import METHODS, chrom, extract, green, pos
from facevitals.vitals import spectral_peak

DC = np.array([160.0, 120.0, 100.0])
CHANNEL_GAIN = np.array([0.4, 1.0, 0.6])  # green strongest, as in the literature


def make_window(fs=30.0, duration=20.0, bpm=72.0, amplitude=0.01,
                drift=6.0, noise=0.0, valid=None, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(0.0, duration, 1.0 / fs)
    k = len(ROI_ORDER)
    pulse = np.sin(2 * np.pi * (bpm / 60.0) * t)[:, None] * (DC * CHANNEL_GAIN * amplitude)
    slope = np.linspace(0.0, drift, t.size)[:, None] * np.array([1.0, 0.8, 0.6])
    rgb = DC + pulse + slope
    if noise:
        rgb = rgb + rng.normal(0.0, noise, rgb.shape)
    flags = np.ones((t.size, k), bool) if valid is None else valid
    mean = np.repeat(rgb[:, None, :], k, axis=1)
    mean = np.where(flags[:, :, None], mean, np.nan)
    return SignalWindow(1, ROI_ORDER, t, mean, flags)


def peak_bpm(candidate, fs):
    peak = spectral_peak(candidate.values, fs)
    return peak.frequency_hz * 60.0 if peak else float("nan")


# -- frequency recovery ------------------------------------------------------


@pytest.mark.parametrize("method", ["green", "pos", "chrom"])
@pytest.mark.parametrize("fs", [30.0, 10.0])
@pytest.mark.parametrize("bpm", [48.0, 67.3, 101.7, 150.0])
def test_synthetic_frequency_is_recovered(method, fs, bpm):
    """Within 1 bpm at 30 fps and at 10 fps, the official constrained rate.

    The rates are chosen off the FFT bin grid on purpose: a 20 s window has
    3 bpm between bins, so reading the largest bin cannot pass this.
    """
    window = make_window(fs=fs, bpm=bpm)
    candidate = extract(window, RoiId.FOREHEAD, method)
    assert abs(peak_bpm(candidate, fs) - bpm) < 1.0


@pytest.mark.parametrize("method", ["green", "pos", "chrom"])
def test_recovery_survives_noise(method):
    window = make_window(bpm=72.0, noise=0.3)
    assert abs(peak_bpm(extract(window, RoiId.FOREHEAD, method), 30.0) - 72.0) < 1.0


@pytest.mark.parametrize("method", ["green", "pos", "chrom"])
def test_drift_does_not_capture_the_peak(method):
    """A ramp many times the pulse amplitude must not become the answer."""
    window = make_window(bpm=90.0, amplitude=0.004, drift=40.0)
    assert abs(peak_bpm(extract(window, RoiId.FOREHEAD, method), 30.0) - 90.0) < 1.0


# -- the published forms -----------------------------------------------------


def test_pos_window_length_follows_the_measured_rate():
    """l = 32 is 1.6 s only at the paper's 20 fps."""
    for fs, expected in ((20.0, 32), (30.0, 48), (10.0, 16)):
        meta = pos(make_window(fs=fs), RoiId.FOREHEAD).metadata
        assert meta["window_samples"] == expected


def test_pos_applies_no_bandpass():
    """Wang: "even the commonly used band-pass filtering is not used"."""
    assert pos(make_window(), RoiId.FOREHEAD).metadata["bandpassed"] is False


def test_pos_slides_one_sample_at_a_time():
    assert pos(make_window(), RoiId.FOREHEAD).metadata["stride"] == 1


def test_chrom_uses_half_overlap_and_a_band():
    meta = chrom(make_window(), RoiId.FOREHEAD).metadata
    assert meta["overlap"] == 0.5
    assert meta["band_hz"] == (0.666, 4.0)


def test_green_records_its_filter_direction():
    assert green(make_window(), RoiId.FOREHEAD, causal=True).metadata["causal"] is True
    assert green(make_window(), RoiId.FOREHEAD).metadata["causal"] is False


def test_pos_and_chrom_combine_with_opposite_signs():
    """POS tunes with a plus, CHROM with a minus. Flipping either breaks both."""
    import inspect

    from facevitals.rppg.classical import methods as m

    assert "s[0] + ratio * s[1]" in inspect.getsource(m.pos)
    assert "xf - alpha * yf" in inspect.getsource(m.chrom)


# -- degenerate input --------------------------------------------------------


@pytest.mark.parametrize("method", ["green", "pos", "chrom"])
def test_constant_input_produces_no_nan(method):
    """A flat signal has a zero standard deviation in the ratio's denominator."""
    t = np.arange(0.0, 20.0, 1 / 30.0)
    k = len(ROI_ORDER)
    rgb = np.repeat(DC[None, :], t.size, axis=0)
    window = SignalWindow(1, ROI_ORDER, t, np.repeat(rgb[:, None, :], k, axis=1),
                          np.ones((t.size, k), bool))
    values = extract(window, RoiId.FOREHEAD, method).values
    assert np.all(np.isfinite(values))


@pytest.mark.parametrize("method", ["green", "pos", "chrom"])
def test_an_all_invalid_roi_yields_an_empty_waveform(method):
    flags = np.zeros((600, len(ROI_ORDER)), bool)
    window = make_window(valid=flags)
    candidate = extract(window, RoiId.FOREHEAD, method)
    assert candidate.values.size == 0
    assert candidate.metadata["reason"] == "no valid run"


@pytest.mark.parametrize("method", ["green", "pos", "chrom"])
def test_only_the_longest_valid_run_is_used(method):
    flags = np.ones((600, len(ROI_ORDER)), bool)
    flags[100:140, :] = False
    candidate = extract(make_window(valid=flags), RoiId.FOREHEAD, method)
    # The run after the hole is the longer one: 460 samples.
    assert 440 <= candidate.values.size <= 470


def test_unknown_method_is_rejected():
    with pytest.raises(ValueError, match="unknown method"):
        extract(make_window(), RoiId.FOREHEAD, "eulerian")


def test_the_registry_lists_what_round_one_needs():
    assert set(METHODS) == {"green", "pos", "chrom"}


# -- contract ----------------------------------------------------------------


@pytest.mark.parametrize("method", ["green", "pos", "chrom"])
def test_candidate_satisfies_the_contract(method):
    candidate = extract(make_window(), RoiId.FOREHEAD, method)
    assert candidate.target_id == 1
    assert candidate.roi_ids == (RoiId.FOREHEAD,)
    assert candidate.method == method
    assert candidate.values.shape == candidate.timestamps_s.shape
    assert not candidate.values.flags.writeable
