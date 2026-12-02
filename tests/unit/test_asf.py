"""ASF (D65): Algorithm 1 behaviour on synthetic signals."""

import numpy as np

from facevitals.rppg.classical.asf import A_MAX, DELTA, asf, asf_weights

DC = np.array([180.0, 120.0, 100.0])


def _sig(fs=20.0, n=200, rel=None):
    t = np.arange(n) / fs
    rel = np.array([0.0004, 0.001, 0.0007]) if rel is None else rel
    return DC * (1 + np.sin(2 * np.pi * 1.2 * t)[:, None] * rel), t


def test_all_pass_round_trip_is_exact():
    x, _ = _sig()
    y = asf(x, a_max=np.inf)
    assert np.allclose(y, x, rtol=0, atol=1e-10)


def test_small_pulse_untouched_and_means_kept():
    x, _ = _sig()
    y = asf(x)
    assert np.allclose(y.mean(0), x.mean(0))
    assert np.allclose(y, x, atol=1e-9)  # R amplitude 4e-4 -> bin |F| 2e-4 < a_max


def test_large_component_suppressed_to_delta_level():
    fs, n = 20.0, 200
    t = np.arange(n) / fs
    big = 0.02 * np.sin(2 * np.pi * 2.0 * t)  # bin-centred, |F_R| = 0.01 >> a_max
    pulse = np.sin(2 * np.pi * 1.2 * t)
    x = DC * (1 + big[:, None] * np.array([1.0, 0.5, 1.0]) + pulse[:, None] * np.array([4e-4, 1e-3, 7e-4]))
    y = asf(x)
    yn = y / y.mean(0) - 1
    amp = np.abs(np.fft.fft(yn[:, 0])) / n
    k_big, k_pulse = round(2.0 * n / fs), round(1.2 * n / fs)
    assert amp[k_big] < 1.01 * DELTA  # suppressed to delta (Eq. 6)
    assert abs(amp[k_pulse] - 2e-4) < 1e-6  # pulse kept


def test_weights_rule():
    r = np.zeros(100)
    r[:] = 0.01 * np.sin(2 * np.pi * 5 * np.arange(100) / 100)
    w = asf_weights(r)
    assert np.isclose(w[5], DELTA / 0.005) and np.isclose(w[95], DELTA / 0.005)
    assert np.all(w[[0, 1, 4, 6, 50]] == 1.0)
    assert A_MAX == 0.002


def test_unusable_input_returned_unchanged():
    x = np.zeros((10, 3))
    assert np.array_equal(asf(x), x)
