import numpy as np

from facevitals.benchmarks.hr_steps import (
    background,
    entropy,
    flatten,
    gain,
    is_good,
    limit,
    refusal,
    track_hr,
)
from facevitals.methods.f1_plus.core import GRID


def bump(c, w=4.0):
    return np.exp(-0.5 * ((GRID - c) / w) ** 2)


def test_beta_zero_changes_nothing():
    s = np.tile(bump(80) + 0.1, (5, 1))
    s /= s.sum(1, keepdims=True)
    assert np.allclose(flatten(s, background({"a": [s]}), 0.0), s)


def test_low_background_no_longer_hides_a_fast_pulse():
    low = np.exp(-(GRID - 42) / 25) + 0.02
    s = np.tile(low + 0.3 * bump(115), (20, 1))
    s /= s.sum(1, keepdims=True)
    t = np.arange(20.0)
    assert track_hr(t, s) < 60
    b = background({"a": [np.tile(low, (3, 1))]})
    assert abs(track_hr(t, flatten(s, b, 1.0)) - 115) <= 1


def test_background_weights_people_equally():
    one, two = np.tile(bump(60), (1, 1)), np.tile(bump(120), (99, 1))
    b = background({"a": [one], "b": [two]})
    assert np.isclose(b[GRID == 60][0], b[GRID == 120][0], rtol=1e-6)


def test_no_windows_gives_no_value():
    assert np.isnan(track_hr(np.zeros(0), np.zeros((0, GRID.size))))


def test_unclear_windows_get_less_weight():
    s = np.stack([bump(80) + 1e-3, bump(80) + 0.2, np.ones(GRID.size)])
    s /= s.sum(1, keepdims=True)
    h = entropy(s)
    g = gain(s, (h[0], h[1]), 1.0)
    assert np.isclose(g[0], 1) and np.isclose(g[1], 0.5) and g[2] < g[1]


def test_unclear_false_peaks_no_longer_win_the_track():
    clear, unclear = bump(110) + 1e-3, 0.6 * bump(60) + 0.12
    s = np.stack([clear] * 8 + [unclear] * 13)
    s /= s.sum(1, keepdims=True)
    t, h = np.arange(21.0), entropy(s)
    assert abs(track_hr(t, s) - 60) <= 1
    assert abs(track_hr(t, s, gain(s, (h.min(), h.max()), 0.3)) - 110) <= 2


def test_limit_uses_good_results_only():
    rows = [{"step1": 70.0, "v3": 70.0 + i, "ref": 70.0} for i in range(11)]
    assert np.isclose(limit(rows), 9)
    assert np.isclose(limit([*rows, {"step1": 60.0, "v3": 120.0, "ref": 120.0}]), 9)


def test_refusal_counts():
    assert is_good(100, 109) and not is_good(60, 67)
    d = [{"step1": 70.0, "ref": 70.0, "shown": True}, {"step1": 70.0, "ref": 71.0, "shown": False},
         {"step1": 70.0, "ref": 110.0, "shown": False}, {"step1": 70.0, "ref": 100.0, "shown": True}]
    r = refusal(d)
    assert (r["refused"], r["wrong10_all"], r["wrong10_shown"], r["good_refused"]) == (2, 2, 1, 1)
    assert r["wrong10_pct_shown"] == 50 and r["mae_shown"] == 15
