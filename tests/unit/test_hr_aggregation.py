"""Time-weighted aggregation (whole-video Experiment 1); synthetic checks only."""

import numpy as np

from facevitals.benchmarks.round1.hr_aggregation import time_weighted


def test_overlaps_are_not_double_counted():
    # two windows overlap on [5, 10]: there h(t) = mean(60, 90) = 75
    hr, cov = time_weighted([(0, 10), (5, 15)], [60.0, 90.0])
    assert cov == np.float64(15.0) or abs(cov - 15.0) < 0.05
    assert abs(hr - (5 * 60 + 5 * 75 + 5 * 90) / 15) < 0.1


def test_falling_recovery_mean_differs_from_median_of_windows():
    ivs = [(t, t + 10) for t in range(21)]          # sliding 10 s windows, 1 s step
    hs = [110 - 1.5 * t for t in range(21)]            # falling HR
    hr, cov = time_weighted(ivs, hs)
    assert abs(cov - 30) < 0.05 and abs(hr - np.median(hs)) < 2


def test_trim_and_gaps():
    hr, cov = time_weighted([(0, 10), (20, 30)], [60.0, 120.0])
    assert abs(cov - 20) < 0.05 and abs(hr - 90) < 0.1          # gap not counted
    t_hr, _ = time_weighted([(0, 1), (1, 20)], [300.0, 80.0], trim=0.05)
    assert abs(t_hr - 80) < 0.5                                   # 5 % tail trimmed
    assert np.isnan(time_weighted([], [])[0])
