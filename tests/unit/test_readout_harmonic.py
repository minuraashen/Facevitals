"""D80 S checks: harmonic support and dominance-weighted median (synthetic signals only)."""

import numpy as np

from facevitals.rppg.classical.readout import (
    bpm_grid,
    dominance_weight,
    grid_spectrum,
    harmonic_score,
    weighted_median,
)
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import bandpass
from facevitals.signal.spectrum import peak_dominance_db

FS, BAND = 30.0, (0.7, 3.0)
GRID = bpm_grid(BAND)
T = np.arange(300) / FS
HI_W = min(2 * 3.0 + 0.2, 0.45 * FS)


def _paths(x):
    d = detrend_signal(x, FS, "smoothness_priors", 0.5)
    return bandpass(d, FS, BAND, order=2), bandpass(d, FS, (0.7, HI_W), order=2)


def test_harmonic_support_picks_true_pulse():
    r = np.random.default_rng(0)
    f0, fn = 2.0, 85 / 60  # pulse 120 bpm with 2nd harmonic; stronger 85 bpm noise line without one
    x = (np.sin(2 * np.pi * f0 * T) + 0.6 * np.sin(2 * np.pi * 2 * f0 * T + 0.4)
         + 1.4 * np.sin(2 * np.pi * fn * T + 1.0) + 0.1 * r.normal(size=T.size))
    nb, wide = _paths(x)
    q = grid_spectrum(nb, FS, BAND, GRID)
    assert abs(GRID[np.argmax(q)] - 85) <= 1.0  # plain peak is wrong
    s = harmonic_score(q, wide, FS, GRID, HI_W)
    assert abs(GRID[np.argmax(s)] - 120) <= 1.0


def test_dominance_weights_noise_lower():
    r = np.random.default_rng(1)
    clean, _ = _paths(np.sin(2 * np.pi * 1.3 * T) + 0.2 * r.normal(size=T.size))
    noise, _ = _paths(r.normal(size=T.size))
    dc = peak_dominance_db(clean, FS, 1.3, BAND)
    fq = GRID[np.argmax(grid_spectrum(noise, FS, BAND, GRID))] / 60
    dn = peak_dominance_db(noise, FS, fq, BAND)
    assert dominance_weight(dc) > dominance_weight(dn)
    assert dominance_weight(float("nan")) == 1.0 and dominance_weight(float("inf")) == 100.0


def test_weighted_median():
    v = [70.0, 80.0, None, 90.0, 100.0, 60.0]
    assert weighted_median(v, [1] * 6) == float(np.median([60, 70, 80, 90, 100]))
    assert weighted_median([70.0, 100.0, 101.0], [1, 5, 1]) == 100.0
    assert np.isnan(weighted_median([None], [1]))
