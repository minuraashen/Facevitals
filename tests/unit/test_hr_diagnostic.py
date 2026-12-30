"""Spectral reference statistics used by the HR diagnostic (synthetic, mathematical checks)."""

import numpy as np

from facevitals.benchmarks.round1.hr_diagnostic import spectrum_stats
from facevitals.signal.spectrum import band_spectrum

FS = 30.0
T = np.arange(300) / FS


def test_reference_rank_and_oracle():
    x = np.sin(2 * np.pi * 1.0 * T) + 0.6 * np.sin(2 * np.pi * 1.8 * T)  # biggest peak 60, second 108 bpm
    f, p = band_spectrum(x, FS)
    s = spectrum_stats(f, p, 1.8)
    assert s["ref_rank"] == 2 and abs(s["oracle_bpm"] - 108) < 1 and s["ref_pct"] > 0.8
    assert spectrum_stats(f, p, 1.0)["ref_rank"] == 1
    assert spectrum_stats(f, p, 2.6)["ref_rank"] > 3  # only side-lobe ripples there


def test_noise_percentile_is_about_half_on_average():
    rng = np.random.default_rng(0)
    pct = [spectrum_stats(*band_spectrum(rng.normal(size=300), FS), 1.5)["ref_pct"] for _ in range(300)]
    assert 0.4 < np.mean(pct) < 0.6
