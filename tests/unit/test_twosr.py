"""2SR (D54) on synthetic pixel clusters only (no real data): known frequencies and nulls."""

import numpy as np
import pytest

from facevitals.roi.extract import mask_moments
from facevitals.rppg.classical.twosr import twosr, twosr_waveform
from facevitals.signal.spectrum import dominant_frequency

SKIN = np.array([180.0, 120.0, 100.0])
PBV = np.array([0.33, 0.77, 0.53])  # relative pulsatile strength per channel (illustrative)
DELTA = np.array([0.6, -0.2, -0.4])  # skin-tone variation direction across pixels


def corr_series(bpm, fs, dur=20.0, amp=0.01, n_px=1500, noise=2.0, seed=0, harmonic=0.3):
    """T x 3 x 3 correlation matrices of a simulated skin-pixel cluster."""
    rng = np.random.default_rng(seed)
    shade = rng.uniform(0.6, 1.0, n_px)
    tone = rng.normal(0, 15, n_px)
    base = shade[:, None] * (SKIN + tone[:, None] * DELTA)
    out = []
    for i in range(int(dur * fs)):
        ph = 2 * np.pi * bpm / 60 * i / fs
        p = np.sin(ph) + harmonic * np.sin(2 * ph + 0.8)
        v = base * (1 + amp * p * PBV) + rng.normal(0, noise, base.shape)
        out.append(v.T @ v / n_px)
    return np.array(out)


def bpm_of(corr, fs):
    t = np.arange(corr.shape[0]) / fs
    wave, f, why = twosr_waveform(t, np.ones(t.size, bool), corr, fs, detrend="smoothness_priors")
    assert wave is not None, why
    return 60 * dominant_frequency(wave, f)


@pytest.mark.parametrize("fs", [10.0, 30.0])
@pytest.mark.parametrize("bpm", [48, 72, 100, 130, 150, 170])
def test_known_frequencies(fs, bpm):
    assert abs(bpm_of(corr_series(bpm, fs), fs) - bpm) < 1.0


def test_nulls_not_concentrated_at_150():
    est = np.array([bpm_of(corr_series(72, 10.0, amp=0.0, seed=s), 10.0) for s in range(10)])
    assert np.mean((est >= 145) & (est <= 155)) <= 0.1


def test_degenerate_input_gives_zeros():
    c = np.tile(np.eye(3), (50, 1, 1))
    c[:, 2, 2] = 0.0  # rank deficient
    assert np.all(twosr(c, 10.0) == 0)
    with pytest.raises(ValueError):
        twosr(np.zeros((10, 3)), 10.0)


def test_mask_moments_match_pixels_and_clipping():
    rng = np.random.default_rng(1)
    img = rng.integers(10, 240, (40, 50, 3), dtype=np.uint8)
    img[5, 5] = (255, 100, 100)  # clipped: excluded
    mask = np.zeros((20, 20), np.uint8)
    mask[:, :] = 255
    n, mean, c = mask_moments(img, mask, 0, 0)
    v = img[:20, :20].reshape(-1, 3).astype(float)
    v = v[(v.min(1) > 5) & (v.max(1) < 250)]
    assert n == len(v) == 399 and np.allclose(mean, v.mean(0)) and np.allclose(c, v.T @ v / n)
    assert mask_moments(img, mask, 100, 100)[0] == 0  # outside the frame
