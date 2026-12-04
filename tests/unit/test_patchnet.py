"""D82 checks for PatchNet: synthetic learning (S), no label input / disjoint folds (L), data handling."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from facevitals.rppg.classical.chrom import chrom
from facevitals.rppg.neural import patchnet as pn
from facevitals.signal.filters import bandpass
from facevitals.signal.spectrum import dominant_frequency

PULSE = np.array([0.33, 0.77, 0.53])  # skin pulse colour direction
NOISE = np.array([0.9, -0.4, 0.2])  # a colour artefact CHROM does not cancel


def _synth_segment(rng, hr, n=40 * 30):
    t = np.arange(n) / pn.FS
    pulse_rois = rng.choice(pn.N_ROI - 1, 6, replace=False)
    fn = rng.uniform(0.9, 2.6)
    common = np.sin(2 * np.pi * fn * t + rng.uniform(0, 6))
    x = np.ones((n, pn.N_ROI, 3)) * np.array([150.0, 110.0, 90.0])
    for k in range(pn.N_ROI):
        x[:, k] *= 1 + 0.006 * common[:, None] * NOISE
    for k in pulse_rois:
        x[:, k] *= 1 + 0.004 * rng.uniform(0.5, 1.5) * np.sin(2 * np.pi * hr / 60 * t)[:, None] * PULSE
    x[:, pn.F1] = x[:, :-1].mean(1)
    x *= 1 + 0.0005 * rng.normal(size=x.shape)
    return pn.Segment(0.0, x, np.ones((n, pn.N_ROI), bool))


def _chrom_bpm(seg, start):
    m = seg.x[start:start + pn.WIN, pn.F1]
    w = bandpass(chrom(m, pn.FS), pn.FS, (0.7, 3.0), order=2)
    return 60 * dominant_frequency(w, pn.FS, (0.7, 3.0))


def _model_bpm(model, seg, start):
    x, mk = pn.crop(seg, start, pn.WIN)
    w = bandpass(pn.predict(model, pn.window_input(x, mk)[None])[0], pn.FS, (0.7, 3.0), order=2)
    return 60 * dominant_frequency(w, pn.FS, (0.7, 3.0))


def test_synthetic_model_beats_chrom_on_mean():
    rng = np.random.default_rng(0)
    clips = [([_synth_segment(rng, hr)], hr) for hr in rng.uniform(55, 140, 60)]
    model = pn.train(clips, pn.TrainConfig(epochs=12, crops_per_clip=8, device="cpu"))
    test = [(_synth_segment(rng, hr), hr) for hr in rng.uniform(55, 140, 20)]
    e_model = np.mean([abs(_model_bpm(model, s, 300) - hr) for s, hr in test])
    e_chrom = np.mean([abs(_chrom_bpm(s, 300) - hr) for s, hr in test])
    assert e_model < e_chrom, (e_model, e_chrom)


def test_label_is_not_an_input():
    rng = np.random.default_rng(1)
    seg = _synth_segment(rng, 80.0)
    a, ya = pn.sample_crops([([seg], 80.0)], 4, (1.0, 1.0), np.random.default_rng(5))
    b, yb = pn.sample_crops([([seg], 120.0)], 4, (1.0, 1.0), np.random.default_rng(5))
    assert np.array_equal(a, b) and not np.array_equal(ya, yb)
    assert a.shape[1:] == (pn.IN_CH, pn.WIN)


def test_window_input_masks_and_normalises():
    x = np.ones((pn.WIN, pn.N_ROI, 3)) * 100.0
    x[:, 0, 1] *= 1 + 0.01 * np.sin(np.arange(pn.WIN))
    mk = np.ones((pn.WIN, pn.N_ROI), bool)
    mk[:, 3] = False
    z = pn.window_input(x, mk)
    assert z.shape == (pn.IN_CH, pn.WIN)
    assert np.allclose(z[3 * 3:3 * 3 + 3], 0) and np.all(z[66 + 3] == 0) and np.all(z[66] == 1)
    assert abs(z[1].mean()) < 1e-3 and z[1].std() > 0.005


def test_stretch_crop_and_f1_starts():
    seg = pn.Segment(0.0, np.arange(1000)[:, None, None] * np.ones((1, pn.N_ROI, 3)), np.ones((1000, pn.N_ROI), bool))
    x, _ = pn.crop(seg, 10, 600)
    assert x.shape[0] == pn.WIN and np.isclose(x[0, 0, 0], 10) and np.isclose(x[-1, 0, 0], 609)
    seg.mask[500, pn.F1] = False
    st = pn.f1_valid_starts(seg, 300)
    assert 200 in st and 201 not in st and 500 not in st and 501 in st
