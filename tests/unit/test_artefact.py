"""D76 artefact regression on synthetic signals (S checks)."""

import numpy as np

from facevitals.rppg.classical.artefact import (
    N_FEATURES,
    reference_features,
    reference_matrix,
    regress_out,
)
from facevitals.signal.filters import bandpass
from facevitals.signal.spectrum import dominant_frequency

FS, N = 30.0, 300
T = np.arange(N) / FS
BAND = (0.7, 3.0)


def _bpm(x):
    return 60 * dominant_frequency(bandpass(x, FS, BAND, order=2), FS, BAND)


def test_artefact_in_reference_is_removed():
    rng = np.random.default_rng(0)
    pulse = np.sin(2 * np.pi * 1.2 * T)  # 72 bpm
    art = 3 * np.sin(2 * np.pi * 2.0 * T + 0.3)  # 120 bpm, dominant
    s = pulse + art + 0.05 * rng.normal(size=N)
    assert abs(_bpm(s) - 120) < 2
    clean = regress_out(s, art[:, None] + 0.05 * rng.normal(size=(N, 1)))
    assert abs(_bpm(clean) - 72) < 2


def test_unrelated_references_leave_hr():
    rng = np.random.default_rng(1)
    s = np.sin(2 * np.pi * 1.5 * T) + 0.1 * rng.normal(size=N)
    M = rng.normal(size=(N, 10))
    assert abs(_bpm(regress_out(s, M)) - _bpm(s)) < 1


def test_ridge_limits_pulse_absorption():
    rng = np.random.default_rng(2)
    pulse = np.sin(2 * np.pi * 1.2 * T)
    M = (0.3 * pulse + rng.normal(size=N))[:, None]
    out_ridge, out_ols = regress_out(pulse, M, 0.05), regress_out(pulse, M, 0.0)
    assert np.var(out_ridge) > np.var(out_ols)  # ridge keeps more of the pulse
    assert np.var(out_ridge) > 0.5 * np.var(pulse)


def test_empty_references_are_identity():
    s = np.sin(T)
    assert regress_out(s, None) is s
    assert np.array_equal(regress_out(s, np.zeros((N, 0))), s)


def test_reference_features_geometry():
    img = np.zeros((480, 640, 3), np.uint8)
    img[:, :216] = (10, 20, 30)
    img[:, 430:] = (40, 50, 60)
    from facevitals.roi.full_skin import FACE_OVAL

    pts = np.full((478, 2), 320.0)
    th = np.linspace(0, 2 * np.pi, len(FACE_OVAL), endpoint=False)
    pts[list(FACE_OVAL)] = np.column_stack([320 + 100 * np.cos(th), 240 + 130 * np.sin(th)])
    pts[33], pts[263] = (280, 220), (360, 220)
    f = reference_features(img, pts)
    assert f.shape == (N_FEATURES,)
    assert np.allclose(f[0:3], (10, 20, 30)) and np.allclose(f[3:6], (40, 50, 60))
    assert np.isclose(f[11], 80.0) and np.isclose(f[12], 0.0)
    assert np.all(np.isnan(reference_features(img, None)))


def test_reference_matrix_drops_incomplete_columns():
    rng = np.random.default_rng(3)
    refs = np.column_stack([100 + rng.normal(size=(N, 9)), rng.normal(size=(N, 4))])
    assert reference_matrix(refs, FS).shape == (N, 10)
    refs[5, 0] = np.nan  # bg_l incomplete -> its 2 columns dropped
    assert reference_matrix(refs, FS).shape == (N, 8)
    assert reference_matrix(refs, FS, groups=("motion",)).shape == (N, 4)
