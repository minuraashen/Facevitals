import numpy as np
import pytest
from scipy import signal

from dsp.pos import pos_offline, POSStream
from dsp.chrom import chrom_offline, CHROMStream, green_offline
from dsp.nlms import NLMS, nlms_cancel, reference_pulse_leakage
from dsp.spectral_fusion import (normalized_spectrum, spectral_entropy, peak_concentration,
                                 harmonic_consistency, motion_contamination, region_agreement,
                                 neural_classical_agreement, quality_score, fuse_spectra)
from dsp.bayesian_tracker import BayesianHarmonicTracker
from dsp.classical import ClassicalBranch, ClassicalConfig, textbook_baselines

FS = 20.0
GRID = np.arange(40.0, 180.0 + 1e-9, 0.5)


def synth_rgb(T=600, bpm=72.0, fs=FS, seed=0, amp=0.01):
    rng = np.random.default_rng(seed)
    t = np.arange(T) / fs
    pulse = np.sin(2 * np.pi * bpm / 60 * t)
    base = np.array([180.0, 120.0, 100.0])
    mod = np.array([0.4, 1.0, 0.5])               # blood-volume pulse signature (relative)
    rgb = base * (1 + amp * pulse[:, None] * mod) + rng.normal(0, 0.05, (T, 3))
    return t, rgb, pulse


def peak_bpm(x, fs=FS):
    return GRID[np.argmax(normalized_spectrum(x, fs, GRID))]


def bandpass_causal(x, fs=FS):
    sos = signal.butter(3, [0.7, 3.0], "band", fs=fs, output="sos")
    return signal.sosfilt(sos, x)


# ------------------------------------------------------------------ projections
def test_green_pos_chrom_recover_72():
    t, rgb, _ = synth_rgb()
    for name, x in [("green", green_offline(rgb, FS)), ("pos", pos_offline(rgb, FS)),
                    ("chrom", chrom_offline(rgb, FS)),
                    ("pos_causal", pos_offline(rgb, FS, causal=True)),
                    ("chrom_causal", chrom_offline(rgb, FS, causal=True))]:
        assert abs(peak_bpm(bandpass_causal(x)[100:]) - 72) <= 2, name


def test_streams_match_offline_causal():
    _, rgb, _ = synth_rgb(T=200)
    for S, off in [(POSStream, pos_offline), (CHROMStream, chrom_offline)]:
        s = S(FS)
        y = np.array([s.push(x) for x in rgb])
        np.testing.assert_allclose(y, off(rgb, FS, causal=True), atol=1e-10)
        s.reset()
        assert abs(s.push(rgb[0])) == 0.0


def test_causality_future_changes_do_not_alter_past():
    _, rgb, _ = synth_rgb(T=300)
    k = 150
    rgb2 = rgb.copy()
    rgb2[k:] += np.random.default_rng(1).normal(0, 5, rgb2[k:].shape)
    for S in (POSStream, CHROMStream):
        a, b = S(FS), S(FS)
        ya = np.array([a.push(x) for x in rgb])
        yb = np.array([b.push(x) for x in rgb2])
        np.testing.assert_array_equal(ya[:k], yb[:k])
        assert not np.allclose(ya[k:], yb[k:])
    for fn in (lambda r: pos_offline(r, FS, causal=True), lambda r: chrom_offline(r, FS, causal=True)):
        np.testing.assert_array_equal(fn(rgb)[:k], fn(rgb2)[:k])
    ya, yb = bandpass_causal(rgb[:, 1]), bandpass_causal(rgb2[:, 1])
    np.testing.assert_array_equal(ya[:k], yb[:k])
    br = ClassicalBranch()
    np.testing.assert_array_equal(br.bandpass(rgb[:, 1], FS, True)[:k], br.bandpass(rgb2[:, 1], FS, True)[:k])


# ------------------------------------------------------------------ NLMS
def _nlms_scene(seed=0, T=1600, f=1.2):
    rng = np.random.default_rng(seed)
    t = np.arange(T) / FS
    mot = signal.lfilter(*signal.butter(2, 2.5, fs=FS), rng.normal(0, 1, (T, 2)), axis=0)
    mot /= mot.std(0)
    art = signal.lfilter([0.8, 0.4, -0.3], [1], mot[:, 0]) * 2.0 + signal.lfilter([0.0, 0.5, 0.3], [1], mot[:, 1])
    pulse = np.sin(2 * np.pi * f * t)
    return t, pulse, art, mot


def test_nlms_cancels_artefact_preserves_pulse():
    t, pulse, art, mot = _nlms_scene()
    e = nlms_cancel(pulse + art, mot, order=4, eta=0.1)
    s = slice(800, None)
    resid = e[s] - pulse[s]
    assert np.var(resid) < 0.1 * np.var(art[s])                       # >10 dB artefact reduction
    c = np.exp(-2j * np.pi * 1.2 * t[s])
    amp = lambda x: 2 * np.abs((x * c).mean())
    assert amp(e[s]) > 0.9 * amp(pulse[s])
    # gate: with gate=0 nothing adapts, output = input
    f = NLMS(4, 2)
    out = [f.step(1.0, mot[i], gate=0.0) for i in range(50)]
    assert np.allclose(out, 1.0)


def test_reference_pulse_leakage_flags_pulse():
    t, pulse, art, mot = _nlms_scene()
    clean = reference_pulse_leakage(mot, FS, pulse=pulse)
    dirty = reference_pulse_leakage(np.c_[mot, pulse + 0.1 * mot[:, 0]], FS, pulse=pulse)
    assert dirty["max_coherence"] > 0.9 > clean["max_coherence"]
    assert dirty["max_peak_to_median"] > 3 * clean["max_peak_to_median"]


# ------------------------------------------------------------------ spectral fusion
def _peak_spec(f, w=2.0, floor=0.0):
    p = np.exp(-0.5 * ((GRID - f) / w) ** 2) + floor
    return p / p.sum()


def test_fusion_weights_and_limits():
    Pn, Pc = _peak_spec(70), _peak_spec(90)
    P, w = fuse_spectra(Pn, Pc, 0.5, 0.5)
    assert w == pytest.approx(0.5) and P.sum() == pytest.approx(1.0)
    _, w = fuse_spectra(Pn, Pc, 1.0, 0.0, beta=50)
    assert w > 0.999
    _, w = fuse_spectra(Pn, Pc, 0.0, 1.0, beta=50)
    assert w < 0.001
    Pb, wb = fuse_spectra(np.stack([Pn] * 3), np.stack([Pc] * 3), [0.9, 0.5, 0.1], np.full(3, 0.5), beta=4)
    assert Pb.shape == (3, len(GRID)) and np.allclose(Pb.sum(1), 1) and np.all(np.diff(wb) < 0)
    w_exp = np.exp(4 * 0.9) / (np.exp(4 * 0.9) + np.exp(4 * 0.5))
    assert wb[0] == pytest.approx(w_exp)


def test_spectrum_and_features():
    t = np.arange(200) / FS
    P = normalized_spectrum(np.sin(2 * np.pi * 1.2 * t), FS, GRID)
    assert P.sum() == pytest.approx(1.0) and abs(GRID[P.argmax()] - 72) <= 1
    assert np.allclose(P, normalized_spectrum(np.sin(2 * np.pi * 1.2 * t), FS, GRID, "fft"), atol=0.02)
    flat = np.ones(len(GRID)) / len(GRID)
    assert spectral_entropy(flat) == pytest.approx(1.0) and spectral_entropy(P) < 0.8
    assert peak_concentration(P, 6, GRID) > 0.8 > peak_concentration(flat, 6, GRID) + 0.5
    assert harmonic_consistency(_peak_spec(70) + 0.3 * _peak_spec(140), GRID) > \
        harmonic_consistency(_peak_spec(70), GRID)
    assert neural_classical_agreement(P, P) == pytest.approx(1.0)
    assert neural_classical_agreement(_peak_spec(60), _peak_spec(120)) < 0.01
    assert region_agreement([_peak_spec(70), _peak_spec(72), _peak_spec(71), _peak_spec(120)], GRID) == 0.75
    still = np.c_[np.full(50, 100.0), np.full(50, 100.0), np.full(50, 60.0), np.zeros(50)]
    moving = still + np.random.default_rng(0).normal(0, 3, still.shape)
    assert motion_contamination(still, FS) == 0 < motion_contamination(moving, FS) <= 1
    good = dict(concentration=0.9, entropy=0.1, harmonic=0.8, motion=0.0, agreement=1.0, coverage=1.0)
    bad = dict(concentration=0.0, entropy=0.95, harmonic=0.0, motion=0.9, agreement=0.0, coverage=0.3)
    qg, qb = quality_score(good), quality_score(bad)
    assert 0.9 < qg < 1 and 0 < qb < 0.1
    assert quality_score(bad, {"concentration": 10.0}) < qb


# ------------------------------------------------------------------ tracker
def _noisy_peak(f, rng, w=2.0):
    p = _peak_spec(f, w) + 0.1 * rng.random(len(GRID)) / len(GRID)
    return p / p.sum()


def test_tracker_ramp_small_lag():
    rng = np.random.default_rng(0)
    true = np.linspace(70, 100, 60)
    sp = np.stack([_noisy_peak(f, rng) for f in true])
    hr, conf = BayesianHarmonicTracker().run(sp, np.ones(60))
    assert np.abs(hr[10:] - true[10:]).max() < 3.0 and conf[-1] > 0.5


def test_tracker_recovers_after_corruption():
    rng = np.random.default_rng(1)
    sp = [_noisy_peak(80, rng) for _ in range(20)]
    sp += [rng.random(len(GRID)) for _ in range(10)]
    sp += [_noisy_peak(95, rng) for _ in range(20)]
    sp = np.stack(sp)
    q = np.r_[np.ones(20), np.full(10, 0.05), np.ones(20)]
    hr, conf = BayesianHarmonicTracker().run(sp, q)
    assert abs(hr[19] - 80) < 1.5 and abs(hr[-1] - 95) < 1.5
    assert conf[29] < 0.5 * conf[19]                      # confidence decays during the dropout
    # random spectra at full quality: still re-locks
    hr2, _ = BayesianHarmonicTracker().run(sp, np.ones(50))
    assert abs(hr2[-1] - 95) < 1.5


def test_tracker_octave_error():
    # cold start: 2nd harmonic (130) stronger than the fundamental (65) -> pick 65
    P = 0.7 * _peak_spec(65) + 1.0 * _peak_spec(130)
    hr, _ = BayesianHarmonicTracker().update(P / P.sum())
    assert abs(hr - 65) < 1.5
    # stronger subharmonic (60) than its harmonic candidate (120) -> not the harmonic
    P = 1.0 * _peak_spec(60) + 0.6 * _peak_spec(120)
    hr, _ = BayesianHarmonicTracker().update(P / P.sum())
    assert abs(hr - 60) < 1.5


# ------------------------------------------------------------------ classical branch
def _cache(T_s=60, bpm=72.0, fs=30.0, seed=0, nan_gap=True):
    rng = np.random.default_rng(seed)
    t = np.arange(int(T_s * fs)) / fs
    n = len(t)
    pulse = np.sin(2 * np.pi * bpm / 60 * t)
    rgb = np.zeros((n, 8, 3))
    base = np.array([180.0, 120.0, 100.0])
    mod = np.array([0.4, 1.0, 0.5])
    for r in range(5):
        rgb[:, r] = base * (1 + 0.01 * pulse[:, None] * mod) + rng.normal(0, 0.1, (n, 3))
    for r in (5, 6, 7):
        rgb[:, r] = np.array([90.0, 90, 90]) * (1 + 0.01 * np.sin(2 * np.pi * 0.3 * t)[:, None]) + rng.normal(0, 0.1, (n, 3))
    motion = np.c_[300 + rng.normal(0, 0.2, n).cumsum() * 0.1, 200 + np.zeros(n), np.full(n, 60.0), np.zeros(n)]
    if nan_gap:
        rgb[300:310] = np.nan
    return {"t": t, "rgb": rgb, "cnt": np.full((n, 8), 500.0), "motion": motion}


def test_classical_branch_end_to_end():
    c = _cache()
    for causal in (True, False):
        out = ClassicalBranch().process(c, win_s=10, hop_s=1, fs=20, causal=causal)
        K = len(out["t"])
        assert K > 30 and out["spectra"].shape == (K, len(GRID))
        assert np.allclose(out["spectra"].sum(1), 1, atol=1e-6)
        assert np.all((out["quality"] >= 0) & (out["quality"] <= 1))
        assert abs(out["clip_hr"] - 72) <= 2, causal
        assert set(out["region_spectra"]) == {f"pos:{r}" for r in ("skin", "lfh", "ufh", "rmal", "lmal")}
    base = textbook_baselines(c)
    assert set(base) == {"A0_green", "A1_pos", "A2_chrom", "A3_pos_nlms"}
    for k, v in base.items():
        assert abs(v - 72) <= 2, k
    both = ClassicalBranch(ClassicalConfig(methods=("pos", "chrom"))).process(c)
    assert len(both["region_spectra"]) == 10 and abs(both["clip_hr"] - 72) <= 2
