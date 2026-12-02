"""GREEN+SSA (D48) on synthetic signals only: SSA exactness, known frequencies, nulls, codec-like artefact."""

import numpy as np
import pytest

from facevitals.contracts import RoiId, RoiObservation
from facevitals.evaluation import clip_estimate
from facevitals.rppg.classical.ssa import _select_pairs, rc_dominant_freqs, ssa_components
from facevitals.runtime import FrameRecord, SignalStage, apply_overrides, load_config

CFG = apply_overrides(load_config("configs/deployment/round1_classical_v4.yaml"),
                      ["rppg.methods=['green', 'green_ssa_select', 'green_ssa', 'chrom']",
                       *[f"quality.{k}=null" for k in (load_config("configs/deployment/round1_classical_v4.yaml")
                                                       .get("quality") or {})]])


def test_ssa_components_reconstruct_and_separate():
    t = np.arange(300) / 30
    x = np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 2.4 * t + 0.3)
    rcs = ssa_components(x, n_rc=10)
    assert np.allclose(rcs[:4].sum(0), x, atol=1e-6)  # two sinusoids = two eigentriple pairs
    f = rc_dominant_freqs(rcs[:4], 30, (0.8, 5))
    assert sorted(np.round(f, 1)) == [1.2, 1.2, 2.4, 2.4]
    assert _select_pairs(np.array([1.2, 1.2, 2.4, 2.4, 3.3]), 0.15).tolist() == [True] * 4 + [False]
    assert _select_pairs(np.array([1.0, 3.3]), 0.15).all()  # no pair: keep all


def _run(fs, bpm, amp=1.0, noise=0.3, seed=0, dur=30, harmonic=0.4):
    """Synthetic pulse with a 2nd harmonic (the pair rule relies on it) plus channel noise."""
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(int(dur * fs)):
        t = i / fs
        ph = 2 * np.pi * bpm / 60 * t
        p = amp * (np.sin(ph) + harmonic * np.sin(2 * ph + 0.8))
        rgb = np.array([150 + 0.3 * p, 100 + 0.8 * p, 80 + 0.2 * p]) + noise * rng.standard_normal(3)
        obs = RoiObservation(1, t, i, (RoiId("patch_pooled"),), rgb[None], np.ones((1, 3)), np.array([5000]),
                             np.ones(1), np.array([True]))
        recs.append(FrameRecord(t, i, 1, 0, "locked", obs))
    us = list(SignalStage.from_config(CFG).replay(recs))
    return {m: clip_estimate([u.results[m].value for u in us]) for m in ("green", "green_ssa_select", "green_ssa", "chrom")}


@pytest.mark.parametrize("bpm", [48, 72, 100, 130, 150, 170])
def test_known_frequencies_recovered_at_30_fps(bpm):
    assert abs(_run(30.0, bpm)["green_ssa"] - bpm) < 1.0


@pytest.mark.parametrize("bpm", [48, 72, 100, 130])
def test_known_frequencies_recovered_at_10_fps_below_alias_limit(bpm):
    assert abs(_run(10.0, bpm)["green_ssa"] - bpm) < 1.0


@pytest.mark.xfail(strict=True, reason="D49: at 10 fps the 2nd harmonic of HR > ~142 bpm exceeds the band / "
                                        "Nyquist and aliases; the 2:1 pair rule then selects a wrong pair")
@pytest.mark.parametrize("bpm", [150, 170])
def test_known_limitation_high_hr_at_10_fps(bpm):
    assert abs(_run(10.0, bpm)["green_ssa"] - bpm) < 1.0


def test_nulls_are_not_concentrated_at_150():
    est = np.array([_run(10.0, 72, amp=0.0, seed=s)["green_ssa"] for s in range(12)])
    assert np.mean((est >= 145) & (est <= 155)) <= 0.1
