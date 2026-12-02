"""Known-frequency synthetic checks of the V4 signal path at the C5 rate (10 fps; D41).

Synthetic signals only (no clinical meaning): the processing path must recover a pulse at
10 fps exactly as at 30 fps, and noise alone must not be pulled to fs/4 (150 bpm at 10 fps).
"""

import numpy as np
import pytest

from facevitals.contracts import RoiId, RoiObservation
from facevitals.evaluation import clip_estimate
from facevitals.runtime import FrameRecord, SignalStage, load_config

CFG = load_config("configs/deployment/round1_classical_v4.yaml")


def _run(fs, bpm, amp=1.0, noise=0.0, seed=0, dur=30):
    rng = np.random.default_rng(seed)
    recs = []
    for i in range(int(dur * fs)):
        t = i / fs
        p = amp * np.sin(2 * np.pi * bpm / 60 * t)
        rgb = np.array([150 + 0.3 * p, 100 + 0.8 * p, 80 + 0.2 * p]) + noise * rng.standard_normal(3)
        obs = RoiObservation(1, t, i, (RoiId("patch_pooled"),), rgb[None], np.ones((1, 3)), np.array([5000]),
                             np.ones(1), np.array([True]))
        recs.append(FrameRecord(t, i, 1, 0, "locked", obs))
    us = list(SignalStage.from_config(CFG).replay(recs))
    return {m: clip_estimate([u.results[m].value for u in us]) for m in ("green", "pos", "chrom")}


@pytest.mark.parametrize("bpm", [48, 72, 100, 130, 170])
def test_known_frequency_recovered_at_10_fps(bpm):
    for m, v in _run(10.0, bpm, noise=0.3).items():
        assert abs(v - bpm) < 1.0, m


def test_noise_alone_is_not_pulled_to_quarter_sampling_rate():
    est = np.array([list(_run(10.0, 72, amp=0.0, noise=0.3, seed=s).values()) for s in range(15)])
    assert np.mean((est >= 145) & (est <= 155)) < 0.1
