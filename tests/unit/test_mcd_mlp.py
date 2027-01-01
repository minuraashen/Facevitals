"""The small MLP of F1+ (D110, D111) on synthetic spectra and colours."""

from itertools import pairwise

import numpy as np
import pytest

from facevitals.benchmarks import mcd_mlp as mm
from facevitals.benchmarks import mcd_weights as mw
from facevitals.contracts import RoiId, RoiObservation
from facevitals.methods.f1_plus import mlp
from facevitals.methods.f1_plus.core import GRID
from facevitals.runtime.pipeline import FrameRecord


def spectrum(*peaks):
    s = sum(h * np.exp(-0.5 * ((GRID - b) / 3) ** 2) for b, h in peaks) + 1e-4
    return s / s.sum()


def random_layers(n_in, rng):
    sizes = [n_in, 32, 16, 1]
    return [(rng.normal(0, 0.3, (a, b)), rng.normal(0, 0.3, b)) for a, b in pairwise(sizes)]


def at(bpm):
    return int(np.flatnonzero(bpm == GRID)[0])


def test_inputs_are_taken_at_the_right_places():
    s = np.stack([spectrum((70, 1.0)), spectrum((140, 1.0))])[None]  # CHROM peak at 70, POS peak at 140
    x = mlp.inputs(s, bpm=True)
    assert x.shape == (1, GRID.size, 35)
    n, here = mlp.INDEX.shape[1], mlp.OFFSETS.index(0)
    half, double = n - 2, n - 1
    assert x[0, at(70.0), here] == pytest.approx(1)  # highest point of CHROM
    assert x[0, at(140.0), n + here] == pytest.approx(1)  # highest point of POS
    assert x[0, at(140.0), half] == pytest.approx(1)  # CHROM has its peak at half of 140
    assert x[0, at(70.0), n + double] == pytest.approx(1)  # POS has its peak at double of 70
    assert x[0, at(66.0), mlp.OFFSETS.index(4)] == pytest.approx(1)
    low = mlp.wide(s)[0, 0, -1]
    assert x[0, at(180.0), double] == low and x[0, at(42.0), half] == low  # outside 42-180 bpm: no power
    assert x[0, at(100.0), -1] == 0 and mlp.inputs(s, bpm=False).shape[-1] == 34


@pytest.mark.parametrize("bpm", [False, True])
def test_numpy_result_equals_pytorch(bpm):
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(3)
    s = rng.dirichlet(np.full(GRID.size, 0.3), (7, 2))
    layers = random_layers(34 + bpm, rng)
    x = torch.from_numpy(mlp.wide(s))[:, :, torch.from_numpy(mlp.INDEX)].movedim(1, 2).flatten(2)  # as in training
    if bpm:
        x = torch.cat([x, torch.tensor((GRID - 100) / 40)[None, :, None].expand(7, -1, 1)], -1)
    for k, (w, b) in enumerate(layers):
        x = x @ torch.from_numpy(w) + torch.from_numpy(b)
        x = torch.relu(x) if k < 2 else x
    p = mlp.posterior(s, layers)
    assert np.allclose(p, torch.softmax(x[..., 0], 1).numpy(), atol=1e-12)
    assert np.allclose(p.sum(1), 1)


def test_copies_change_the_heart_rate_with_the_speed():
    t = np.arange(0, 24, 1 / 30)
    b = np.sin(2 * np.pi * 75 / 60 * t)
    rgb = np.column_stack([170 + 0.3 * b, 120 + 1.2 * b, 100 + 0.4 * b]) + np.random.default_rng(0).normal(0, 0.05, (t.size, 3))
    rec = [FrameRecord(float(x), i, 1, 1, "locked", RoiObservation(1, float(x), i, (RoiId.FULL_SKIN,), c[None], np.ones((1, 3)),
                                                                     np.array([5000]), np.ones(1), np.ones(1, bool), 0.0))
           for i, (x, c) in enumerate(zip(t, rgb, strict=True))]
    for speed in (0.8, 1.0, 1.2, 1.4, 1.5):
        w, s = mw.pair_spectra(mm.faster(rec, speed))
        assert len(w) == int(24 / speed - 1 / 30) - 9
        assert mw.hr_of(w, s, (0.7,))["0.7/0.3"] == pytest.approx(75 * speed, abs=1)


def test_every_person_and_both_heart_rate_ranges_count_the_same():
    person = np.array([1] * 90 + [2] * 10 + [1] * 5)
    ref = np.array([70.0] * 100 + [110.0] * 5)
    w = mm.shares(person, ref)
    assert w.sum() == pytest.approx(1) and w[ref >= 90].sum() == pytest.approx(0.5)
    assert w[:90].sum() == pytest.approx(w[90:100].sum()) == pytest.approx(0.25)


@pytest.mark.parametrize("seed", range(5))
def test_shuffled_answers_always_come_from_another_person(seed):
    names = np.array([f"{p}_FullHDwebcam_{s}" for p in (11, 12, 13) for s in ("before", "after")])
    clip = np.tile(np.repeat(np.arange(6), 4), 3)
    z = {"clips": names, "clip": clip, "speed": np.repeat(mm.FAST, 24), "ref": 60.0 + 10 * clip}
    got = mm.shuffle_answers(z, seed)
    source = ((got - 60) / 10).astype(int)
    assert sorted(set(source)) == list(range(6))  # every video's answers are used
    assert all(names[a].split("_")[0] != names[b].split("_")[0] for a, b in zip(source, clip, strict=True))


def test_every_heart_rate_range_counts_the_same():
    ref = np.array([50.0] * 40 + [80.0] * 400 + [150.0] * 4)
    w = mm.shares(np.arange(ref.size) % 4, ref, mm.VERSIONS["B"].edges)
    assert [w[ref == r].sum() for r in (50, 80, 150)] == pytest.approx([1 / 3] * 3)


def test_finger_pulse_answers_follow_the_speed(monkeypatch):
    t = np.arange(0, 60, 0.01)
    monkeypatch.setattr(mm, "stamps", lambda path: (np.sin(2 * np.pi * 75 / 60 * t), t) if "ppg" in str(path) else (None, np.zeros(1)))
    for speed in (0.8, 1.0, 1.2, 1.4, 1.5):  # 0.8: only 8 s of finger signal belong to a 10 s window
        got = mm.answers("1_FullHDwebcam_before", np.array([5.0, 12.0, 30.0, 90.0]), speed)
        assert np.isnan(got[[0, 3]]).all()  # before the start and after the end of the finger signal
        assert got[1:3] == pytest.approx(75 * speed, abs=1)


def test_spectra_come_back_unchanged():
    s = np.random.default_rng(5).dirichlet(np.full(GRID.size, 0.3), (6, 2))
    assert np.allclose(mm.spectra(mlp.wide(s).astype(np.float32)), s, atol=1e-6)


def test_lost_readings_are_counted_per_range():
    rows = [{"speed": 1.5, "ref": 130.0, "F1+": 131.0, "A|0": 90.0 if i < 6 else 130.0, "A|1": 130.0, "A|2": 130.0} for i in range(60)]
    rows += [{"speed": 1.5, "ref": 130.0, "F1+": 60.0, "A|0": 130.0, "A|1": 130.0, "A|2": 130.0}] * 20  # F1+ wrong: nothing to lose
    rows += [{"speed": 1.0, "ref": 130.0, "F1+": 130.0, "A|0": 60.0, "A|1": 60.0, "A|2": 60.0}] * 49  # too few to judge
    got = mm.readings_lost(rows, "A")
    assert list(got) == ["sped-up 120-140"] and got["sped-up 120-140"]["lost_pct"] == pytest.approx(100 * 6 / 180)


def test_refusing_counts_what_is_lost():
    d = [{"kind": "30s", "ref": 70.0, "mlp": 70.0, "sure": 0.9}] * 8 + [{"kind": "30s", "ref": 70.0, "mlp": 99.0, "sure": 0.1},
                                                                       {"kind": "30s", "ref": 70.0, "mlp": 71.0, "sure": 0.2}]
    r = mm.refuse_least_sure(d, 0.5)
    assert r["refused_pct"] == 20 and r["wrong10_pct_all"] == 10 and r["wrong10_pct_shown"] == 0
    assert r["right_but_refused_pct"] == pytest.approx(100 / 9)
