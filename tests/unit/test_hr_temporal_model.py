"""Experiment 5 helpers (synthetic signals only; not evidence about real HR)."""

import numpy as np

from facevitals.benchmarks.round1 import hr_temporal_model as T


def test_resample_marks_long_gaps_invalid_and_interpolates_short_ones():
    t = np.arange(0, 3, 1 / 30)
    x = np.c_[t, 2 * t, 3 * t]
    v = np.ones(t.size, bool)
    v[30:40] = False  # 0.33 s hole -> invalid
    v[60] = False  # one frame -> bridged
    g, ok = T.resample(t, x, v)
    gt = np.arange(t[0], t[-1] + 1e-9, 1 / 30)
    assert not ok[(gt > 1.02) & (gt < 1.31)].any() and ok[np.argmin(np.abs(gt - 2.0))]
    assert np.allclose(g[ok, 0], gt[ok], atol=1e-9)


def test_normalise_gives_percent_ac_and_mask_without_touching_input():
    t = np.arange(300) / 30
    x = np.c_[100 + np.sin(2 * np.pi * 1.2 * t), 80 + 0 * t, 60 + 0 * t]
    ok = np.ones(300, bool)
    x0 = x.copy()
    z = T.normalise(x, ok)
    assert z.shape == (4, 300) and np.all(z[3] == 1) and np.allclose(x, x0)
    assert 0.8 < np.abs(z[0, 30:-30]).max() < 1.2 and np.abs(z[1]).max() < 1e-9


def test_model_budget_disruption_and_one_tiny_fold(tmp_path, monkeypatch):
    assert T.n_params() < 50_000
    rng = np.random.default_rng(0)
    x = rng.normal(size=(4, 100)).astype(np.float32)
    x[3] = 1
    x[3, :10] = 0
    d = T._disrupt(x, rng)
    assert np.array_equal(np.sort(d[0, 10:]), np.sort(x[0, 10:])) and np.array_equal(d[:, :10], x[:, :10])
    xs = []
    for _ in range(20):
        a = rng.normal(size=(4, 120)).astype(np.float32)
        a[3] = 1
        xs.append(a)
    np.savez(tmp_path / "d.npz", x=T._objects(xs), y=rng.uniform(60, 100, 20), g=np.arange(20) // 2)
    monkeypatch.setattr(T, "MAX_EPOCHS", 2)
    r = T.train_fold({"data": str(tmp_path / "d.npz"), "repeat": 0, "fold": 0, "seed": 0, "train": list(range(15)),
                      "test": list(range(15, 20)), "inner_seed": 1, "shuffle_labels": False, "disrupt": True})
    assert len(r["pred"]) == 5 and len(r["pred_disrupted"]) == 5 and r["weight_decay"] in T.WEIGHT_DECAYS
