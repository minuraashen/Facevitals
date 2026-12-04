"""D78 readout candidates on synthetic signals (S checks)."""

import numpy as np

from facevitals.rppg.classical.readout import (
    CausalTracker,
    bpm_grid,
    geo_fuse,
    grid_spectrum,
    viterbi_offline,
)

FS, BAND = 30.0, (0.7, 3.0)
GRID = bpm_grid(BAND)
T = np.arange(300) / FS
RNG = np.random.default_rng(0)


def _spec(bpm, noise=0.2, seed=None):
    r = np.random.default_rng(seed)
    return grid_spectrum(np.sin(2 * np.pi * bpm / 60 * T) + noise * r.normal(size=T.size), FS, BAND, GRID)


def test_grid_and_spectrum():
    assert GRID[0] == 42.0 and GRID[-1] == 180.0 and np.allclose(np.diff(GRID), 0.5)
    q = _spec(75, seed=1)
    assert np.isclose(q.sum(), 1.0) and abs(GRID[np.argmax(q)] - 75) <= 1.0


def test_steady_pulse_all_candidates():
    tr = CausalTracker(GRID)
    specs = []
    for i in range(20):
        c, p = _spec(75, seed=i), _spec(75, seed=100 + i)
        f = geo_fuse([c, p])
        assert abs(GRID[np.argmax(f)] - 75) <= 1.0  # PS1
        out = tr.update(f)
        specs.append(f)
    assert abs(out - 75) <= 1.0  # PS3
    assert np.all(np.abs(viterbi_offline(GRID, specs) - 75) <= 1.0)


def test_geo_needs_peak_in_both():
    c = _spec(75, seed=2)
    p = _spec(120, seed=3)
    both = geo_fuse([c + _spec(120, seed=4), p + _spec(75, seed=5)])  # 75 and 120 in both, equal-ish
    assert both is not None
    only_c = geo_fuse([c, None])
    assert only_c is c


def test_corrupted_window_does_not_move_tracker():
    """D78 (S): one window where an artefact at 140 bpm dominates (4x the pulse power) on top of the pulse."""
    tr = CausalTracker(GRID)
    specs = [_spec(75, seed=i) for i in range(10)]
    for q in specs:
        tr.update(q)
    x = np.sin(2 * np.pi * 75 / 60 * T) + 2 * np.sin(2 * np.pi * 140 / 60 * T) + 0.2 * RNG.normal(size=T.size)
    bad = grid_spectrum(x, FS, BAND, GRID)
    assert abs(GRID[np.argmax(bad)] - 140) <= 1.0  # the per-window peak is wrong
    assert abs(tr.update(bad) - 75) <= 2.0  # PS2 / PS3 hold
    assert abs(tr.update(_spec(75, seed=50)) - 75) <= 2.0


def test_pulse_free_window_limitation():
    """Documented limitation: a window with no pulse at all moves the causal output for that update only;
    the offline path holds."""
    tr = CausalTracker(GRID)
    specs = [_spec(75, seed=i) for i in range(10)]
    for q in specs:
        tr.update(q)
    bad = np.full_like(GRID, 0.001 / len(GRID))
    bad[np.argmin(np.abs(GRID - 140))] += 0.999
    assert tr.update(bad) == 140.0
    nxt = _spec(75, seed=50)
    assert abs(tr.update(nxt) - 75) <= 2.0
    assert abs(viterbi_offline(GRID, [*specs, bad, nxt])[-2] - 75) <= 2.0


def test_step_change_is_followed():
    tr = CausalTracker(GRID)
    for i in range(10):
        tr.update(_spec(75, seed=i))
    outs = [tr.update(_spec(95, seed=200 + i)) for i in range(10)]
    assert abs(outs[-1] - 95) <= 1.0


def test_reset():
    tr = CausalTracker(GRID)
    tr.update(_spec(75, seed=1))
    tr.reset()
    assert abs(tr.update(_spec(120, seed=2)) - 120) <= 1.0
