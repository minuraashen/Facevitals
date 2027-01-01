"""Checker of F1+ (D112): its stored numbers, and its decisions on synthetic colour signals."""

import hashlib
from dataclasses import replace

import numpy as np
import pytest
from test_f1_plus import records

from facevitals.methods.f1_plus.checker import FILE, Checker
from facevitals.methods.f1_plus.core import GRID, F1Plus, estimate_f1_plus


def without_pulse(seed, seconds=30.0):
    """A steady face colour with camera noise only."""
    rng = np.random.default_rng(seed)
    return [replace(r, obs=replace(r.obs, mean_rgb=np.array([[150.0, 110.0, 90.0]]) + rng.normal(0, 0.5, (1, 3))))
            for r in records(72, seconds)]


def run(recs):
    f = F1Plus()
    for r in recs:
        f.push(r)
    r = f.result()
    return f, r, Checker()(r.t, np.array(f.pairs), r.hr)


def test_stored_numbers_are_the_recorded_ones():
    assert hashlib.sha256(FILE.read_bytes()).hexdigest() == "c7333cf9815d8fa538fce72af56a7aaccb14072c97b81b46e53e6d823d1d13e3"
    c = Checker()
    assert [w.shape for w, _ in c.layers] == [(34, 32), (32, 16), (16, 1)]
    assert sum(w.size + b.size for w, b in c.layers) == 1665
    assert c.near == 5 and c.min_sure == pytest.approx(0.258, abs=0.001)


@pytest.mark.parametrize("bpm", [50, 72, 110, 150])
def test_clear_pulse_is_shown_and_the_number_is_that_of_f1_plus(bpm):
    recs = records(bpm)
    f, r, c = run(recs)
    assert c.ok and c.hr == pytest.approx(bpm, abs=2) and c.sure > 0.5
    assert r.hr == estimate_f1_plus(recs).hr == pytest.approx(bpm, abs=1.5)
    assert np.array(f.pairs).shape == (len(r.t), 2, GRID.size)
    assert np.array(f.pairs).sum(-1) == pytest.approx(1)


def test_other_heart_rate_is_refused_even_when_the_network_is_sure():
    f, r, _ = run(records(72))
    pairs, check = np.array(f.pairs), Checker()
    assert check(r.t, pairs, r.hr + 4).ok and not check(r.t, pairs, r.hr + 8).ok and not check(r.t, pairs, r.hr / 2).ok


def test_most_recordings_without_a_pulse_are_refused():
    """Not all: about 1 in 10 of them still gets a number (300 recordings, D112). F1+ alone shows one for every recording."""
    got = [run(without_pulse(s)) for s in range(12)]
    assert all(r.hr is not None for _, r, _ in got)
    assert sum(c.ok for *_, c in got) <= 3 and max(c.sure for *_, c in got) < 0.5
