"""CHROM / POS mix (D108) with synthetic spectra."""

import numpy as np

from facevitals.benchmarks import mcd_weights as mw
from facevitals.methods.f1_plus.core import GRID, blend


def peak(bpm, height=1.0):
    return height * np.exp(-0.5 * ((GRID - bpm) / 3) ** 2)


def unit(x):
    return x / x.sum()


def test_default_mix_is_unchanged_and_weights_move_the_result():
    s = {"chrom": unit(peak(70) + 0.02), "pos": unit(peak(120) + 0.02)}
    assert np.array_equal(blend(s), blend(s, {"chrom": 0.7, "pos": 0.3}))
    assert GRID[blend(s, {"chrom": 0.8, "pos": 0.2}).argmax()] == 70
    assert GRID[blend(s, {"chrom": 0.2, "pos": 0.8}).argmax()] == 120


def test_hr_of_every_mix_agrees_when_both_methods_agree():
    s = np.tile(np.stack([unit(peak(84) + 0.01)] * 2), (21, 1, 1))
    hr = mw.hr_of(np.arange(21.0), s)
    assert set(hr) == {"0.5/0.5", "0.6/0.4", "0.7/0.3", "0.8/0.2"}
    assert set(hr.values()) == {84.0}
    assert all(np.isnan(v) for v in mw.hr_of(np.zeros(0), np.zeros((0, 2, GRID.size))).values())


def test_choice_counts_low_and_high_heart_rates_equally_and_ties_stay():
    def row(ref, e):
        return {"ref": ref} | {mw.col(w): ref + x for w, x in zip(mw.CHROM, e, strict=True)}

    many_low = [row(70.0, (1, 1, 1, 0))] * 9
    assert mw.choose([*many_low, row(120.0, (1, 1, 1, 9))])[0] == 0.7  # all tied except 0.8, which is bad at high HR
    assert mw.choose([*many_low, row(120.0, (0, 1, 1, 9))])[0] == 0.5


def test_rule_needs_every_condition():
    def val(up, low, hi):
        d = "0.5/0.5 - 0.7/0.3"
        return {"pieces_90up": {d: {"diff": (up, 0, 0)}}, "pieces_below90": {d: {"diff": (low, 0, 0)}}, "pieces": {d: {"diff": (-1, -2, hi)}}}

    ok = mw.rule(val(-0.5, 0.2, -0.1), {"diff": (0.1, 0, 0)}, "0.5/0.5")
    assert all(ok.values())
    assert not mw.rule(val(-0.5, 0.2, 0.1), {"diff": (0.1, 0, 0)}, "0.5/0.5")["clearly_better_overall"]
    assert not mw.rule(val(-0.5, 0.4, -0.1), {"diff": (0.1, 0, 0)}, "0.5/0.5")["below_90_not_worse"]
    assert not mw.rule(val(0.0, 0.2, -0.1), {"diff": (0.4, 0, 0)}, "0.5/0.5")["ubfc_not_worse"]
