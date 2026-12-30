"""MCD-rPPG pilot: file parsing and the finger-PPG reference. Synthetic data only."""

import numpy as np
import pytest

from facevitals.benchmarks.mcd_pilot import ppg_ref, stamps


def test_stamps_reads_values_and_times(tmp_path):
    f = tmp_path / "x.PW"
    f.write_text("124   2023-11-29 12:43:25.500000\n\n126   2023-11-29 12:43:26.750000\n")
    v, t = stamps(f)
    assert v.tolist() == [124, 126] and t[1] - t[0] == pytest.approx(1.25)


@pytest.mark.parametrize("bpm", [60, 95, 130])
def test_ppg_reference_recovers_rate(bpm):
    t = np.arange(0, 40, 0.01)
    assert ppg_ref(t, 100 + 20 * np.sin(2 * np.pi * bpm / 60 * t), 5, 35) == pytest.approx((bpm, bpm), abs=1.5)
