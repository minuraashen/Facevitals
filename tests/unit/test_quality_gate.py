"""Quality features and gate (D30). Synthetic signals: mathematical checks only."""

import numpy as np
import pytest

from facevitals.contracts import Validity
from facevitals.signal.spectrum import dominant_frequency, peak_dominance_db, spectral_snr_db
from facevitals.vitals import HrEstimator, QualityGate

FS = 30.0
T = np.arange(300) / FS


def _snrs(bpm, harmonic, seed=0):
    out = []
    for s in range(20):
        rng = np.random.default_rng(seed + s)
        x = np.sin(2 * np.pi * bpm / 60 * T) + 1.5 * rng.normal(size=T.size)
        out.append(spectral_snr_db(x, FS, bpm / 60, harmonic=harmonic))
    return float(np.mean(out))


def test_fundamental_snr_is_not_frequency_biased():
    vals = [_snrs(b, harmonic=False) for b in (50, 90, 150)]
    assert max(vals) - min(vals) < 1.0
    biased = [_snrs(b, harmonic=True) for b in (50, 150)]
    assert biased[0] - biased[1] > 1.0  # the old SNR favours low HR (harmonic window in band)


def test_peak_dominance_clean_vs_ambiguous():
    clean = np.sin(2 * np.pi * 1.2 * T)
    two = np.sin(2 * np.pi * 1.2 * T) + 0.9 * np.sin(2 * np.pi * 2.0 * T)
    assert peak_dominance_db(clean, FS, dominant_frequency(clean, FS)) > 20
    d = peak_dominance_db(two, FS, dominant_frequency(two, FS))
    assert 0 <= d < 2
    assert np.isnan(peak_dominance_db(np.zeros(300), FS, 1.2))


def test_gate_directions_mappings_and_nan():
    g = QualityGate({"snr_fund_db": {"chrom": 2.0}, "roi_spread_bpm": 10, "motion_px": None})
    assert g.failures("chrom", {"snr_fund_db": 3, "roi_spread_bpm": 5}) == []
    assert g.failures("chrom", {"snr_fund_db": 1, "roi_spread_bpm": 12}) == ["snr_fund_db", "roi_spread_bpm"]
    assert g.failures("pos", {"snr_fund_db": -9, "roi_spread_bpm": 5}) == []  # no POS threshold
    assert g.failures("pos", {"roi_spread_bpm": np.nan}) == ["roi_spread_bpm"]  # unverifiable fails
    assert not QualityGate({"visibility": None}).active
    with pytest.raises(ValueError):
        QualityGate({"snr_min": 1})


def test_gated_update_has_no_value_and_features_are_recorded():
    from tests.unit.test_hr_pipeline import _buffer

    w = _buffer(10).window()
    free = HrEstimator().estimate(w, 10.0)
    for m in ("green", "pos", "chrom"):
        q = free.quality[m]
        assert free.results[m].validity is Validity.OK
        assert q["roi_spread_bpm"] < 1 and q["method_diff_bpm"] < 1 and q["n_rois"] == 3 and q["snr_fund_db"] > 10
    gated = HrEstimator(quality={"snr_fund_db": 1e6}).estimate(w, 10.0)
    for m in ("green", "pos", "chrom"):
        r = gated.results[m]
        assert r.validity is Validity.LOW_QUALITY and r.value is None
        assert gated.quality_failures[m] == ("snr_fund_db",)


def test_no_carry_forward_after_a_gated_update():
    from tests.unit.test_hr_pipeline import _buffer

    est = HrEstimator(quality={"roi_spread_bpm": -1.0})  # always fails
    w = _buffer(10).window()
    assert all(est.estimate(w, 10.0 + k).results["chrom"].value is None for k in range(3))
