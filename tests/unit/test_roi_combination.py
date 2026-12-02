"""ROI combination modes (D29). Synthetic signals only: mathematical checks, not clinical evidence."""

import numpy as np
import pytest

from facevitals.signal.spectrum import band_spectrum, dominant_frequency, spectral_snr_db
from facevitals.vitals import ROI_COMBINATIONS, HrEstimator, RoiHr, combine_rois

FS = 30.0
T = np.arange(300) / FS
ROIS = ("forehead", "left_cheek", "right_cheek")


def _row(roi, x):
    f = dominant_frequency(x, FS)
    return RoiHr(roi, f * 60, spectral_snr_db(x, FS, f), 0.0, True, None)


def test_clean_roi_beats_two_rois_fooled_the_same_way():
    rng = np.random.default_rng(1)
    clean = np.sin(2 * np.pi * 1.2 * T) + 0.1 * rng.normal(size=T.size)  # 72 bpm
    noisy = [0.3 * np.sin(2 * np.pi * 1.2 * T) + np.sin(2 * np.pi * 0.8 * T) + 0.8 * rng.normal(size=T.size)
             for _ in range(2)]                                            # peak at 48 bpm, low SNR
    rows = [_row("forehead", clean), _row("left_cheek", noisy[0]), _row("right_cheek", noisy[1])]
    assert abs(combine_rois(rows, "median") - 48) < 2                      # median follows the two
    assert abs(combine_rois(rows, "best_snr") - 72) < 1
    assert abs(combine_rois(rows, "snr_weighted") - 72) < 3


def test_spectrum_mean_recovers_a_pulse_weak_in_every_roi():
    rng = np.random.default_rng(3)
    xs = [0.35 * np.sin(2 * np.pi * 1.5 * T) + rng.normal(size=T.size) for _ in ROIS]  # 90 bpm
    rows = [_row(r, x) for r, x in zip(ROIS, xs, strict=True)]
    spectra = {r: band_spectrum(x, FS) for r, x in zip(ROIS, xs, strict=True)}
    single = sum(abs(r.bpm - 90) < 2 for r in rows)
    assert abs(combine_rois(rows, "spectrum_mean", spectra) - 90) < 1
    assert single < 3  # at least one ROI alone is fooled (so averaging the spectra matters)


def test_unusable_rois_excluded_and_single_roi_modes():
    rows = [RoiHr("forehead", 60.0, 5.0, 0, True, None), RoiHr("left_cheek", np.nan, np.nan, 0, False, "flat"),
            RoiHr("right_cheek", 100.0, 1.0, 0, True, None)]
    assert combine_rois(rows, "median") == 80.0
    assert combine_rois(rows, "best_snr") == 60.0
    assert combine_rois(rows, "forehead") == 60.0 and combine_rois(rows, "right_cheek") == 100.0
    assert np.isnan(combine_rois(rows, "left_cheek"))
    none = [RoiHr(r, np.nan, np.nan, 0, False, "x") for r in ROIS]
    assert all(np.isnan(combine_rois(none, m, {})) for m in ROI_COMBINATIONS)


def test_nan_snr_falls_back_to_median():
    rows = [RoiHr("forehead", 60.0, np.nan, 0, True, None), RoiHr("left_cheek", 70.0, np.nan, 0, True, None),
            RoiHr("right_cheek", 100.0, np.nan, 0, True, None)]
    assert combine_rois(rows, "best_snr") == 70.0 == combine_rois(rows, "snr_weighted")


def test_estimator_rejects_unknown_mode_and_reads_config():
    with pytest.raises(ValueError):
        HrEstimator(roi_combination="mean")
    assert HrEstimator.from_config({"hr": {"roi_combination": "best_snr"}}).roi_combination == "best_snr"


@pytest.mark.parametrize("mode", ROI_COMBINATIONS)
def test_every_mode_end_to_end_on_a_clean_window(mode):
    from tests.unit.test_hr_pipeline import _buffer

    u = HrEstimator(roi_combination=mode).estimate(_buffer(10).window(), 10.0)
    assert all(abs(u.results[m].value - 72) < 1 for m in ("green", "pos", "chrom"))
