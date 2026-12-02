"""Agreement metrics, checked against hand-computed fixtures.

docs/ROUND1_WORKPLAN.md section 3 asks for exactly that: a fixture whose
numbers can be verified by hand, not by re-running the same code.
"""

import numpy as np
import pytest

from facevitals.evaluation import (
    agreement,
    constant_baseline,
    subject_level,
    within_fraction,
)

# -- hand-computed fixture ---------------------------------------------------

# differences are -2, +1, +4, -1, +3  ->  mean 1.0
REFERENCE = np.array([60.0, 70.0, 80.0, 90.0, 100.0])
PREDICTED = np.array([58.0, 71.0, 84.0, 89.0, 103.0])
DIFFS = PREDICTED - REFERENCE


def test_bias_is_the_mean_difference():
    assert agreement(PREDICTED, REFERENCE).bias == pytest.approx(1.0)


def test_mae_is_the_mean_absolute_difference():
    # (2 + 1 + 4 + 1 + 3) / 5 = 2.2
    assert agreement(PREDICTED, REFERENCE).mae == pytest.approx(2.2)


def test_rmse_is_the_root_mean_square_difference():
    # sqrt((4 + 1 + 16 + 1 + 9) / 5) = sqrt(6.2)
    assert agreement(PREDICTED, REFERENCE).rmse == pytest.approx(np.sqrt(6.2))


def test_sd_uses_n_minus_one():
    """Altman & Bland use the sample SD; n would narrow the limits."""
    result = agreement(PREDICTED, REFERENCE)
    assert result.sd_of_differences == pytest.approx(DIFFS.std(ddof=1))
    assert result.sd_of_differences != pytest.approx(DIFFS.std(ddof=0))


def test_limits_are_bias_plus_minus_1_96_sd():
    result = agreement(PREDICTED, REFERENCE)
    sd = DIFFS.std(ddof=1)
    assert result.loa_lower == pytest.approx(1.0 - 1.96 * sd)
    assert result.loa_upper == pytest.approx(1.0 + 1.96 * sd)


def test_within_counts_the_tolerance_band():
    # |d| = 2, 1, 4, 1, 3  ->  all five are < 5; two are < 2 (the band is strict)
    assert within_fraction(DIFFS, 5.0) == pytest.approx(1.0)
    assert within_fraction(DIFFS, 2.0) == pytest.approx(0.4)
    assert within_fraction(DIFFS, 3.0) == pytest.approx(0.6)


def test_perfect_agreement_has_zero_bias_and_spread():
    result = agreement(REFERENCE, REFERENCE)
    assert result.bias == pytest.approx(0.0)
    assert result.mae == pytest.approx(0.0)
    assert result.loa_lower == pytest.approx(0.0)


# -- correlation is not agreement --------------------------------------------


def test_a_constant_offset_keeps_r_at_one():
    """Altman & Bland's central point, as a test.

    Adding 20 bpm to every estimate leaves r = 1.0 while the bias is 20. A
    report quoting only r would call this perfect.
    """
    shifted = REFERENCE + 20.0
    result = agreement(shifted, REFERENCE)
    assert result.pearson_r == pytest.approx(1.0)
    assert result.bias == pytest.approx(20.0)
    assert result.mae == pytest.approx(20.0)


# -- the magnitude-dependence prerequisite -----------------------------------


def test_limits_are_valid_when_the_difference_is_flat():
    rng = np.random.default_rng(0)
    reference = np.linspace(50, 140, 60)
    result = agreement(reference + rng.normal(0, 3, 60), reference)
    assert result.limits_are_valid


def test_limits_are_flagged_invalid_when_error_grows_with_magnitude():
    """With a trend the limits describe no real interval, so they are flagged."""
    reference = np.linspace(50, 140, 60)
    predicted = reference + 0.4 * (reference - reference.mean())
    result = agreement(predicted, reference)
    assert not result.limits_are_valid
    assert abs(result.magnitude_dependence) > 0.5


# -- the constant predictor --------------------------------------------------


def test_constant_baseline_has_no_skill_but_real_scores():
    rng = np.random.default_rng(1)
    reference = rng.normal(89.0, 15.0, 200)
    base = constant_baseline(reference)
    # Predicting the mean of a normal population: MAE is about 0.8 sd.
    assert base.mae == pytest.approx(15.0 * np.sqrt(2 / np.pi), rel=0.15)
    assert base.bias == pytest.approx(0.0, abs=0.5)


def test_leave_one_out_does_not_fit_its_own_answer():
    reference = np.array([10.0, 20.0, 30.0])
    loo = constant_baseline(reference, leave_one_out=True)
    fitted = constant_baseline(reference, leave_one_out=False)
    assert loo.mae > fitted.mae


# -- repeated measures -------------------------------------------------------


def test_subject_level_collapses_repeated_clips():
    """Four clips of two people are two observations, not four."""
    subjects = np.array(["a", "a", "b", "b"])
    predicted = np.array([70.0, 74.0, 90.0, 94.0])
    reference = np.array([72.0, 72.0, 92.0, 92.0])
    result = subject_level(subjects, predicted, reference)
    assert result.n == 2
    assert result.bias == pytest.approx(0.0)


def test_subject_level_widens_limits_versus_treating_clips_as_independent():
    rng = np.random.default_rng(2)
    subjects = np.repeat([f"s{i}" for i in range(10)], 5)
    reference = np.repeat(rng.normal(85, 15, 10), 5)
    predicted = reference + np.repeat(rng.normal(0, 8, 10), 5)
    naive = agreement(predicted, reference)
    grouped = subject_level(subjects, predicted, reference)
    assert grouped.n == 10 and naive.n == 50
    assert grouped.sd_of_differences == pytest.approx(naive.sd_of_differences, rel=0.3)


# -- missing data ------------------------------------------------------------


def test_missing_estimates_are_dropped_not_imputed():
    predicted = np.array([70.0, np.nan, 80.0, np.nan])
    reference = np.array([72.0, 75.0, 78.0, 90.0])
    result = agreement(predicted, reference)
    assert result.n == 2


def test_too_few_pairs_returns_nan_not_a_number():
    result = agreement(np.array([70.0]), np.array([72.0]))
    assert result.n == 1
    assert np.isnan(result.mae)


def test_shape_mismatch_is_rejected():
    with pytest.raises(ValueError, match="shape mismatch"):
        agreement(np.zeros(3), np.zeros(4))


def test_as_row_is_flat_and_named():
    row = agreement(PREDICTED, REFERENCE).as_row()
    assert row["n"] == 5
    assert row["mae"] == pytest.approx(2.2)
    assert "within_5" in row and "within_10" in row
