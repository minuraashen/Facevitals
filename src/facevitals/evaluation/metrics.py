"""Agreement metrics for paired measurements.

Follows Altman & Bland (1983) rather than the habit the paper criticises.
Three of their points are built in rather than left to the caller.

**Correlation is not agreement.** ``pearson_r`` is reported because Round 1
asks for it, but it rises simply because subjects differ from one another:
"The correlation coefficient is not a measure of agreement; it is a measure of
association." Bias and limits of agreement are the answer to "do these agree".

**The limits are only valid if the difference does not depend on the
magnitude.** The paper requires plotting d against (pred+ref)/2 and checking
for a trend before quoting limits. ``AgreementResult.magnitude_dependence``
runs that test, and ``limits_are_valid`` says whether the limits can be
quoted as they stand.

**A constant predictor must be shown alongside.** On a population with a
standard deviation of 15 bpm, predicting the mean scores MAE 11.8 and lands
within 10 bpm half the time. Any method that cannot beat that is measuring
nothing, and MAE alone will not reveal it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "AgreementResult",
    "agreement",
    "constant_baseline",
    "subject_level",
    "within_fraction",
]


@dataclass(frozen=True)
class AgreementResult:
    """Paired-measurement agreement, with the checks that make it quotable."""

    n: int
    mae: float
    rmse: float
    bias: float
    sd_of_differences: float
    loa_lower: float
    loa_upper: float
    pearson_r: float
    within: dict[float, float] = field(default_factory=dict)
    magnitude_dependence: float = float("nan")
    magnitude_p: float = float("nan")

    @property
    def limits_are_valid(self) -> bool:
        """False when the difference trends with the magnitude.

        Altman & Bland: with such a trend "the 95 per cent limits will be
        asymmetric and the bias will not be constant", so the limits below
        describe no real interval and a transformation is needed first.
        """
        return not (np.isfinite(self.magnitude_p) and self.magnitude_p < 0.05)

    def as_row(self) -> dict[str, float]:
        row = {
            "n": self.n, "mae": self.mae, "rmse": self.rmse, "bias": self.bias,
            "sd": self.sd_of_differences, "loa_lower": self.loa_lower,
            "loa_upper": self.loa_upper, "r": self.pearson_r,
        }
        row.update({f"within_{int(k)}": v for k, v in self.within.items()})
        return row


def within_fraction(differences: np.ndarray, tolerance: float) -> float:
    """Fraction of differences within +/- ``tolerance``.

    Worth reporting beside MAE: MAE is dominated by a few large errors, so a
    method that is usually right and occasionally badly wrong scores poorly on
    MAE while being the more useful of two.
    """
    d = np.asarray(differences, dtype=np.float64)
    return float(np.mean(np.abs(d) < tolerance)) if d.size else float("nan")


def agreement(
    predicted: np.ndarray,
    reference: np.ndarray,
    tolerances: tuple[float, ...] = (5.0, 10.0),
) -> AgreementResult:
    """Bias, limits of agreement and the usual error summaries.

    Pairs where either value is missing are dropped; report the coverage
    separately, since a method that answers rarely and well is not the same as
    one that answers always.
    """
    p = np.asarray(predicted, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    if p.shape != r.shape:
        raise ValueError(f"shape mismatch: {p.shape} vs {r.shape}")
    keep = np.isfinite(p) & np.isfinite(r)
    p, r = p[keep], r[keep]
    n = p.size
    if n < 2:
        nan = float("nan")
        return AgreementResult(n, nan, nan, nan, nan, nan, nan, nan, {}, nan, nan)

    d = p - r
    bias = float(d.mean())
    sd = float(d.std(ddof=1))
    corr = float(np.corrcoef(p, r)[0, 1]) if n > 2 and p.std() > 0 and r.std() > 0 else float("nan")

    # Altman & Bland's prerequisite: does the difference track the magnitude?
    mean_of_pair = (p + r) / 2.0
    slope_r, slope_p = float("nan"), float("nan")
    if n > 3 and mean_of_pair.std() > 0 and d.std() > 0:
        slope_r = float(np.corrcoef(d, mean_of_pair)[0, 1])
        # two-sided t test on the correlation
        t = slope_r * np.sqrt((n - 2) / max(1.0 - slope_r ** 2, 1e-30))
        from scipy import stats

        slope_p = float(2.0 * stats.t.sf(abs(t), n - 2))

    return AgreementResult(
        n=n,
        mae=float(np.abs(d).mean()),
        rmse=float(np.sqrt((d ** 2).mean())),
        bias=bias,
        sd_of_differences=sd,
        loa_lower=bias - 1.96 * sd,
        loa_upper=bias + 1.96 * sd,
        pearson_r=corr,
        within={t: within_fraction(d, t) for t in tolerances},
        magnitude_dependence=slope_r,
        magnitude_p=slope_p,
    )


def constant_baseline(
    reference: np.ndarray,
    tolerances: tuple[float, ...] = (5.0, 10.0),
    leave_one_out: bool = True,
) -> AgreementResult:
    """Score a predictor that ignores the input and returns the mean.

    With ``leave_one_out`` the mean excludes the sample being predicted, so the
    baseline is not fitted on its own answer. The difference is small at this
    sample size but the honest version costs nothing.
    """
    r = np.asarray(reference, dtype=np.float64)
    r = r[np.isfinite(r)]
    if r.size < 2:
        nan = float("nan")
        return AgreementResult(r.size, nan, nan, nan, nan, nan, nan, nan, {}, nan, nan)
    if leave_one_out:
        total = r.sum()
        predicted = (total - r) / (r.size - 1)
    else:
        predicted = np.full_like(r, r.mean())
    return agreement(predicted, r, tolerances)


def subject_level(
    subjects: np.ndarray,
    predicted: np.ndarray,
    reference: np.ndarray,
    tolerances: tuple[float, ...] = (5.0, 10.0),
) -> AgreementResult:
    """Agreement after averaging each subject's clips into one pair.

    Several clips of one person are not independent observations. Treating
    them as such narrows the limits of agreement for no reason, which is the
    repeated-measures trap Altman & Bland describe.
    """
    subjects = np.asarray(subjects)
    p = np.asarray(predicted, dtype=np.float64)
    r = np.asarray(reference, dtype=np.float64)
    keep = np.isfinite(p) & np.isfinite(r)
    subjects, p, r = subjects[keep], p[keep], r[keep]

    unique = np.unique(subjects)
    mp = np.array([p[subjects == s].mean() for s in unique])
    mr = np.array([r[subjects == s].mean() for s in unique])
    return agreement(mp, mr, tolerances)
