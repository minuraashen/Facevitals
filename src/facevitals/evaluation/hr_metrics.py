"""Paired HR metrics (prediction vs independent reference), per clip or per subject.

- MAE, RMSE (bpm);
- Pearson r (NaN below 3 pairs or with a constant series);
- Bland-Altman: d = prediction - reference, bias = mean(d), SD with N-1, limits of agreement
  bias +- 1.96 SD (docs/PROJECT_PLAN.md);
- ``acc_5bpm_pct`` ("bpm5"): % of predictions within 5 bpm of the reference (|d| <= 5).

Pairs with a missing prediction are not scored; they count against coverage, which is always
reported next to the metrics (an estimator that answers rarely must not look accurate).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

__all__ = ["bootstrap_ci", "bootstrap_diff_ci", "clip_estimate", "paired_metrics", "subject_level"]


def paired_metrics(pred: Sequence[float], ref: Sequence[float], tol_bpm: float = 5.0) -> dict[str, float]:
    p, r = np.asarray(pred, float), np.asarray(ref, float)
    if p.shape != r.shape or p.ndim != 1:
        raise ValueError("pred and ref must be equal-length 1-D sequences")
    if not np.all(np.isfinite(r)):
        raise ValueError("every reference value must be finite")
    have = np.isfinite(p)
    n_total, n = int(p.size), int(have.sum())
    out = {"n_total": n_total, "n": n, "coverage_pct": 100.0 * n / n_total if n_total else float("nan")}
    nan = float("nan")
    if n == 0:
        return out | {"mae": nan, "rmse": nan, "pearson_r": nan, "bias": nan, "sd": nan,
                      "loa_low": nan, "loa_high": nan, f"acc_{tol_bpm:g}bpm_pct": nan}
    d = p[have] - r[have]
    sd = float(np.std(d, ddof=1)) if n > 1 else nan
    pr = nan
    if n >= 3 and np.std(p[have]) > 0 and np.std(r[have]) > 0:
        pr = float(np.corrcoef(p[have], r[have])[0, 1])
    bias = float(d.mean())
    return out | {
        "mae": float(np.mean(np.abs(d))),
        "rmse": float(np.sqrt(np.mean(d ** 2))),
        "pearson_r": pr,
        "bias": bias,
        "sd": sd,
        "loa_low": bias - 1.96 * sd,
        "loa_high": bias + 1.96 * sd,
        f"acc_{tol_bpm:g}bpm_pct": float(100.0 * np.mean(np.abs(d) <= tol_bpm + 1e-9)),
    }


def clip_estimate(values: Sequence[float | None]) -> float:
    """One HR per clip: median of the valid (OK) outputs; NaN if there are none."""
    v = np.array([np.nan if x is None else x for x in values], float)
    v = v[np.isfinite(v)]
    return float(np.median(v)) if v.size else float("nan")


def subject_level(subjects: Sequence[str], pred: Sequence[float], ref: Sequence[float]) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Average each subject's scored clips (prediction and reference over the same clips).

    A subject with no scored clip keeps a NaN prediction (counts against coverage).
    """
    s = np.asarray(subjects)
    p, r = np.asarray(pred, float), np.asarray(ref, float)
    ids = sorted(set(s.tolist()))
    ps, rs = [], []
    for sid in ids:
        m = s == sid
        ok = m & np.isfinite(p)
        use = ok if ok.any() else m  # reference averaged over the same (scored) clips
        rs.append(float(r[use].mean()))
        ps.append(float(p[ok].mean()) if ok.any() else float("nan"))
    return ids, np.array(ps), np.array(rs)


def _resample_indices(subjects: Sequence[str], n_boot: int, seed: int):
    """Yield clip index arrays, one per bootstrap replicate, resampling subjects with replacement."""
    s = np.asarray(subjects)
    ids = sorted(set(s.tolist()))
    groups = [np.flatnonzero(s == sid) for sid in ids]
    rng = np.random.default_rng(seed)
    for _ in range(n_boot):
        pick = rng.integers(0, len(groups), len(groups))
        yield np.concatenate([groups[i] for i in pick])


def bootstrap_ci(subjects: Sequence[str], pred: Sequence[float], ref: Sequence[float], metric: str = "acc_5bpm_pct",
                 n_boot: int = 2000, seed: int = 2027, alpha: float = 0.05) -> tuple[float, float]:
    """Percentile CI of ``metric`` (a ``paired_metrics`` key) with subjects as the resampling unit,
    so several clips of one subject never count as independent evidence."""
    p, r = np.asarray(pred, float), np.asarray(ref, float)
    vals = [paired_metrics(p[i], r[i])[metric] for i in _resample_indices(subjects, n_boot, seed)]
    vals = np.asarray(vals, float)
    vals = vals[np.isfinite(vals)]
    if not vals.size:
        return float("nan"), float("nan")
    return float(np.quantile(vals, alpha / 2)), float(np.quantile(vals, 1 - alpha / 2))


def bootstrap_diff_ci(subjects: Sequence[str], pred_a: Sequence[float], pred_b: Sequence[float], ref: Sequence[float],
                      metric: str = "acc_5bpm_pct", n_boot: int = 2000, seed: int = 2027,
                      alpha: float = 0.05) -> tuple[float, float, float]:
    """Paired difference ``metric(a) - metric(b)`` on the same clips, with its subject-bootstrap CI.

    Only clips where both a and b have a prediction are used (the common-clip comparison).
    A CI that contains 0 means the data do not show a difference.
    """
    a, b, r = (np.asarray(x, float) for x in (pred_a, pred_b, ref))
    both = np.isfinite(a) & np.isfinite(b)
    s = np.asarray(subjects)[both]
    a, b, r = a[both], b[both], r[both]
    if not a.size:
        return float("nan"), float("nan"), float("nan")
    point = paired_metrics(a, r)[metric] - paired_metrics(b, r)[metric]
    diffs = np.asarray([paired_metrics(a[i], r[i])[metric] - paired_metrics(b[i], r[i])[metric]
                        for i in _resample_indices(s, n_boot, seed)], float)
    diffs = diffs[np.isfinite(diffs)]
    lo, hi = np.quantile(diffs, [alpha / 2, 1 - alpha / 2]) if diffs.size else (np.nan, np.nan)
    return float(point), float(lo), float(hi)
