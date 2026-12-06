"""Recording-level heart-rate metrics with coverage accounting and subject-cluster bootstrap.

Notation: e = estimated HR, r = reference HR (BPM), d = e - r.
  MAE  = mean |d|                 RMSE = sqrt(mean d^2)          bias = mean d
  SD   = std(d, ddof=1)           MAPE = 100 * mean(|d| / r)
  Bland-Altman limits of agreement: bias +/- 1.96 * SD
  within-N = 100 * mean(|d| <= N)
Failures (estimate NaN or valid == False) are never dropped silently: metrics are computed on the
covered recordings and `coverage = n_covered / n_total`, `failure_rate = 1 - coverage` are reported
alongside. Recordings with a non-finite reference have no ground truth and are excluded from n_total.
Bootstrap: percentile 95% CI, resampling whole `groups` (e.g. patient ids) with replacement.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats

WITHIN_THRESHOLDS: tuple[int, ...] = (3, 5, 10)
AGE_BINS: list[float] = [-np.inf, 30, 45, 60, 75, np.inf]
AGE_LABELS: list[str] = ["<30", "30-44", "45-59", "60-74", "75+"]
HR_BINS: list[float] = [-np.inf, 60, 80, 100, 120, np.inf]
HR_LABELS: list[str] = ["<60", "60-79", "80-99", "100-119", "120+"]

# columns of the per-recording sufficient statistics used by the vectorised bootstrap
_COLS = ["n", "abs", "sq", "d", "w3", "w5", "w10", "e", "r", "ee", "rr", "er"]


def _suff_stats(e: np.ndarray, r: np.ndarray) -> np.ndarray:
    d = e - r
    ad = np.abs(d)
    return np.stack([np.ones_like(d), ad, d ** 2, d] + [(ad <= t).astype(float) for t in WITHIN_THRESHOLDS]
                    + [e, r, e * e, r * r, e * r], axis=1)


def _from_sums(T: np.ndarray) -> dict[str, np.ndarray]:
    """Metrics from (summed) sufficient statistics, shape (B, 12). Pearson r = cov / (sd_e sd_r)."""
    T = np.atleast_2d(T)
    n = T[:, 0]
    with np.errstate(divide="ignore", invalid="ignore"):
        cov = T[:, 11] / n - T[:, 7] * T[:, 8] / n ** 2
        ve = T[:, 9] / n - (T[:, 7] / n) ** 2
        vr = T[:, 10] / n - (T[:, 8] / n) ** 2
        ok = (ve > 1e-12) & (vr > 1e-12) & (n > 2)
        pear = np.where(ok, cov / np.sqrt(np.where(ok, ve * vr, 1.0)), np.nan)
        return {"mae": T[:, 1] / n, "rmse": np.sqrt(T[:, 2] / n), "bias": T[:, 3] / n,
                "within3_pct": 100 * T[:, 4] / n, "within5_pct": 100 * T[:, 5] / n,
                "within10_pct": 100 * T[:, 6] / n, "pearson": pear}


def _ci(x: np.ndarray) -> tuple[float, float]:
    x = x[np.isfinite(x)]
    if len(x) < 10:
        return float("nan"), float("nan")
    lo, hi = np.percentile(x, [2.5, 97.5])
    return float(lo), float(hi)


def bland_altman(est, ref) -> dict:
    """Bland-Altman statistics on finite pairs. Includes per-pair `mean` and `diff` arrays for plotting."""
    e, r = np.asarray(est, float).ravel(), np.asarray(ref, float).ravel()
    ok = np.isfinite(e) & np.isfinite(r)
    e, r = e[ok], r[ok]
    d = e - r
    n = len(d)
    bias = float(d.mean()) if n else float("nan")
    sd = float(d.std(ddof=1)) if n > 1 else float("nan")
    return dict(n=n, bias=bias, sd=sd, loa_lo=bias - 1.96 * sd, loa_hi=bias + 1.96 * sd,
                mean=(e + r) / 2, diff=d)


def hr_metrics(est, ref, groups=None, n_boot: int = 2000, seed: int = 0, valid=None) -> dict:
    """Recording-level metrics; see module docstring. `n_boot=0` disables the bootstrap CIs."""
    e = np.asarray(est, float).ravel()
    r = np.asarray(ref, float).ravel()
    if e.shape != r.shape:
        raise ValueError("est and ref must have the same length")
    v = np.ones(len(e), bool) if valid is None else np.asarray(valid, bool).ravel()
    g = np.arange(len(e)) if groups is None else np.asarray(groups).ravel()
    has_ref = np.isfinite(r)
    e, r, v, g = e[has_ref], r[has_ref], v[has_ref], g[has_ref]
    covered = np.isfinite(e) & v
    n_total, n_cov = int(len(e)), int(covered.sum())
    out: dict = dict(n_total=n_total, n_covered=n_cov,
                     coverage=n_cov / n_total if n_total else float("nan"),
                     failure_rate=1 - n_cov / n_total if n_total else float("nan"))
    keys = ["mae", "rmse", "pearson", "spearman", "mape_pct", "bias", "mean_signed_error", "error_sd", "ba_bias", "loa_lo", "loa_hi",
            "within3_pct", "within5_pct", "within10_pct"]
    for k in keys:
        out[k] = float("nan")
    for k in ["mae", "rmse", "pearson", "bias", "within3_pct", "within5_pct", "within10_pct"]:
        out[k + "_ci_lo"] = out[k + "_ci_hi"] = float("nan")
    if n_cov == 0:
        return out
    e, r, g = e[covered], r[covered], g[covered]
    S = _suff_stats(e, r)
    point = _from_sums(S.sum(0))
    for k, val in point.items():
        out[k] = float(val[0])
    d = e - r
    out["mean_signed_error"] = out["bias"]
    out["error_sd"] = float(d.std(ddof=1)) if n_cov > 1 else float("nan")
    ba = bland_altman(e, r)
    out["ba_bias"], out["loa_lo"], out["loa_hi"] = ba["bias"], ba["loa_lo"], ba["loa_hi"]
    pos = r > 0
    out["mape_pct"] = float(100 * np.mean(np.abs(d[pos]) / r[pos])) if pos.any() else float("nan")
    if n_cov > 2 and e.std() > 0 and r.std() > 0:
        out["spearman"] = float(stats.spearmanr(e, r)[0])
    if n_boot > 0:
        ug, codes = np.unique(g, return_inverse=True)
        if len(ug) >= 2:
            G = np.zeros((len(ug), S.shape[1]))
            np.add.at(G, codes, S)
            rng = np.random.default_rng(seed)
            counts = rng.multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=n_boot).astype(float)
            boot = _from_sums(counts @ G)
            for k, arr in boot.items():
                out[k + "_ci_lo"], out[k + "_ci_hi"] = _ci(arr)
    return out


def age_group(age) -> pd.Series:
    """Age bins [<30, 30-44, 45-59, 60-74, 75+]; NaN age -> NaN."""
    return pd.cut(pd.Series(np.asarray(age, float)), bins=AGE_BINS, labels=AGE_LABELS, right=False).astype(object)


def hr_range(ref) -> pd.Series:
    """Reference-HR bins [<60, 60-79, 80-99, 100-119, 120+] BPM."""
    return pd.cut(pd.Series(np.asarray(ref, float)), bins=HR_BINS, labels=HR_LABELS, right=False).astype(object)


def _derived(df: pd.DataFrame, col: str, ref_col: str) -> pd.Series:
    if col in df.columns:
        return df[col]
    if col == "age_group" and "age" in df.columns:
        return pd.Series(age_group(df["age"].to_numpy()).to_numpy(), index=df.index)
    if col == "elderly" and "age" in df.columns:
        a = df["age"].astype(float)
        return (a >= 60).where(a.notna()).map({True: "elderly(>=60)", False: "<60"})
    if col == "hr_range":
        return pd.Series(hr_range(df[ref_col].to_numpy()).to_numpy(), index=df.index)
    raise KeyError(f"column '{col}' not in dataframe and cannot be derived")


def subgroup_metrics(df: pd.DataFrame, est_col: str, ref_col: str, group_col: str | None, by: list[str],
                     valid_col: str | None = None, n_boot: int = 2000, seed: int = 0,
                     min_n_ci: int = 5) -> pd.DataFrame:
    """One row per (variable, level) with n, coverage, metrics and CIs. CIs are NaN if n_covered < min_n_ci.
    `by` entries may be existing columns (cohort, skin_tone, gender, condition, tracking_quality, ...) or the
    derived 'age_group', 'elderly' (age >= 60) and 'hr_range'. Rows with NaN level are not reported."""
    rows = []
    for var in by:
        lev = _derived(df, var, ref_col)
        for level in pd.unique(lev.dropna()):
            sub = df[lev == level]
            m = hr_metrics(sub[est_col].to_numpy(), sub[ref_col].to_numpy(),
                           None if group_col is None else sub[group_col].to_numpy(),
                           n_boot=n_boot if len(sub) else 0, seed=seed,
                           valid=None if valid_col is None else sub[valid_col].to_numpy())
            if m["n_covered"] < min_n_ci:
                for k in list(m):
                    if k.endswith(("_ci_lo", "_ci_hi")):
                        m[k] = float("nan")
            rows.append({"variable": var, "level": level, "n": m["n_total"], **m})
    return pd.DataFrame(rows)


def paired_mae_difference(err_a, err_b, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """Cluster-bootstrap CI of MAE(a) - MAE(b) on paired recordings (negative: a is better).
    Pairs with a non-finite error in either method are excluded and counted in `n_dropped`."""
    a, b = np.abs(np.asarray(err_a, float).ravel()), np.abs(np.asarray(err_b, float).ravel())
    g = np.asarray(groups).ravel()
    ok = np.isfinite(a) & np.isfinite(b)
    n_dropped = int((~ok).sum())
    a, b, g = a[ok], b[ok], g[ok]
    if len(a) == 0:
        return dict(diff=float("nan"), ci_lo=float("nan"), ci_hi=float("nan"), n=0, n_dropped=n_dropped)
    ug, codes = np.unique(g, return_inverse=True)
    G = np.zeros((len(ug), 2))
    np.add.at(G, codes, np.stack([np.ones_like(a), a - b], 1))
    lo = hi = float("nan")
    if len(ug) >= 2 and n_boot > 0:
        rng = np.random.default_rng(seed)
        counts = rng.multinomial(len(ug), np.full(len(ug), 1 / len(ug)), size=n_boot).astype(float)
        T = counts @ G
        lo, hi = _ci(T[:, 1] / T[:, 0])
    return dict(diff=float((a - b).mean()), ci_lo=lo, ci_hi=hi, n=int(len(a)), n_dropped=n_dropped)


def accuracy_vs_coverage(est, ref, confidence, rejected_fractions=None) -> pd.DataFrame:
    """Reject the lowest-confidence fraction f of recordings; report MAE of the kept ones and coverage.
    coverage = (kept recordings with a finite estimate) / (all recordings with a reference). NaN confidence
    ranks lowest; NaN estimates count as failures (lower coverage) and are excluded from MAE."""
    e, r, c = (np.asarray(x, float).ravel() for x in (est, ref, confidence))
    has_ref = np.isfinite(r)
    e, r, c = e[has_ref], r[has_ref], c[has_ref]
    n = len(e)
    fr = np.arange(0, 0.95, 0.05) if rejected_fractions is None else np.asarray(rejected_fractions, float)
    order = np.argsort(-np.where(np.isfinite(c), c, -np.inf), kind="stable")
    rows = []
    for f in fr:
        k = int(np.ceil(n * (1 - f))) if n else 0
        idx = order[:k]
        fin = np.isfinite(e[idx])
        mae = float(np.mean(np.abs(e[idx][fin] - r[idx][fin]))) if fin.any() else float("nan")
        rows.append(dict(rejected_fraction=float(f), n_kept=k, coverage=float(fin.sum() / n) if n else float("nan"),
                         mae=mae))
    return pd.DataFrame(rows)
