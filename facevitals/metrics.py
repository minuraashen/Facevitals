"""Evaluation metrics: MAE, RMSE, MAPE, Pearson r, Bland-Altman, % within 5/10 bpm (docs/literature_review.md §14),
the rPPG-Toolbox reporting format (value +/- standard error), and the checks that keep claims honest:
shuffled-label chance and the paired subject-cluster bootstrap."""
from __future__ import annotations

import numpy as np


def summary(est, ref) -> dict:
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    e, r = est[ok], ref[ok]
    d = e - r
    n = len(d)
    if n == 0:
        return dict(n=0)
    out = dict(n=n, mae=float(np.mean(np.abs(d))), rmse=float(np.sqrt(np.mean(d ** 2))),
               bias=float(d.mean()), sd=float(d.std(ddof=1)) if n > 1 else np.nan,
               within5=float(np.mean(np.abs(d) <= 5)), within10=float(np.mean(np.abs(d) <= 10)))
    out["loa_lo"] = out["bias"] - 1.96 * out["sd"]
    out["loa_hi"] = out["bias"] + 1.96 * out["sd"]
    out["r"] = float(np.corrcoef(e, r)[0, 1]) if n > 2 and e.std() > 0 and r.std() > 0 else np.nan
    out["mape"] = float(np.mean(np.abs(d) / np.abs(r)) * 100)
    return out


def toolbox_summary(est, ref) -> dict:
    """Metrics with standard errors, as rPPG-Toolbox reports them (evaluation/metrics.py): MAE, RMSE, MAPE, r."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    e, r = est[ok], ref[ok]
    n = len(e)
    if n < 3:
        return dict(n=n)
    d = e - r
    ad, sq, ap = np.abs(d), d ** 2, np.abs(d) / np.abs(r) * 100
    rho = float(np.corrcoef(e, r)[0, 1]) if e.std() > 0 and r.std() > 0 else np.nan
    rmse = float(np.sqrt(sq.mean()))
    return dict(n=n, mae=float(ad.mean()), mae_se=float(ad.std() / np.sqrt(n)),
                rmse=rmse, rmse_se=float(np.sqrt(sq.std() / np.sqrt(n))),
                mape=float(ap.mean()), mape_se=float(ap.std() / np.sqrt(n)),
                r=rho, r_se=float(np.sqrt((1 - rho ** 2) / (n - 2))) if np.isfinite(rho) else np.nan)


def shuffled_chance(est, ref, n_perm: int = 500, seed: int = 0) -> dict:
    """% within 5 bpm and MAE when the reference values are shuffled across clips. A method that does not
    beat this has not shown it measures the pulse (Architecture B's signal-presence test)."""
    est, ref = np.asarray(est, float), np.asarray(ref, float)
    ok = np.isfinite(est) & np.isfinite(ref)
    e, r = est[ok], ref[ok]
    rng = np.random.default_rng(seed)
    w5, mae = [], []
    for _ in range(n_perm):
        rp = rng.permutation(r)
        w5.append(np.mean(np.abs(e - rp) <= 5))
        mae.append(np.mean(np.abs(e - rp)))
    return dict(chance_within5=float(np.mean(w5)), chance_within5_p975=float(np.percentile(w5, 97.5)),
                chance_mae=float(np.mean(mae)), chance_mae_p025=float(np.percentile(mae, 2.5)))


def bootstrap_mae_diff(err_a, err_b, groups, n_boot: int = 2000, seed: int = 0) -> dict:
    """Paired, subject-cluster bootstrap of MAE(a) - MAE(b). Negative = a better."""
    err_a, err_b, groups = np.abs(np.asarray(err_a)), np.abs(np.asarray(err_b)), np.asarray(groups)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    rng = np.random.default_rng(seed)
    diffs = []
    for _ in range(n_boot):
        pick = np.concatenate([idx[g] for g in rng.choice(ug, len(ug))])
        diffs.append(err_a[pick].mean() - err_b[pick].mean())
    lo, hi = np.percentile(diffs, [2.5, 97.5])
    return dict(diff=float(err_a.mean() - err_b.mean()), ci_lo=float(lo), ci_hi=float(hi))
