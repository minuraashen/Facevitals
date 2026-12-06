"""SpectraPhys V3 online pipeline: shared-graph repository estimator on a selected variant subset -> merged top-peak
candidates (HR_base pinned) -> candidate features, in one pass. No labels are used anywhere in this module."""
from __future__ import annotations

import numpy as np
from scipy.signal import coherence, find_peaks, welch

from facevitals import hr as H
from tools.v4_estimators import ESTIMATORS

from .fastrepo import estimate_variants

SUBSET3 = ("base8", "forehead", "cheeks")
FEATS = ["rel", "frac", "n_agree", "persist", "win_power", "stability", "harm2", "sub_half", "coh", "motion_pow", "sharp",
         "dist_base", "is_base", "base_peak_mass", "valid_frac", "log_motion"]


def feat_names(subset):
    return [f"rel_{n}" for n in subset] + [f"frac_{n}" for n in subset] + FEATS[2:]


def _peaks(s, grid, k=3, sep=6.0):
    idx, _ = find_peaks(s, distance=max(int(sep / (grid[1] - grid[0])), 1))
    if len(idx) == 0:
        idx = np.array([int(np.argmax(s))])
    return grid[idx[np.argsort(-s[idx])][:k]]


def _merge(f, tol=4.0):
    f = np.sort(np.asarray(f, float)); g = np.concatenate([[0], np.cumsum(np.diff(f) > tol)])
    return np.bincount(g, f) / np.bincount(g)


def _lmax(s, grid, f, w):
    m = (grid >= f - w) & (grid <= f + w)
    return float(s[m].max()) if m.any() else 0.0


def candidates_features(tr: dict, cfg, subset=SUBSET3, prep=None):
    """Returns dict(freqs, X, base_idx, base_hr, names) or None if the repository estimator has no signal."""
    prep = prep if prep is not None else H.prepare(tr, cfg)
    if prep is None:
        return None
    out = estimate_variants(tr, cfg, {n: ESTIMATORS[n] for n in subset}, prep)
    if "base8" not in out:
        return None
    grid = out["base8"]["grid"]
    S, W, top = {}, {}, {}
    for n in subset:
        P = out[n]["E"]; P = P / np.maximum(P.sum(1, keepdims=True), 1e-12)
        W[n] = P; s = P.mean(0); S[n] = s / s.sum(); top[n] = _peaks(S[n], grid)
    base_hr = out["base8"]["raw"]
    cf = _merge(np.concatenate([top[n] for n in subset] + [[base_hr]]))
    nb = int(np.argmin(np.abs(cf - base_hr))); cf[nb] = base_hr
    base, Wb = S["base8"], W["base8"]
    top_w = grid[np.argmax(Wb, 1)]
    fs, tu, R, Mo, valid, info = prep
    # motion coherence with the skin green signal and motion spectra (Welch-averaged)
    g = R[:, H.IDX["skin"], 1]; g = g - np.convolve(g, np.ones(int(2 * fs)) / int(2 * fs), "same")
    sc = np.maximum(Mo[:, 2], 1.0)
    mv = np.stack([np.gradient(Mo[:, 0]) * fs / sc, np.gradient(Mo[:, 1]) * fs / sc, np.gradient(Mo[:, 3]) * fs, np.gradient(Mo[:, 2]) * fs / sc])
    nper = int(min(len(g), 8 * fs))
    f_hz = grid / 60.0
    coh = np.max([np.interp(f_hz, *coherence(g, m, fs=fs, nperseg=nper)) for m in mv], 0)
    fm, pm = welch(mv, fs=fs, nperseg=nper)
    mp = np.interp(f_hz, fm, (pm / (pm.sum(1, keepdims=True) + 1e-12)).mean(0)) * len(grid)
    vf, lm = float(valid.mean()), float(np.log1p(np.nanmean(np.hypot(mv[0], mv[1]))))
    pk_mass = float(base[np.abs(grid - base_hr) <= 5].sum())
    rows = []
    for f in cf:
        r = [_lmax(S[n], grid, f, 3) / S[n].max() for n in subset] + [float(S[n][np.abs(grid - f) <= 5].sum()) for n in subset]
        r.append(float(sum(np.any(np.abs(top[n] - f) <= 4) for n in subset)) / len(subset))
        r.append(float((np.abs(top_w - f) <= 4).mean()))
        r.append(float(np.mean(np.max(np.where((np.abs(grid - f) <= 3)[None], Wb, 0), 1)) * len(grid) ** 0.5))
        sel = np.abs(top_w - f) <= 8
        r.append(float(1 - min(np.std(top_w[sel]) / 8, 1)) if sel.sum() >= 2 else 0.0)
        r.append(_lmax(base, grid, 2 * f, 4) / base.max() if 2 * f <= grid[-1] else 0.0)
        r.append(_lmax(base, grid, f / 2, 3) / base.max() if f / 2 >= grid[0] else 0.0)
        r.append(float(coh[np.abs(grid - f) <= 3].mean()))
        r.append(float(np.log1p(mp[np.abs(grid - f) <= 3].mean())))
        r.append(float(base[np.abs(grid - f) <= 2].mean() / (base[np.abs(grid - f) <= 15].mean() + 1e-12)))
        r += [abs(f - base_hr) / 10.0, 1.0 if abs(f - base_hr) < 1e-6 else 0.0, pk_mass, vf, lm]
        rows.append(r)
    return dict(freqs=cf, X=np.array(rows, np.float32), base_idx=nb, base_hr=float(base_hr), names=feat_names(subset),
                spec=S["base8"].astype(np.float32), grid=grid)
