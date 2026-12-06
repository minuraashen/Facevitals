#!/usr/bin/env python3
"""SpectraPhys Final: paired-error analysis, diagnostic oracle, and low-complexity prior corrections.

Everything is fitted inside the patient-grouped training folds; inputs of every correction for training recordings are
inner out-of-fold quantities. Ground-truth HR is used ONLY for fitting on training folds and for evaluation; the corrections
at inference see physiological evidence (spectral, harmonic, motion, window-consistency) and the training-fold prior."""
from __future__ import annotations

import itertools
import json
import pickle
import sys
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.linear_model import LogisticRegression, QuantileRegressor

warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals.quality import fit as fit_cal
from tools.v3_experiments import choose, fit_sel, inner_hp, load, oof_pred, pred_sel
from utils.metrics import hr_metrics, paired_mae_difference

RES = REPO / "results" / "SpectraPhys_Final"
CALF = ("peak_mass_raw", "win_consistency", "motion_s")
BINS = [("<60", -1, 60), ("60-80", 60, 80), ("80-100", 80, 100), ("100-120", 100, 120), (">=120", 120, 999)]


def mae(a, b):
    return float(np.abs(a - b).mean())


def pwl_apply(p, x):
    a0, s = p[0], np.asarray(p[1:])
    knots = np.array([40, 60, 80, 100, 120, 180.0])
    g = np.empty_like(x, dtype=float)
    # anchor at 80 BPM: g(80) = a0; slopes per segment [40-60,60-80,80-100,100-120,120-180]
    vals = np.zeros(6); vals[2] = a0
    vals[1] = a0 - 20 * s[1]; vals[0] = vals[1] - 20 * s[0]
    vals[3] = a0 + 20 * s[2]; vals[4] = vals[3] + 20 * s[3]; vals[5] = vals[4] + 60 * s[4]
    return np.interp(x, knots, vals)


def fit_pwl(raw, ref):
    best = None
    for start in ([80, .5, .5, .5, .5, .5], [80, 1, 1, 1, 1, 1], [80, .8, .8, .8, .8, .8]):
        f = lambda p: mae(pwl_apply(np.clip(p, [60] + [0.3] * 5, [100] + [1.2] * 5), raw), ref)
        r = minimize(f, start, method="Powell", options=dict(maxiter=400, xtol=1e-2, ftol=1e-4))
        p = np.clip(r.x, [60] + [0.3] * 5, [100] + [1.2] * 5)
        if best is None or f(p) < best[0]:
            best = (f(p), p)
    return best[1]


def main():
    RES.mkdir(parents=True, exist_ok=True)
    feats, rec, X, M, fr, ref, fold, bi, calf, repo_final = load()
    n = len(ref); groups = np.array([v["group_id"] for v in rec]); vids = [v["video_id"] for v in rec]
    base = fr[np.arange(n), bi]
    ixf = {f: i for i, f in enumerate(feats)}
    ev_names = ["rel_base8", "rel_forehead", "rel_cheeks", "frac_base8", "n_agree", "persist", "win_power", "stability", "harm2", "sub_half", "coh", "motion_pow", "sharp", "valid_frac", "log_motion"]
    EV = X[np.arange(n), bi][:, [ixf[k] for k in ev_names]]
    sp = pickle.load(open(REPO / "cache" / "SpectraPhys_Lite" / "features.pkl", "rb"))["rec"]
    ac = np.zeros(n)                                                  # autocorrelation evidence at the baseline frequency (nearest SpectraPhys candidate within 4 BPM)
    for i, v in enumerate(vids):
        if v in sp:
            d = np.abs(sp[v]["freqs"] - base[i]); j = d.argmin()
            if d[j] <= 4: ac[i] = sp[v]["X"][j, 15]
    EV = np.column_stack([EV, ac]); ev_names = ev_names + ["autocorr"]
    clipf = pd.DataFrame(calf)[list(CALF)].values
    out = {}
    out["BASELINE existing fixed shrinkage (repository OOF, 9.98)"] = repo_final
    out["raw estimator (HR_base)"] = base
    folds = sorted(set(fold))
    res = {k: np.zeros(n) for k in ("fixed", "conf_thr", "pwl", "median_reg", "gated_soft", "gated_hard", "blend_sel", "sel_fixed", "sel_raw")}
    conf_all = np.zeros(n); params = {}
    for of in folds:
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
        assert of not in set(fold[tr])
        mu, sd = float(ref[tr].mean()), float(ref[tr].std())
        calfit = lambda idx: fit_cal([calf[i] for i in idx], np.abs(base[idx] - ref[idx]) <= 10, l2=1.0, tol_bpm=10.0, features=CALF)
        c_te = np.asarray(calfit(tr).predict([calf[i] for i in te])).reshape(-1)
        c_tr = np.zeros(len(tr))                                       # inner out-of-fold confidence for training recordings
        for f in sorted(set(fold[tr])):
            a, b = tr[fold[tr] != f], tr[fold[tr] == f]
            c_tr[np.where(fold[tr] == f)[0]] = np.asarray(calfit(a).predict([calf[i] for i in b])).reshape(-1)
        conf_all[te] = c_te
        sh_tr, sh_te = c_tr * base[tr] + (1 - c_tr) * mu, c_te * base[te] + (1 - c_te) * mu
        res["fixed"][te] = sh_te
        # --- confidence-threshold shrinkage
        g = min(itertools.product(np.arange(0.2, 0.95, 0.1), (0.5, 1.0, 2.0)), key=lambda p: mae(np.where(c_tr >= p[0], 1.0, c_tr ** p[1]) * base[tr] + (1 - np.where(c_tr >= p[0], 1.0, c_tr ** p[1])) * mu, ref[tr]))
        w = np.where(c_te >= g[0], 1.0, c_te ** g[1]); res["conf_thr"][te] = w * base[te] + (1 - w) * mu
        # --- constrained piecewise-linear calibration of the raw estimate (monotone, slopes in [0.3, 1.2])
        p = fit_pwl(base[tr], ref[tr]); res["pwl"][te] = pwl_apply(p, base[te])
        # --- regularised conditional median regression of the residual (linear, L1 loss, L1 penalty)
        def feat(idx, c, sh):
            return np.column_stack([(base[idx] - mu) / sd, np.abs(base[idx] - mu) / sd, c, c * np.abs(base[idx] - mu) / sd, EV[idx], clipf[idx]])
        Ftr, Fte = feat(tr, c_tr, sh_tr), feat(te, c_te, sh_te)
        fm, fs_ = Ftr.mean(0), Ftr.std(0) + 1e-9
        best = (1e9, None)
        for alpha in (0.003, 0.03, 0.3):
            e = []
            for f in sorted(set(fold[tr])):
                ia, ib = np.where(fold[tr] != f)[0], np.where(fold[tr] == f)[0]
                q = QuantileRegressor(quantile=0.5, alpha=alpha, solver="highs").fit((Ftr[ia] - fm) / fs_, ref[tr][ia] - base[tr][ia])
                e += list(np.abs(base[tr][ib] + q.predict((Ftr[ib] - fm) / fs_) - ref[tr][ib]))
            if np.mean(e) < best[0]: best = (np.mean(e), alpha)
        q = QuantileRegressor(quantile=0.5, alpha=best[1], solver="highs").fit((Ftr - fm) / fs_, ref[tr] - base[tr])
        res["median_reg"][te] = base[te] + q.predict((Fte - fm) / fs_)
        # --- physiological evidence-gated blending of raw and shrunk estimates
        zt = (np.abs(base[tr] - ref[tr]) < np.abs(sh_tr - ref[tr])).astype(int)          # label used on training folds only
        bestc = (1e9, 1.0)
        for C in (0.03, 0.3, 3.0):
            e = []
            for f in sorted(set(fold[tr])):
                ia, ib = np.where(fold[tr] != f)[0], np.where(fold[tr] == f)[0]
                if 0 < zt[ia].sum() < len(ia):
                    lg = LogisticRegression(C=C, max_iter=500).fit((Ftr[ia] - fm) / fs_, zt[ia]); pb = lg.predict_proba((Ftr[ib] - fm) / fs_)[:, 1]
                    e += list(np.abs(pb * base[tr][ib] + (1 - pb) * sh_tr[ib] - ref[tr][ib]))
            if e and np.mean(e) < bestc[0]: bestc = (np.mean(e), C)
        lg = LogisticRegression(C=bestc[1], max_iter=500).fit((Ftr - fm) / fs_, zt)
        # inner OOF gate probabilities on training rows to choose the hard threshold honestly
        pg_tr = np.zeros(len(tr))
        for f in sorted(set(fold[tr])):
            ia, ib = np.where(fold[tr] != f)[0], np.where(fold[tr] == f)[0]
            pg_tr[ib] = LogisticRegression(C=bestc[1], max_iter=500).fit((Ftr[ia] - fm) / fs_, zt[ia]).predict_proba((Ftr[ib] - fm) / fs_)[:, 1]
        th = min(np.arange(0.3, 0.95, 0.05), key=lambda t: mae(np.where(pg_tr >= t, base[tr], sh_tr), ref[tr]))
        pg_te = lg.predict_proba((Fte - fm) / fs_)[:, 1]
        res["gated_soft"][te] = pg_te * base[te] + (1 - pg_te) * sh_te
        res["gated_hard"][te] = np.where(pg_te >= th, base[te], sh_te)
        # --- complementary existing estimator: V3 expected-error selection (+ fixed shrinkage), convex blend
        hp = inner_hp("risk", X, M, fr, ref, fold, tr)
        RB_tr = oof_pred("risk", X, M, fr, ref, fold, tr, hp); mdl = fit_sel("risk", X[tr], M[tr], fr[tr], ref[tr], hp); RB_te = pred_sel(mdl, X[te], M[te])
        s_tr, _ = choose("risk", RB_tr, M[tr], fr[tr]); s_te, _ = choose("risk", RB_te, M[te], fr[te])
        ss_tr, ss_te = c_tr * s_tr + (1 - c_tr) * mu, c_te * s_te + (1 - c_te) * mu
        al = min(np.linspace(0, 1, 21), key=lambda a: mae(a * sh_tr + (1 - a) * ss_tr, ref[tr]))
        res["blend_sel"][te] = al * sh_te + (1 - al) * ss_te; res["sel_fixed"][te] = ss_te; res["sel_raw"][te] = s_te
        params[int(of)] = dict(mu=mu, sd=sd, conf_thr_theta=float(g[0]), conf_thr_k=float(g[1]), pwl=[float(x) for x in p], median_reg_alpha=best[1], gate_C=bestc[1], gate_hard_threshold=float(th), blend_alpha=float(al))
    names = {"fixed": "fixed shrinkage (fold-fitted re-implementation)", "conf_thr": "confidence-threshold shrinkage", "pwl": "constrained piecewise-linear calibration of raw",
             "median_reg": "regularised conditional median regression (residual, linear)", "gated_soft": "evidence-gated raw/shrunk blending (soft)",
             "gated_hard": "evidence-gated raw/shrunk blending (hard threshold)", "blend_sel": "convex blend: fixed-shrunk + V3 selection-shrunk"}
    for k, v in names.items():
        out[v] = res[k]
    out["V3 expected-error selection (raw, reference)"] = res["sel_raw"]
    rows = []
    for name, est in out.items():
        m = hr_metrics(est, ref, groups=groups, n_boot=2000)
        d = paired_mae_difference(np.abs(repo_final - ref), np.abs(est - ref), groups, n_boot=2000)
        e = np.abs(est - ref); r = dict(model_variant=name, n=n, mae=m["mae"], mae_lo=m["mae_ci_lo"], mae_hi=m["mae_ci_hi"], rmse=m["rmse"], pearson=m["pearson"], bias=m["bias"],
                                        loa_lo=m["loa_lo"], loa_hi=m["loa_hi"], within5=m["within5_pct"], within10=m["within10_pct"], coverage=m["coverage"],
                                        gain_vs_baseline=d["diff"], gain_lo=d["ci_lo"], gain_hi=d["ci_hi"])
        for lab, lo, hi in BINS:
            s = (ref >= lo) & (ref < hi); r[f"mae_{lab}"] = e[s].mean(); r[f"n_{lab}"] = int(s.sum())
        rows.append(r)
    S = pd.DataFrame(rows).round(3); S.to_csv(RES / "corrections_metrics.csv", index=False)
    pd.DataFrame([dict(model_variant=k, video_id=vids[i], subject=groups[i], fold=int(fold[i]), ref=float(ref[i]), est=float(v[i])) for k, v in out.items() for i in range(n)]).to_csv(RES / "corrections_predictions.csv", index=False)
    json.dump(params, open(RES / "corrections_fold_params.json", "w"), indent=1)
    # ------------------------------------------------ paired-error analysis and diagnostic oracle among EXISTING predictions
    v2 = pd.read_csv(REPO / "results/SpectraPhys_V2/predictions.csv"); v2 = v2[v2.model_variant == "gradient-boosted trees ranker (depth 3)"].set_index("video_id").est
    v3 = pd.read_csv(REPO / "results/SpectraPhys_V3/predictions_phase5_6.csv"); v3 = v3[v3.model_variant == "selection: expected-error minimisation (argmin predicted |error|)"].set_index("video_id").est
    P = pd.DataFrame({"raw": base, "fixed_shrunk": repo_final, "v2_gbt": v2.reindex(vids).values, "v3_expected_error": v3.reindex(vids).values}, index=vids)
    Err = (P.sub(ref, axis=0)).abs(); Err.to_csv(RES / "paired_abs_errors.csv")
    ana = [f"MAE: {Err.mean().round(2).to_dict()}", f"abs-error correlation:\n{Err.corr().round(2).to_string()}"]
    for r in (2, 3, 4):
        for sub in itertools.combinations(P.columns, r):
            o = Err[list(sub)].min(1)
            ana.append(f"oracle of {sub}: MAE {o.mean():.2f}")
    ana.append(f"winner share (lowest error, ties split): {(Err.eq(Err.min(1), axis=0).div(Err.eq(Err.min(1), axis=0).sum(1), axis=0).mean()).round(2).to_dict()}")
    Path(RES / "paired_error_analysis.txt").write_text("\n".join(ana))
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print("\n".join(ana))
    print(S[["model_variant", "mae", "mae_lo", "mae_hi", "rmse", "pearson", "gain_vs_baseline", "gain_lo", "gain_hi"]].to_string(index=False))
    print(S[["model_variant"] + [f"mae_{l}" for l, _, _ in BINS]].to_string(index=False)); print({l: int(((ref >= lo) & (ref < hi)).sum()) for l, lo, hi in BINS})


if __name__ == "__main__":
    main()
