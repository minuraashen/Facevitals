#!/usr/bin/env python3
"""SpectraPhys V3 Phases 5-6: expected-error candidate selection and adaptive prior correction, nested patient-wise CV.

Outer folds = frozen subject-independent folds 0-4 (238 train+validation recordings; the historical test split is not read).
Every prior statistic (mean/SD of reference HR), calibrator, shrinkage parameter and median-regression model is fitted
on the TRAINING folds only; quantities used to fit corrections (selected HR and predicted risk) are inner out-of-fold
predictions, so the correction never sees a prediction made by a model that was trained on the same recording."""
from __future__ import annotations

import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals.quality import fit as fit_cal
from utils.metrics import age_group, hr_metrics, paired_mae_difference, subgroup_metrics

RES = REPO / "results" / "SpectraPhys_V3"
MAXC = 16
GRID = np.arange(40, 180.5, 0.5)


def load():
    d = pickle.load(open(REPO / "cache" / "SpectraPhys_V3" / "pool3.pkl", "rb"))
    rec = [v for v in d["rec"].values() if v["split"] != "test"]
    F = len(d["feats"])
    X = np.zeros((len(rec), MAXC, F), np.float32); M = np.zeros((len(rec), MAXC), bool); fr = np.zeros((len(rec), MAXC), np.float32)
    bi = np.zeros(len(rec), int)
    for i, v in enumerate(rec):
        k = len(v["freqs"]); assert k <= MAXC
        X[i, :k], M[i, :k], fr[i, :k], bi[i] = v["X"], True, v["freqs"], v["base_idx"]
        assert abs(v["freqs"][v["base_idx"]] - v["base_hr"]) < 1e-3
    clips = pd.read_csv(REPO / "outputs" / "eval" / "cv_round1_clips.csv").set_index("video_id")
    vids = [v["video_id"] for v in rec]
    cal_feats = clips.loc[vids, ["peak_mass_raw", "win_consistency", "motion_s"]].to_dict("records")     # label-free repo features
    return d["feats"], rec, X, M, fr, np.array([v["ref"] for v in rec], np.float32), np.array([v["fold"] for v in rec]), bi, cal_feats, clips.loc[vids, "hr_final_oof"].values


# ------------------------------------------------------------------ selection models (pointwise GBT on candidates)
def gbt(it, l2, loss="squared_error", q=None, depth=3, seed=0):
    kw = dict(quantile=q) if loss == "quantile" else {}
    return HistGradientBoostingRegressor(loss=loss, max_depth=depth, max_iter=it, learning_rate=0.08, l2_regularization=l2, min_samples_leaf=8, random_state=seed, **kw)


def target(kind, fr, ref):
    d = np.abs(fr - ref[:, None])
    return np.exp(-d / 4.0) if kind == "rank" else np.minimum(d, 40.0)


def fit_sel(kind, X, M, fr, ref, hp, seed=0):
    rows = M.reshape(-1)
    return gbt(hp[0], hp[1], seed=seed).fit(X.reshape(-1, X.shape[2])[rows], target(kind, fr, ref).reshape(-1)[rows])


def pred_sel(model, X, M):
    s = model.predict(X.reshape(-1, X.shape[2])).reshape(X.shape[:2])
    return s


def choose(kind, s, M, fr):
    s = np.where(M, s, -1e9 if kind == "rank" else 1e9)
    j = s.argmax(1) if kind == "rank" else s.argmin(1)
    return fr[np.arange(len(fr)), j], j


HP = [(it, l2) for it in (40, 80, 150) for l2 in (1.0, 10.0)]


def inner_hp(kind, X, M, fr, ref, fold, idx):
    best = (1e9, None)
    for hp in HP:
        err = []
        for f in sorted(set(fold[idx])):
            tr, va = idx[fold[idx] != f], idx[fold[idx] == f]
            mdl = fit_sel(kind, X[tr], M[tr], fr[tr], ref[tr], hp)
            sel, _ = choose(kind, pred_sel(mdl, X[va], M[va]), M[va], fr[va]); err += list(np.abs(sel - ref[va]))
        if np.mean(err) < best[0]:
            best = (np.mean(err), hp)
    return best[1]


def oof_pred(kind, X, M, fr, ref, fold, idx, hp):
    out = np.zeros(X[idx].shape[:2])
    for f in sorted(set(fold[idx])):
        tr, va = np.where(fold[idx] != f)[0], np.where(fold[idx] == f)[0]
        out[va] = pred_sel(fit_sel(kind, X[idx[tr]], M[idx[tr]], fr[idx[tr]], ref[idx[tr]], hp), X[idx[va]], M[idx[va]])
    return out


# ------------------------------------------------------------------ adaptive prior corrections
def gauss(x, m, s):
    return np.exp(-0.5 * ((x - m) / s) ** 2) / s


def post_gauss(sel, risk, mu, sd, s0, s1):
    sig = s0 + s1 * risk
    w1, w2 = 1 / sig ** 2, 1 / sd ** 2
    return (sel * w1 + mu * w2) / (w1 + w2)


def post_multi(fr, M, risk, mu, sd, tau, s0, s1, stat="mean"):
    n = len(fr); out = np.zeros(n)
    z = np.where(M, -risk / tau, -1e9); p = np.exp(z - z.max(1, keepdims=True)); p /= p.sum(1, keepdims=True)
    prior = gauss(GRID, mu, sd)
    for i in range(n):
        comp = (p[i][:, None] * gauss(GRID[None], fr[i][:, None], (s0 + s1 * risk[i])[:, None])).sum(0) * prior
        comp = comp / comp.sum()
        out[i] = (comp * GRID).sum() if stat == "mean" else GRID[np.searchsorted(np.cumsum(comp), 0.5)]
    return out


def mae(a, b):
    return float(np.abs(a - b).mean())


def correct_fold(sel_tr, risk_tr, ref_tr, base_tr, Ftr, sel_te, risk_te, base_te, Fte, mu, sd, conf_te, fr_tr, M_tr, RB_tr, fr_te, M_te, RB_te):
    """Fit every correction on the training fold (inner-OOF inputs) and apply to the test fold. Returns dict name -> estimates."""
    o = {}
    o["raw selection (no prior)"] = sel_te
    o["fixed shrinkage (existing rule: conf*sel + (1-conf)*mu)"] = conf_te * sel_te + (1 - conf_te) * mu
    best = min(((a, b) for a in (0.1, 0.2, 0.4, 0.8) for b in (3, 5, 8, 12, 16, 20)),
               key=lambda p: mae(1 / (1 + np.exp(p[0] * (risk_tr - p[1]))) * sel_tr + (1 - 1 / (1 + np.exp(p[0] * (risk_tr - p[1])))) * mu, ref_tr))
    w = 1 / (1 + np.exp(best[0] * (risk_te - best[1])))
    o["quality-dependent shrinkage (w = sigmoid(-a(risk-b)))"] = w * sel_te + (1 - w) * mu
    Xq = lambda s, r, b, F: np.column_stack([s, r, s - b, np.abs(s - b), F])
    q = gbt(60, 5.0, "quantile", 0.5, depth=2).fit(Xq(sel_tr, risk_tr, base_tr, Ftr), ref_tr)
    o["robust conditional median regression (GBT, q=0.5)"] = q.predict(Xq(sel_te, risk_te, base_te, Fte))
    bg = min(((s0, s1) for s0 in (2, 4, 6, 8, 12) for s1 in (0, 0.5, 1, 2)), key=lambda p: mae(post_gauss(sel_tr, risk_tr, mu, sd, *p), ref_tr))
    o["Gaussian posterior mean (sigma = s0 + s1*risk)"] = post_gauss(sel_te, risk_te, mu, sd, *bg)
    cand = list(itertools.product((2.0, 4.0, 8.0), (2, 4, 8), (0, 1)))
    bm = min(cand, key=lambda p: mae(post_multi(fr_tr, M_tr, RB_tr, mu, sd, *p), ref_tr))
    o["multimodal spectral posterior, mean"] = post_multi(fr_te, M_te, RB_te, mu, sd, *bm)
    o["multimodal spectral posterior, median"] = post_multi(fr_te, M_te, RB_te, mu, sd, *bm, stat="median")
    qr = gbt(60, 5.0, "quantile", 0.5, depth=2).fit(np.column_stack([sel_tr - base_tr, risk_tr, Ftr]), ref_tr - base_tr)
    o["baseline-anchored residual correction (GBT median)"] = base_te + qr.predict(np.column_stack([sel_te - base_te, risk_te, Fte]))
    return o, dict(shrink_a=best[0], shrink_b=best[1], gauss_s0=bg[0], gauss_s1=bg[1], multi_tau=bm[0], multi_s0=bm[1], multi_s1=bm[2])


def main():
    t0 = time.time(); RES.mkdir(parents=True, exist_ok=True)
    feats, rec, X, M, fr, ref, fold, bi, calf, repo_final = load()
    n = len(ref); groups = np.array([v["group_id"] for v in rec]); vids = [v["video_id"] for v in rec]
    base = fr[np.arange(n), bi]
    ixf = {f: i for i, f in enumerate(feats)}
    keyf = [ixf[k] for k in ("rel_base8", "persist", "stability", "n_agree", "coh", "motion_pow", "base_peak_mass")]
    out, params = {}, {}
    out["E1 existing repository pipeline raw (HR_base)"] = base
    out["existing prior-shrunk estimator (repository OOF)"] = repo_final
    out["E0 constant HR = training-fold mean"] = np.zeros(n)
    sels = {k: np.zeros(n) for k in ("rank", "risk", "shuf", "det", "logit")}
    for k in ("rank_risk_sel", "risk_at_sel"):
        sels[k] = np.zeros(n)
    corr = {}
    for of in sorted(set(fold)):
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
        assert of not in set(fold[tr])
        mu, sd = float(ref[tr].mean()), float(ref[tr].std())
        out["E0 constant HR = training-fold mean"][te] = mu
        hpA, hpB = inner_hp("rank", X, M, fr, ref, fold, tr), inner_hp("risk", X, M, fr, ref, fold, tr)
        params[int(of)] = dict(hp_rank=hpA, hp_risk=hpB, mu=mu, sd=sd)
        # inner OOF predictions for the training recordings, final models for the test fold
        PA_tr, RB_tr = oof_pred("rank", X, M, fr, ref, fold, tr, hpA), oof_pred("risk", X, M, fr, ref, fold, tr, hpB)
        mA, mB = fit_sel("rank", X[tr], M[tr], fr[tr], ref[tr], hpA), fit_sel("risk", X[tr], M[tr], fr[tr], ref[tr], hpB)
        PA_te, RB_te = pred_sel(mA, X[te], M[te]), pred_sel(mB, X[te], M[te])
        selA_te, _ = choose("rank", PA_te, M[te], fr[te]); selB_te, jB = choose("risk", RB_te, M[te], fr[te])
        selA_tr, _ = choose("rank", PA_tr, M[tr], fr[tr]); selB_tr, jBtr = choose("risk", RB_tr, M[tr], fr[tr])
        sels["rank"][te], sels["risk"][te] = selA_te, selB_te
        # negative control: expected-error model trained on shuffled candidate features
        rng = np.random.default_rng(of); perm = rng.permutation(len(tr))
        mS = fit_sel("risk", X[tr][perm], M[tr], fr[tr], ref[tr], hpB)
        sels["shuf"][te], _ = choose("risk", pred_sel(mS, X[te], M[te]), M[te], fr[te])
        # calibrator of the existing rule, fitted on the training folds only
        okc = (np.abs(base[tr] - ref[tr]) <= 10)
        cal = fit_cal([calf[i] for i in tr], okc, l2=1.0, tol_bpm=10.0, features=("peak_mass_raw", "win_consistency", "motion_s"))
        conf_te = cal.predict([calf[i] for i in te])
        conf_te = np.asarray(conf_te).reshape(-1)
        risk_tr, risk_te = RB_tr[np.arange(len(tr)), jBtr], RB_te[np.arange(len(te)), jB]
        o, p = correct_fold(selB_tr, risk_tr, ref[tr], base[tr], X[tr][np.arange(len(tr)), jBtr][:, keyf], selB_te, risk_te, base[te], X[te][np.arange(len(te)), jB][:, keyf],
                            mu, sd, conf_te, fr[tr], M[tr], RB_tr, fr[te], M[te], RB_te)
        for k, v in o.items():
            corr.setdefault("risk-min selection + " + k, np.zeros(n))[te] = v
        # existing fixed rule applied to the baseline estimate, refitted inside the fold (consistency check of the 9.98 figure)
        corr.setdefault("existing fixed shrinkage on HR_base (re-implemented, fold-fitted)", np.zeros(n))[te] = conf_te * base[te] + (1 - conf_te) * mu
        # GBT ranking + adaptive prior: A selection with B's risk at the chosen candidate
        jA_tr = np.where(M[tr], PA_tr, -1e9).argmax(1); jA_te = np.where(M[te], PA_te, -1e9).argmax(1)
        rA_tr, rA_te = RB_tr[np.arange(len(tr)), jA_tr], RB_te[np.arange(len(te)), jA_te]
        oA, _ = correct_fold(selA_tr, rA_tr, ref[tr], base[tr], X[tr][np.arange(len(tr)), jA_tr][:, keyf], selA_te, rA_te, base[te], X[te][np.arange(len(te)), jA_te][:, keyf],
                             mu, sd, conf_te, fr[tr], M[tr], RB_tr, fr[te], M[te], RB_te)
        key = "quality-dependent shrinkage (w = sigmoid(-a(risk-b)))"
        corr.setdefault("GBT-rank selection + quality-dependent shrinkage", np.zeros(n))[te] = oA[key]
        # negative control: adaptive shrinkage with the risk shuffled across test recordings (no information)
        sh = rng.permutation(len(te))
        w = 1 / (1 + np.exp(p["shrink_a"] * (risk_te[sh] - p["shrink_b"])))
        corr.setdefault("NEG CONTROL: quality shrinkage with shuffled risk", np.zeros(n))[te] = w * selB_te + (1 - w) * mu
        params[int(of)].update(p)
    out["E7 deterministic ranking"] = None
    out["selection: GBT relevance ranking (argmax)"] = sels["rank"]
    out["selection: expected-error minimisation (argmin predicted |error|)"] = sels["risk"]
    out["NEG CONTROL: expected-error model trained on shuffled features"] = sels["shuf"]
    del out["E7 deterministic ranking"]
    out.update(corr)
    rows, preds = [], []
    best_rows = {}
    for name, est in out.items():
        m = hr_metrics(est, ref, groups=groups, n_boot=2000)
        d_raw = paired_mae_difference(np.abs(base - ref), np.abs(est - ref), groups, n_boot=2000)
        d_sh = paired_mae_difference(np.abs(repo_final - ref), np.abs(est - ref), groups, n_boot=2000)
        e = np.abs(est - ref)
        rows.append(dict(model_variant=name, n=n, **{k: m[k] for k in ("mae", "mae_ci_lo", "mae_ci_hi", "rmse", "pearson", "spearman", "mape_pct", "bias", "error_sd", "loa_lo", "loa_hi", "within3_pct", "within5_pct", "within10_pct", "coverage")},
                         gain_vs_raw=d_raw["diff"], gain_vs_raw_lo=d_raw["ci_lo"], gain_vs_raw_hi=d_raw["ci_hi"], gain_vs_shrunk=d_sh["diff"], gain_vs_shrunk_lo=d_sh["ci_lo"], gain_vs_shrunk_hi=d_sh["ci_hi"],
                         mae_ref_lt60=e[ref < 60].mean(), mae_ref_60_80=e[(ref >= 60) & (ref < 80)].mean(), mae_ref_80_100=e[(ref >= 80) & (ref < 100)].mean(), mae_ref_100_120=e[(ref >= 100) & (ref < 120)].mean(), mae_ref_ge120=e[ref >= 120].mean()))
        for i, v in enumerate(rec):
            preds.append(dict(model_variant=name, video_id=v["video_id"], subject=v["group_id"], fold=int(fold[i]), cohort=v["cohort"], skin_tone=v["skin_tone"], age=v["age"], light=v["light"], ref=float(ref[i]), est=float(est[i])))
    S = pd.DataFrame(rows).round(3); S.to_csv(RES / "HR_metrics_phase5_6.csv", index=False)
    pd.DataFrame(preds).to_csv(RES / "predictions_phase5_6.csv", index=False)
    json.dump(params, open(RES / "phase5_6_fold_params.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 80)
    print(S[["model_variant", "mae", "mae_ci_lo", "mae_ci_hi", "rmse", "pearson", "within5_pct", "gain_vs_raw", "gain_vs_raw_lo", "gain_vs_raw_hi", "gain_vs_shrunk", "gain_vs_shrunk_lo", "gain_vs_shrunk_hi"]].to_string(index=False))
    print(S[["model_variant", "mae_ref_lt60", "mae_ref_60_80", "mae_ref_80_100", "mae_ref_100_120", "mae_ref_ge120"]].to_string(index=False))
    print(f"counts by HR bin: <60 {int((ref<60).sum())}, 60-80 {int(((ref>=60)&(ref<80)).sum())}, 80-100 {int(((ref>=80)&(ref<100)).sum())}, 100-120 {int(((ref>=100)&(ref<120)).sum())}, >=120 {int((ref>=120).sum())}")
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
