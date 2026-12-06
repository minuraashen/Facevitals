#!/usr/bin/env python3
"""SpectraPhys V2 Phases 3-4: corrected candidate ranking (deterministic, logistic, pairwise LTR, gradient-boosted trees,
tiny MLP) and baseline-anchored confidence gating, with nested patient-wise CV on the 238 train+validation recordings.

Leakage rules enforced by assertions: scaler and model fitted on training folds only; hyper-parameters and the gating
threshold chosen on inner CV over the training folds only (outer-fold labels are never read before prediction)."""
from __future__ import annotations

import itertools
import json
import pickle
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import LogisticRegression
from spectraphys.rank import Net, fit, hr_w, pick, probs, targets
from utils.checkpoints import atomic_save
from utils.metrics import age_group, hr_metrics, paired_mae_difference, subgroup_metrics

torch.set_num_threads(2)
RES, CK = REPO / "results" / "SpectraPhys_V2", REPO / "checkpoints" / "SpectraPhys_V2"
MAXC = 24


def load():
    d = pickle.load(open(REPO / "cache" / "SpectraPhys_V2" / "pool.pkl", "rb"))
    feats = d["feats"]
    rec = [v for v in d["rec"].values() if v["split"] != "test"]
    X = np.zeros((len(rec), MAXC, len(feats)), np.float32); M = np.zeros((len(rec), MAXC), bool); fr = np.zeros((len(rec), MAXC), np.float32)
    bi = np.zeros(len(rec), int)
    for i, v in enumerate(rec):
        k = len(v["freqs"]); assert k <= MAXC, (v["video_id"], k)
        X[i, :k], M[i, :k], fr[i, :k], bi[i] = v["X"], True, v["freqs"], v["base_idx"]
        assert abs(v["freqs"][v["base_idx"]] - v["base_hr"]) < 1e-3        # base candidate really is the repository estimate
    return feats, rec, X, M, fr, np.array([v["ref"] for v in rec], np.float32), np.array([v["fold"] for v in rec]), bi


# ---------------------------------------------------------------- rankers (each returns candidate probabilities [n, MAXC])
def fit_predict(kind, Xtr, Mtr, ftr, rtr, Xte, Mte, mask, hp, seed=0):
    if kind in ("linear", "mlp"):
        mdl = fit(Xtr, Mtr, ftr, rtr, kind, hp["wd"], hp["epochs"], hp.get("lam", 0.0), mask, seed)
        return probs(mdl, Xte, Mte)
    mu, sd = Xtr[Mtr].mean(0), Xtr[Mtr].std(0) + 1e-6                       # scaler fitted on TRAINING rows only
    A = lambda X, M: ((X - mu) / sd) * mask
    if kind == "pairwise":
        torch.manual_seed(seed)
        Xs, m = torch.tensor(A(Xtr, Mtr)) * torch.tensor(Mtr)[..., None], torch.tensor(Mtr)
        err = torch.tensor(np.where(Mtr, np.abs(ftr - rtr[:, None]), 1e3))
        net = nn.Linear(Xtr.shape[2], 1); opt = torch.optim.AdamW(net.parameters(), lr=0.02, weight_decay=hp["wd"])
        better = ((err[:, :, None] + 2.0) < err[:, None, :]) & m[:, :, None] & m[:, None, :]          # i better than j by > 2 BPM
        w = torch.tensor(hr_w(rtr))[:, None, None]
        for _ in range(hp["epochs"]):
            opt.zero_grad(); s = net(Xs).squeeze(-1)
            loss = (nn.functional.softplus(-(s[:, :, None] - s[:, None, :])) * better * w).sum() / (better * w).sum().clamp_min(1.0)
            loss.backward(); opt.step()
        with torch.no_grad():
            s = net(torch.tensor(A(Xte, Mte)) * torch.tensor(Mte)[..., None]).squeeze(-1).masked_fill(~torch.tensor(Mte), -1e9)
        return torch.softmax(s, 1).numpy()
    if kind == "gbt":
        rows = Mtr.reshape(-1)
        y = np.exp(-np.abs(ftr - rtr[:, None]) / 4.0).reshape(-1)[rows]
        g = HistGradientBoostingRegressor(max_depth=3, max_iter=hp["epochs"], learning_rate=0.08, l2_regularization=hp["wd"], random_state=seed)
        g.fit(A(Xtr, Mtr).reshape(-1, Xtr.shape[2])[rows], y)
        s = g.predict(A(Xte, Mte).reshape(-1, Xte.shape[2])).reshape(len(Xte), -1)
        s = np.where(Mte, s, -1e9)
        return np.exp((s - s.max(1, keepdims=True)) * 8) / np.exp((s - s.max(1, keepdims=True)) * 8).sum(1, keepdims=True)
    raise ValueError(kind)


GRID = {"linear": [dict(wd=w, epochs=300, lam=0.0) for w in (1e-3, 1e-2, 1e-1)],
        "mlp": [dict(wd=w, epochs=e, lam=0.0) for w in (1e-2, 1e-1) for e in (100, 300)],
        "pairwise": [dict(wd=w, epochs=200) for w in (1e-3, 1e-2, 1e-1)],
        "gbt": [dict(wd=w, epochs=e) for w in (1.0, 10.0) for e in (40, 80)]}


def inner_select(kind, X, M, fr, ref, fold, idx, mask):
    best = (1e9, None)
    for hp in GRID[kind]:
        err = []
        for f in sorted(set(fold[idx])):
            tr, va = idx[fold[idx] != f], idx[fold[idx] == f]
            p = fit_predict(kind, X[tr], M[tr], fr[tr], ref[tr], X[va], M[va], mask, hp)
            err += list(np.abs(pick(p, fr[va]) - ref[va]))
        if np.mean(err) < best[0]:
            best = (np.mean(err), hp)
    return best[1]


def det_scores(X, M, feats):
    ix = {n: i for i, n in enumerate(feats)}
    s = (X[..., ix["peak_power"]] + X[..., ix["coherence"]] + X[..., ix["fundamental"]] + X[..., ix["harm2"]] - X[..., ix["half_freq"]]
         - X[..., ix["motion_coh"]] + X[..., ix["rel_base8"]] + X[..., ix["persist"]] + X[..., ix["n_agree_repo"]] + 0.5 * X[..., ix["stability"]])
    return np.where(M, s, -1e9)


def oof_probs(kind, X, M, fr, ref, fold, idx, mask, hp):
    """Out-of-fold candidate probabilities for the recordings idx (inner CV over their own folds)."""
    P = np.zeros((len(idx), X.shape[1]))
    for f in sorted(set(fold[idx])):
        tr, va = np.where(fold[idx] != f)[0], np.where(fold[idx] == f)[0]
        P[va] = fit_predict(kind, X[idx[tr]], M[idx[tr]], fr[idx[tr]], ref[idx[tr]], X[idx[va]], M[idx[va]], mask, hp)
    return P


def gate_feats(P, fr, bi, X, feats):
    ix = {n: i for i, n in enumerate(feats)}
    n = np.arange(len(P)); j = P.argmax(1)
    pa, pb = P[n, j], P[n, bi]
    f = np.stack([pa, pb, np.log((pa + 1e-6) / (pb + 1e-6)), np.abs(fr[n, j] - fr[n, bi]) / 10.0,
                  X[n, j, ix["peak_power"]], X[n, j, ix["coherence"]], X[n, j, ix["n_agree_repo"]], X[n, j, ix["stability"]], X[n, bi, ix["base_peak_mass"]]], 1)
    return f, j


def run_gated(kind, X, M, fr, ref, fold, bi, mask, hps, feats):
    """Baseline-anchored gating. Returns (final estimates, stats, ungated estimates)."""
    n = len(ref); final, ungated = np.zeros(n), np.zeros(n); stats = []
    for of in sorted(set(fold)):
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
        assert of not in set(fold[tr])
        hp = hps[of]
        Ptr = oof_probs(kind, X, M, fr, ref, fold, tr, mask, hp)                              # inner OOF ranker probabilities
        Gtr, jtr = gate_feats(Ptr, fr[tr], bi[tr], X[tr], feats)
        alt, base = fr[tr][np.arange(len(tr)), jtr], fr[tr][np.arange(len(tr)), bi[tr]]
        y = (np.abs(alt - ref[tr]) < np.abs(base - ref[tr]) - 1.0).astype(int)
        mu, sd = Gtr.mean(0), Gtr.std(0) + 1e-6
        clf = LogisticRegression(C=0.3, max_iter=500).fit((Gtr - mu) / sd, y) if 0 < y.sum() < len(y) else None
        pr = clf.predict_proba((Gtr - mu) / sd)[:, 1] if clf else np.zeros(len(tr))
        best = (1e9, 1.1)
        for th in np.linspace(0.3, 0.9, 13):                                                  # threshold from training OOF only
            e = np.where(pr >= th, alt, base); m = np.abs(e - ref[tr]).mean()
            if m < best[0]:
                best = (m, th)
        p = np.mean([fit_predict(kind, X[tr], M[tr], fr[tr], ref[tr], X[te], M[te], mask, hp, seed=s) for s in range(3)], 0)
        Gte, jte = gate_feats(p, fr[te], bi[te], X[te], feats)
        a2, b2 = fr[te][np.arange(len(te)), jte], fr[te][np.arange(len(te)), bi[te]]
        pg = clf.predict_proba((Gte - mu) / sd)[:, 1] if clf else np.zeros(len(te))
        final[te], ungated[te] = np.where(pg >= best[1], a2, b2), a2
        stats.append(dict(outer_fold=int(of), threshold=float(best[1])))
    return final, stats, ungated


def correction_stats(final, base, ref):
    ch = np.abs(final - base) > 0.5
    eb, ef = np.abs(base - ref), np.abs(final - ref)
    return dict(correction_rate=float(ch.mean()), improved=float((ch & (ef < eb - 0.5)).sum()), harmful=float((ch & (ef > eb + 0.5)).sum()),
                neutral=float((ch & (np.abs(ef - eb) <= 0.5)).sum()), mean_correction_bpm=float(np.abs(final - base)[ch].mean()) if ch.any() else 0.0,
                n_corrected=int(ch.sum()))


def main():
    t0 = time.time(); RES.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
    feats, rec, X, M, fr, ref, fold, bi = load()
    n = len(ref); groups = np.array([v["group_id"] for v in rec])
    ix = {f: i for i, f in enumerate(feats)}
    mask = np.ones(len(feats), np.float32); mask[ix["freq"]] = 0                    # no candidate-frequency (population-prior) feature
    mask_f = np.ones(len(feats), np.float32)
    base = fr[np.arange(n), bi]
    assert np.allclose(np.where(M, np.abs(fr - ref[:, None]), 1e9).min(1), [np.abs(v["freqs"] - v["ref"]).min() for v in rec], atol=1e-4)   # labels match recordings
    out = {"E1 existing repository pipeline (HR_base)": base}
    rng = np.random.default_rng(0)
    out["random candidate (reference, not a method)"] = np.array([fr[i][rng.choice(np.where(M[i])[0])] for i in range(n)])
    out["oracle (diagnostic, not deployable)"] = fr[np.arange(n), np.where(M, np.abs(fr - ref[:, None]), 1e9).argmin(1)]
    out["deterministic quality ranking"] = fr[np.arange(n), det_scores(X, M, feats).argmax(1)]
    hps_all, confs, probs_cv = {}, {}, {}
    for kind, label in (("linear", "regularized logistic ranking"), ("pairwise", "pairwise learning-to-rank (linear)"),
                        ("gbt", "gradient-boosted trees ranker (depth 3)"), ("mlp", "tiny MLP ranker (51-32-16-1)")):
        for mk, tag in ((mask, ""), (mask_f, " [+candidate frequency]")):
            if kind in ("gbt", "pairwise") and tag:
                continue
            est, hps, P = np.zeros(n), {}, np.zeros((n, MAXC))
            for of in sorted(set(fold)):
                tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
                assert of not in set(fold[tr])
                hp = inner_select(kind, X, M, fr, ref, fold, tr, mk); hps[of] = hp
                p = np.mean([fit_predict(kind, X[tr], M[tr], fr[tr], ref[tr], X[te], M[te], mk, hp, seed=s) for s in range(3)], 0)
                est[te] = pick(p, fr[te]); P[te] = p
            out[label + tag] = est; hps_all[label + tag] = {int(k): v for k, v in hps.items()}; probs_cv[label + tag] = P
            print(f"{label + tag}: MAE {np.abs(est - ref).mean():.2f}  (base {np.abs(base - ref).mean():.2f})", flush=True)
    # ---- Phase 4: baseline-anchored gating on the best two learned rankers
    learned = [k for k in out if k.split(" [")[0] in ("regularized logistic ranking", "pairwise learning-to-rank (linear)", "gradient-boosted trees ranker (depth 3)", "tiny MLP ranker (51-32-16-1)") and "[+candidate" not in k]
    best2 = sorted(learned, key=lambda k: np.abs(out[k] - ref).mean())[:2]
    kind_of = {"regularized logistic ranking": "linear", "pairwise learning-to-rank (linear)": "pairwise", "gradient-boosted trees ranker (depth 3)": "gbt", "tiny MLP ranker (51-32-16-1)": "mlp"}
    gate_stats = []
    for name in best2:
        kind = kind_of[name]
        fin, st, ung = run_gated(kind, X, M, fr, ref, fold, bi, mask, {int(k): v for k, v in hps_all[name].items()}, feats)
        out[f"{name} + baseline-anchored gate"] = fin
        gate_stats.append(dict(model_variant=f"{name} + baseline-anchored gate", gate_thresholds=json.dumps(st), **correction_stats(fin, base, ref)))
        gate_stats.append(dict(model_variant=f"{name} (ungated, always take top-ranked)", **correction_stats(ung, base, ref)))
        print(f"{name} + gate: MAE {np.abs(fin - ref).mean():.2f}  ungated {np.abs(ung - ref).mean():.2f}  corrections {correction_stats(fin, base, ref)}", flush=True)
    pd.DataFrame(gate_stats).to_csv(RES / "gating_stats.csv", index=False)
    # ---- metrics, predictions, ablation table
    rows, summ = [], []
    for name, est in out.items():
        m = hr_metrics(est, ref, groups=groups, n_boot=2000)
        summ.append(dict(model_variant=name, n=n, **{k: m[k] for k in ("mae", "mae_ci_lo", "mae_ci_hi", "rmse", "pearson", "spearman", "mape_pct", "bias", "error_sd", "loa_lo", "loa_hi", "within3_pct", "within5_pct", "within10_pct", "coverage")}))
        for i, v in enumerate(rec):
            rows.append(dict(model_variant=name, video_id=v["video_id"], subject=v["group_id"], fold=int(fold[i]), cohort=v["cohort"], skin_tone=v["skin_tone"], age=v["age"], light=v["light"], ref=float(ref[i]), est=float(est[i])))
    S = pd.DataFrame(summ).round(3); S.to_csv(RES / "HR_metrics.csv", index=False); S.to_csv(RES / "ablation_results.csv", index=False)
    P = pd.DataFrame(rows); P.to_csv(RES / "predictions.csv", index=False)
    deploy = [k for k in out if "oracle" not in k and "random" not in k]
    chosen = "E1 existing repository pipeline (HR_base)"
    for k in sorted(deploy, key=lambda k: np.abs(out[k] - ref).mean()):
        if k == chosen:
            break
        d = paired_mae_difference(np.abs(out[chosen] - ref), np.abs(out[k] - ref), groups)
        if d["ci_lo"] > 0:                          # diff = mean(err_baseline - err_candidate) > 0 : candidate is better, CI excludes 0
            chosen = k; break
    best_k = min(deploy, key=lambda k: np.abs(out[k] - ref).mean())
    print("lowest nested-CV MAE:", best_k, "| statistically supported over baseline:", chosen)
    cp = P[P.model_variant == best_k].copy(); cp["age_group"] = age_group(cp.age.values); cp["abs_err"] = (cp.est - cp.ref).abs()
    SG = subgroup_metrics(cp, "est", "ref", "subject", by=["cohort", "skin_tone", "age_group", "light"], n_boot=300); SG.insert(0, "model_variant", best_k)
    SG.to_csv(RES / "subgroup_metrics.csv", index=False)
    chk = {c: round(float(cp.groupby(c, dropna=False).abs_err.agg(["mean", "count"]).eval("mean*count").sum() / len(cp)), 3) for c in ("cohort", "skin_tone", "age_group")}
    print("subgroup weighted MAE reproduces overall %.3f:" % cp.abs_err.mean(), chk)
    json.dump(dict(hyperparameters=hps_all, best_k=best_k, supported=chosen), open(RES / "ranker_hyperparameters.json", "w"), indent=1, default=str)
    pd.set_option("display.width", 230)
    print(S[["model_variant", "mae", "mae_ci_lo", "mae_ci_hi", "rmse", "pearson", "within5_pct", "within10_pct"]].to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
