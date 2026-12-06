#!/usr/bin/env python3
"""E0-E9 for SpectraPhys-Lite with nested patient-wise cross-validation on the 238 train+validation recordings.

Outer folds = frozen subject-independent folds 0-4 (grouped by patient); hyper-parameters are chosen on inner CV over
the other four folds. The historical test split is not read. Writes all result files under results/SpectraPhys_Lite and
the final (all-data, CV-selected) ranker under checkpoints/SpectraPhys_Lite."""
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
from spectraphys.analysis import FEAT_NAMES
from utils.checkpoints import atomic_save, append_history_csv
from utils.metrics import age_group, hr_metrics, paired_mae_difference, subgroup_metrics

torch.set_num_threads(2)
RES, CK = REPO / "results" / "SpectraPhys_Lite", REPO / "checkpoints" / "SpectraPhys_Lite"
TAU, MAXC = 4.0, 16
iF = {n: i for i, n in enumerate(FEAT_NAMES)}


def load():
    d = pickle.load(open(REPO / "cache" / "SpectraPhys_Lite" / "features.pkl", "rb"))
    rec = [v for v in d["rec"].values() if v["split"] != "test"]
    F = len(FEAT_NAMES)
    X = np.zeros((len(rec), MAXC, F), np.float32); M = np.zeros((len(rec), MAXC), bool); fr = np.zeros((len(rec), MAXC), np.float32)
    for i, v in enumerate(rec):
        k = min(len(v["freqs"]), MAXC); X[i, :k] = v["X"][:k]; M[i, :k] = True; fr[i, :k] = v["freqs"][:k]
    return rec, X, M, fr, np.array([v["ref"] for v in rec], np.float32), np.array([v["fold"] for v in rec])


def targets(fr, M, ref):
    d = np.abs(fr - ref[:, None]); d[~M] = 1e9
    t = np.exp(-d / TAU) * M
    return (t / np.maximum(t.sum(1, keepdims=True), 1e-12)).astype(np.float32), d.min(1) <= 12


def hr_w(ref):
    b = np.digitize(ref, [70, 85, 100, 120]); c = np.bincount(b, minlength=5).astype(float)
    w = 1 / np.maximum(c[b], 1); return np.minimum(w / w.mean(), 3.0).astype(np.float32)


class Net(nn.Module):
    def __init__(self, F, kind, drop=0.1):
        super().__init__()
        self.net = nn.Linear(F, 1) if kind == "linear" else nn.Sequential(nn.Linear(F, 32), nn.ReLU(), nn.Dropout(drop), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))

    def forward(self, x, m):
        return self.net(x).squeeze(-1).masked_fill(~m, -1e9)


def fit(X, M, fr, ref, kind, wd, epochs, lam, mask, seed=0, hist=None):
    torch.manual_seed(seed)
    T, ok = targets(fr, M, ref)
    mu, sd = X[M].mean(0), X[M].std(0) + 1e-6
    Xs = torch.tensor((X - mu) / sd) * torch.tensor(M)[..., None] * torch.tensor(mask)
    m, t, f = torch.tensor(M), torch.tensor(T), torch.tensor(fr)
    w = torch.tensor(hr_w(ref) * ok); r = torch.tensor(ref)
    net = Net(X.shape[2], kind)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02 if kind == "linear" else 0.01, weight_decay=wd)
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        lg = net(Xs, m); lp = torch.log_softmax(lg, 1)
        loss = (-(t * lp).sum(1) * w).sum() / w.sum().clamp_min(1)
        if lam > 0:
            est = (lp.exp() * f).sum(1)                     # expected HR; Huber on a /10 scale
            loss = loss + lam * (nn.functional.huber_loss(est / 10, r / 10, delta=1.0, reduction="none") * w).sum() / w.sum().clamp_min(1)
        loss.backward(); opt.step()
        if hist is not None:
            hist.append(float(loss))
    net.eval()
    return dict(net=net, mu=mu, sd=sd, mask=mask)


def probs(mdl, X, M):
    Xs = torch.tensor((X - mdl["mu"]) / mdl["sd"]) * torch.tensor(M)[..., None] * torch.tensor(mdl["mask"])
    with torch.no_grad():
        return torch.softmax(mdl["net"](Xs, torch.tensor(M)), 1).numpy()


def pick(p, fr, interp=False):
    j = p.argmax(1); n = np.arange(len(p)); est = fr[n, j]
    if interp:                                              # posterior-weighted mean of candidates within +-6 BPM of the argmax
        near = (np.abs(fr - est[:, None]) <= 6) * (p > 0)
        est = (near * p * fr).sum(1) / np.maximum((near * p).sum(1), 1e-12)
    return est


GRIDS = {"linear": [dict(wd=w, epochs=300, lam=l) for w in (1e-3, 1e-2, 1e-1) for l in (0.0, 0.3)],
         "mlp": [dict(wd=w, epochs=e, lam=l) for w in (1e-3, 1e-2) for e in (100, 300) for l in (0.0, 0.3)]}


def inner_select(kind, X, M, fr, ref, fold, idx, folds, mask):
    best = (1e9, None)
    for hp in GRIDS[kind]:
        err = []
        for f in folds:
            tr, va = idx[fold[idx] != f], idx[fold[idx] == f]
            mdl = fit(X[tr], M[tr], fr[tr], ref[tr], kind, mask=mask, **hp)
            err += list(np.abs(pick(probs(mdl, X[va], M[va]), fr[va]) - ref[va]))
        if np.mean(err) < best[0]:
            best = (np.mean(err), hp)
    return best[1]


def deterministic_J(X, M, fr, params):
    a, b, g, l = params
    s = a * X[..., iF["peak_power"]] + b * X[..., iF["coherence"]] + g * (X[..., iF["fundamental"]] + X[..., iF["harm2"]] - X[..., iF["half_freq"]]) - l * X[..., iF["motion_coh"]]
    return np.where(M, s, -1e9)


def run_deterministic(X, M, fr, ref, fold):
    sel, grid = np.zeros(len(ref)), list(itertools.product((0, .5, 1, 2), repeat=4))
    chosen = []
    for of in sorted(set(fold)):
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
        best = min(grid, key=lambda p: np.abs(fr[tr][np.arange(len(tr)), deterministic_J(X[tr], M[tr], fr[tr], p).argmax(1)] - ref[tr]).mean() if sum(p) > 0 else 1e9)
        chosen.append(dict(outer_fold=int(of), alpha=best[0], beta=best[1], gamma=best[2], lam=best[3]))
        sel[te] = fr[te][np.arange(len(te)), deterministic_J(X[te], M[te], fr[te], best).argmax(1)]
    return sel, chosen


def run_learned(kind, X, M, fr, ref, fold, mask, interp=False):
    sel, conf, hps = np.zeros(len(ref)), np.zeros(len(ref)), []
    for of in sorted(set(fold)):
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
        hp = inner_select(kind, X, M, fr, ref, fold, tr, sorted(set(fold) - {of}), mask)
        hps.append(dict(outer_fold=int(of), **hp))
        p = np.mean([probs(fit(X[tr], M[tr], fr[tr], ref[tr], kind, mask=mask, seed=s, **hp), X[te], M[te]) for s in range(3)], 0)
        sel[te], conf[te] = pick(p, fr[te], interp), p.max(1)
    return sel, conf, hps


def main():
    t0 = time.time()
    RES.mkdir(parents=True, exist_ok=True); CK.mkdir(parents=True, exist_ok=True)
    rec, X, M, fr, ref, fold = load()
    groups = np.array([v["group_id"] for v in rec]); vids = [v["video_id"] for v in rec]
    full = np.ones(len(FEAT_NAMES), np.float32); nofreq = full.copy(); nofreq[iF["freq"]] = 0
    out, confs, hp_all = {}, {}, {}
    cm = np.zeros(len(ref))                                          # E0: constant = mean of the training folds
    for of in set(fold):
        cm[fold == of] = ref[fold != of].mean()
    out["E0 constant HR (training-fold mean)"] = cm
    prev = pd.read_csv(RES.parent / "RepPhys_V4" / "ranker_cv_recordings.csv")
    fz = prev[prev.model_variant.str.startswith("frozen_v3_raw")].set_index("video_id").est
    out["E1 existing repo classical pipeline (raw, physics only)"] = np.array([fz.get(v, np.nan) for v in vids])
    for k in ("pos", "chrom", "omit", "multi", "harmonic", "autocorr"):
        out[f"E2-E5 single estimator: {k}"] = np.array([v["hr_est"][k] for v in rec])
    out["E6 candidate oracle (diagnostic, not deployable)"] = fr[np.arange(len(ref)), np.abs(fr - ref[:, None]).argmin(1) if False else np.where(M, np.abs(fr - ref[:, None]), 1e9).argmin(1)]
    sel, ch = run_deterministic(X, M, fr, ref, fold); out["E7 deterministic J(f) scoring"] = sel; hp_all["deterministic"] = ch
    for kind, name in (("linear", "E8 linear ranker"), ("mlp", "E9 tiny MLP ranker (16-32-16-1)")):
        for mask, tag in ((full, ""), (nofreq, " [no candidate-frequency feature]")):
            sel, conf, hps = run_learned(kind, X, M, fr, ref, fold, mask)
            out[name + tag] = sel; confs[name + tag] = conf; hp_all[name + tag] = hps
            print(name + tag, "MAE %.2f" % np.abs(sel - ref).mean(), flush=True)
        sel, conf, _ = run_learned(kind, X, M, fr, ref, fold, full, interp=True)
        out[name + " + local posterior interpolation"] = sel
    rows, summ = [], []
    for name, est in out.items():
        ok = np.isfinite(est)
        m = hr_metrics(est, ref, groups=groups, n_boot=2000)
        summ.append(dict(model_variant=name, n=len(ref), n_covered=int(ok.sum()), **{k: m[k] for k in ("mae", "mae_ci_lo", "mae_ci_hi", "rmse", "pearson", "spearman", "mape_pct", "bias", "error_sd", "loa_lo", "loa_hi", "within3_pct", "within5_pct", "within10_pct", "coverage")}))
        for i, v in enumerate(rec):
            rows.append(dict(model_variant=name, video_id=v["video_id"], subject=v["group_id"], fold=int(fold[i]), cohort=v["cohort"], skin_tone=v["skin_tone"], age=v["age"],
                             light=v["light"], ref=float(ref[i]), est=float(est[i])))
    S = pd.DataFrame(summ).round(3)
    S.to_csv(RES / "HR_metrics.csv", index=False); S.to_csv(RES / "ablation_results.csv", index=False)
    P = pd.DataFrame(rows); P.to_csv(RES / "predictions.csv", index=False)
    # ---- choose the final model: simplest whose paired MAE improvement over the simpler one is significant (patient bootstrap)
    ladder = ["E7 deterministic J(f) scoring", "E8 linear ranker", "E9 tiny MLP ranker (16-32-16-1)"]
    chosen = ladder[0]
    for nxt in ladder[1:]:
        d = paired_mae_difference(np.abs(out[chosen] - ref), np.abs(out[nxt] - ref), groups)
        print(f"{nxt} vs {chosen}: dMAE {d['diff']:+.2f} [{d['ci_lo']:+.2f},{d['ci_hi']:+.2f}]")
        if d["ci_lo"] > 0:           # diff = mean(err_chosen - err_next): positive = the more complex model is better
            chosen = nxt
    print("CV-selected model:", chosen)
    # ---- subgroup metrics for the selected model, with the exhaustive-partition consistency check
    cp = P[P.model_variant == chosen].copy()
    cp["age_group"] = age_group(cp.age.values); cp["abs_err"] = (cp.est - cp.ref).abs()
    SG = subgroup_metrics(cp, "est", "ref", "subject", by=["cohort", "skin_tone", "age_group", "light"], n_boot=300)
    SG.insert(0, "model_variant", chosen); SG.to_csv(RES / "subgroup_metrics.csv", index=False)
    chk = {c: float((cp.groupby(c, dropna=False).abs_err.agg(["mean", "count"]).eval("mean*count").sum()) / len(cp)) for c in ("cohort", "skin_tone", "age_group")}
    print("subgroup weighted-MAE reproduces overall MAE %.3f:" % cp.abs_err.mean(), {k: round(v, 3) for k, v in chk.items()})
    # ---- final deployable ranker: all 238 recordings, CV-selected hyper-parameters (mode over outer folds), 3 seeds
    kind = {"E8 linear ranker": "linear", "E9 tiny MLP ranker (16-32-16-1)": "mlp"}.get(chosen)
    cfg = dict(model_variant=chosen, features=FEAT_NAMES, tau=TAU, selection="nested patient-wise CV (frozen folds 0-4)", spconfig="spectraphys.pipeline.SPConfig defaults")
    if kind:
        hp = pd.DataFrame(hp_all[chosen]).drop(columns="outer_fold").mode().iloc[0].to_dict()
        hp = dict(wd=float(hp["wd"]), epochs=int(hp["epochs"]), lam=float(hp["lam"]))
        hist = []
        mdl = fit(X, M, fr, ref, kind, mask=full, seed=0, hist=hist, **hp)
        for e, l in enumerate(hist):
            append_history_csv(RES / "training_history.csv", dict(epoch=e, loss=l))
        sd = {k: v.detach().numpy() for k, v in mdl["net"].state_dict().items()}
        np.savez(CK / "ranker_weights.npz", **sd)
        np.savez(CK / "feature_scaler.npz", mu=mdl["mu"], sd=mdl["sd"], mask=mdl["mask"])
        atomic_save(dict(model=mdl["net"].state_dict(), config=cfg, hp=hp), CK / "best.pt"); atomic_save(dict(model=mdl["net"].state_dict(), config=cfg, hp=hp, epoch=hp["epochs"]), CK / "latest.pt")
        cfg["hyperparameters"] = hp
        cfg["n_trainable_parameters"] = int(sum(p.numel() for p in mdl["net"].parameters()))
    yaml.safe_dump(cfg, open(CK / "best_config.yaml", "w"))
    pd.DataFrame([dict(video_id=v["video_id"], subject=v["group_id"], cohort=v["cohort"], fold=int(f), split="train" if f != 0 else "val") for v, f in zip(rec, fold)]).to_csv(CK / "subject_split.csv", index=False)
    json.dump(hp_all, open(RES / "ranker_hyperparameters.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(S[["model_variant", "n_covered", "mae", "mae_ci_lo", "mae_ci_hi", "rmse", "pearson", "within5_pct", "within10_pct"]].to_string(index=False))
    print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
