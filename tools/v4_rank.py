#!/usr/bin/env python3
"""V4: candidate ranking with nested patient-wise cross-validation (train+validation recordings only).

Outer folds = the frozen subject-independent folds 0-4 (grouped by patient). Hyper-parameters are chosen by an inner
CV over the remaining four folds. Each recording is predicted exactly once, by a model that never saw its patient.
The held-out test split is not read. Every output row names the model variant."""
from __future__ import annotations

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from utils.metrics import hr_metrics

torch.set_num_threads(4)
RES = REPO / "results" / "RepPhys_V4"
SIGMA, MAXC = 4.0, 14


def load():
    d = pickle.load(open(REPO / "cache" / "RepPhys_V4" / "candidates.pkl", "rb"))
    rec = [v for v in d["rec"].values() if v["split"] == "train"]
    F = len(d["feats"])
    X = np.zeros((len(rec), MAXC, F), np.float32); M = np.zeros((len(rec), MAXC), bool); fr = np.zeros((len(rec), MAXC), np.float32)
    for i, v in enumerate(rec):
        k = len(v["freqs"]); X[i, :k] = v["X"]; M[i, :k] = True; fr[i, :k] = v["freqs"]
    ref = np.array([v["ref"] for v in rec], np.float32)
    return d["feats"], rec, X, M, fr, ref, np.array([int(v["fold"]) for v in rec])


def targets(fr, M, ref):
    d = np.abs(fr - ref[:, None]); d[~M] = 1e9
    t = np.exp(-0.5 * (d / SIGMA) ** 2) * M
    ok = d.min(1) <= 12
    t = t / np.maximum(t.sum(1, keepdims=True), 1e-12)
    return t.astype(np.float32), ok


def hr_weights(ref):
    bins = np.digitize(ref, [70, 85, 100, 120])
    cnt = np.bincount(bins, minlength=5).astype(float)
    w = 1.0 / np.maximum(cnt[bins], 1)
    w = np.minimum(w / w.mean(), 3.0)
    return w.astype(np.float32)


class Scorer(nn.Module):
    def __init__(self, F, kind, hidden=16, drop=0.1):
        super().__init__()
        self.net = nn.Linear(F, 1) if kind == "logistic" else nn.Sequential(nn.Linear(F, hidden), nn.GELU(), nn.Dropout(drop), nn.Linear(hidden, 1))

    def forward(self, x, m):
        return self.net(x).squeeze(-1).masked_fill(~m, -1e9)


def fit(X, M, T, ok, W, kind, reg, hidden=16, epochs=300, seed=0, balanced=True):
    torch.manual_seed(seed)
    mu, sd = X[M].mean(0), X[M].std(0) + 1e-6
    Xs = torch.tensor((X - mu) / sd) * torch.tensor(M)[..., None]
    m, t = torch.tensor(M), torch.tensor(T)
    w = torch.tensor(W * ok if balanced else ok.astype(np.float32))
    net = Scorer(X.shape[2], kind, hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=0.02 if kind == "logistic" else 0.01, weight_decay=reg)
    for ep in range(epochs):
        net.train(); opt.zero_grad()
        lp = torch.log_softmax(net(Xs, m), 1)
        loss = (-(t * lp).sum(1) * w).sum() / w.sum().clamp_min(1.0)
        loss.backward(); opt.step()
    net.eval()
    return net, mu, sd


def predict(model, X, M):
    net, mu, sd = model
    Xs = torch.tensor((X - mu) / sd) * torch.tensor(M)[..., None]
    with torch.no_grad():
        return torch.softmax(net(Xs, torch.tensor(M)), 1).numpy()


GRIDS = {"logistic": [dict(reg=r) for r in (1e-3, 1e-2, 1e-1, 1.0)],
         "mlp": [dict(reg=r, hidden=h) for r in (1e-2, 1e-1) for h in (8, 16)]}


def cv_select(kind, X, M, fr, ref, fold, idx, inner_folds):
    """Inner CV over the folds in `idx` (training portion of an outer split): returns the best hyper-parameters."""
    best = (1e9, None)
    for hp in GRIDS[kind]:
        errs = []
        for f in inner_folds:
            tr, va = idx[fold[idx] != f], idx[fold[idx] == f]
            T, ok = targets(fr[tr], M[tr], ref[tr])
            mdl = fit(X[tr], M[tr], T, ok, hr_weights(ref[tr]), kind, **hp, epochs=200)
            p = predict(mdl, X[va], M[va])
            errs += list(np.abs(fr[va][np.arange(len(va)), p.argmax(1)] - ref[va]))
        if np.mean(errs) < best[0]:
            best = (np.mean(errs), hp)
    return best[1]


def run_model(kind, X, M, fr, ref, fold, rec):
    sel, conf, hps = np.zeros(len(ref)), np.zeros(len(ref)), []
    for of in sorted(set(fold)):
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
        hp = cv_select(kind, X, M, fr, ref, fold, tr, sorted(set(fold) - {of}))
        hps.append({"outer_fold": int(of), **hp})
        T, ok = targets(fr[tr], M[tr], ref[tr])
        ps = np.mean([predict(fit(X[tr], M[tr], T, ok, hr_weights(ref[tr]), kind, **hp, seed=s), X[te], M[te]) for s in range(3)], 0)
        j = ps.argmax(1)
        sel[te], conf[te] = fr[te][np.arange(len(te)), j], ps.max(1)
    return sel, conf, hps


def main():
    feats, rec, X, M, fr, ref, fold = load()
    groups = np.array([v["group_id"] for v in rec])
    out = {}
    out["frozen_v3_raw (existing pipeline, physics only)"] = np.array([v["base_raw"] for v in rec])
    out["union_top1_by_agreement (deterministic fusion)"] = fr[:, 0]
    # deterministic quality-weighted fusion: argmax of the mean relative peak height over estimators
    rel_idx = [i for i, f in enumerate(feats) if f.startswith("rel_")]
    score = X[:, :, rel_idx].mean(2) + 0.5 * X[:, :, feats.index("persist")]
    score[~M] = -1e9
    out["quality_weighted_fusion (mean rel. height + persistence)"] = fr[np.arange(len(ref)), score.argmax(1)]
    conf_all, hp_all = {}, {}
    for kind in ("logistic", "mlp"):
        sel, conf, hps = run_model(kind, X, M, fr, ref, fold, rec)
        out[f"ranker_{kind} (nested CV)"], conf_all[kind], hp_all[kind] = sel, conf, hps
    rows, summ = [], []
    for name, est in out.items():
        m = hr_metrics(est, ref, groups=groups, n_boot=2000)
        summ.append(dict(model_variant=name, n=len(ref), **{k: m[k] for k in ("mae", "mae_ci_lo", "mae_ci_hi", "rmse", "pearson", "mape_pct", "bias", "loa_lo", "loa_hi", "within5_pct", "within10_pct", "coverage")}))
        for i, v in enumerate(rec):
            rows.append(dict(model_variant=name, video_id=v["video_id"], subject=v["group_id"], fold=int(fold[i]), cohort=v["cohort"], ref=float(ref[i]), est=float(est[i])))
    S = pd.DataFrame(summ).round(2)
    S.to_csv(RES / "ranker_cv_summary.csv", index=False)
    pd.DataFrame(rows).to_csv(RES / "ranker_cv_recordings.csv", index=False)
    json.dump(hp_all, open(RES / "ranker_cv_hyperparameters.json", "w"), indent=1)
    pd.set_option("display.width", 220)
    print(S.to_string(index=False))
    mu = ref.mean(); print("mean-predictor MAE (in-sample mean, reference only): %.2f" % np.abs(ref - mu).mean())


if __name__ == "__main__":
    main()
