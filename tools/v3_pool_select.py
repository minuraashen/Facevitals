#!/usr/bin/env python3
"""V3 Phase 4: cost-aware estimator-variant selection for the candidate pool (238 train+validation recordings).

Per variant: candidate-oracle MAE / recall (top-3 peaks of its clip spectrum), measured cost, complementary contribution
(leave-one-out and forward selection). Selection is repeated inside each outer fold using training folds only.
Comparison pools with the same number of candidates: uniformly random frequencies and uniformly spaced frequencies."""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import find_peaks

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from spectraphys.fastrepo import estimate_variants
from tools.v4_estimators import ESTIMATORS
from datasets.metadata import build_split_table, load_manifest

EST = REPO / "cache" / "RepPhys_V4" / "estimators"
RES = REPO / "results" / "SpectraPhys_V3"
NAMES = list(ESTIMATORS)
MERGE = 4.0


def top_peaks(s, grid, k=3, sep=6.0):
    idx, _ = find_peaks(s, distance=max(int(sep / (grid[1] - grid[0])), 1))
    if len(idx) == 0:
        idx = np.array([int(np.argmax(s))])
    return grid[idx[np.argsort(-s[idx])][:k]]


def merge(freqs, tol=MERGE):
    f = np.sort(np.asarray(freqs, float))
    if len(f) == 0:
        return f
    g = np.concatenate([[0], np.cumsum(np.diff(f) > tol)])
    return np.array([f[g == i].mean() for i in range(g[-1] + 1)])


def main():
    RES.mkdir(parents=True, exist_ok=True)
    meta = build_split_table(load_manifest()); meta = meta[meta.split != "test"].reset_index(drop=True)
    cand = {}                                                                     # vid -> variant -> peaks
    for v in meta.video_id:
        z = np.load(EST / f"{v}.npz"); grid = z["grid"]; d = {}
        for n in NAMES:
            if f"{n}__spec" in z.files:
                P = z[f"{n}__spec"]; P = P / np.maximum(P.sum(1, keepdims=True), 1e-12); s = P.mean(0)
                d[n] = top_peaks(s / s.sum(), grid)
        cand[v] = d
    ref = meta.pr_bpm.values; fold = meta.fold.values; vids = meta.video_id.tolist()

    def pool(v, subset):
        return merge(np.concatenate([cand[v][n] for n in subset if n in cand[v]]))

    def stats(idx, subset):
        e = np.array([np.abs(pool(vids[i], subset) - ref[i]).min() for i in idx])
        nc = np.mean([len(pool(vids[i], subset)) for i in idx])
        return dict(oracle_mae=e.mean(), recall3=(e <= 3).mean(), recall5=(e <= 5).mean(), recall10=(e <= 10).mean(), mean_candidates=nc)

    allidx = np.arange(len(vids))
    # ---- cost: standalone and marginal (shared graph, single thread) on 20 recordings
    cfg, _, _ = load_frozen()
    sel = [str(REPO / "cache/traces/base" / f"{v}.npz") for v in vids[::12][:20]]
    trs = [load_traces(p) for p in sel]
    def timeit(variants):
        for tr in trs[:3]: estimate_variants(tr, cfg.back, variants)
        t = []
        for tr in trs:
            a = time.perf_counter(); estimate_variants(tr, cfg.back, variants); t.append((time.perf_counter() - a) * 1e3)
        return float(np.median(t))
    base_cost = timeit({"base8": ESTIMATORS["base8"]})
    cost = {n: timeit({"base8": ESTIMATORS["base8"], n: ESTIMATORS[n]}) - base_cost if n != "base8" else base_cost for n in NAMES}
    full_cost = timeit(ESTIMATORS)
    rows = []
    for n in NAMES:
        s = stats(allidx, [n])
        loo = stats(allidx, [m for m in NAMES if m != n])
        rows.append(dict(variant=n, marginal_cost_ms=cost[n], **s, loo_oracle_mae=loo["oracle_mae"], loo_delta=loo["oracle_mae"] - stats(allidx, NAMES)["oracle_mae"]))
    V = pd.DataFrame(rows).round(3); V.to_csv(RES / "phase4_variant_table.csv", index=False)
    full = stats(allidx, NAMES)
    print(f"all-ten pool: oracle {full['oracle_mae']:.2f}, recall5 {100*full['recall5']:.0f}%, {full['mean_candidates']:.1f} candidates, cost {full_cost:.0f} ms")
    print(V.to_string(index=False))
    # ---- forward selection (base8 mandatory because it is HR_base), inside each outer fold on training recordings only
    def greedy(idx, kmax=5):
        chosen = ["base8"]; hist = [stats(idx, chosen)["oracle_mae"]]
        while len(chosen) < kmax:
            best = min((n for n in NAMES if n not in chosen), key=lambda n: stats(idx, chosen + [n])["oracle_mae"])
            chosen.append(best); hist.append(stats(idx, chosen)["oracle_mae"])
        return chosen, hist
    nested = {k: [] for k in range(1, 6)}; orders = []
    for of in sorted(set(fold)):
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
        order, _ = greedy(tr); orders.append(order)
        for k in range(1, 6):
            nested[k].append((te, stats(te, order[:k])))
    order_all, hist_all = greedy(allidx)
    rows = []
    for k in range(1, 6):
        mae = np.mean(np.concatenate([[np.abs(pool(vids[i], orders[j][:k]) - ref[i]).min() for i in nested[k][j][0]] for j in range(5)]))
        ss = stats(allidx, order_all[:k])
        cst = timeit({n: ESTIMATORS[n] for n in order_all[:k]})
        rows.append(dict(n_variants=k, variants_all_data_greedy="+".join(order_all[:k]), oracle_mae_all_data=ss["oracle_mae"], recall3=ss["recall3"], recall5=ss["recall5"], recall10=ss["recall10"],
                         mean_candidates=ss["mean_candidates"], oracle_mae_nested_heldout=mae, cost_ms=cst))
    G = pd.DataFrame(rows).round(3); G.to_csv(RES / "phase4_forward_selection.csv", index=False)
    print(G.to_string(index=False)); print("fold-wise greedy orders (training folds only):"); [print("  ", o) for o in orders]
    # ---- information content: random and uniformly spaced candidate pools with the same count
    rng = np.random.default_rng(0)
    rows = []
    for k in range(1, 6):
        nc = G.loc[G.n_variants == k, "mean_candidates"].iloc[0]; m = int(round(nc))
        rnd = np.mean([np.abs(rng.uniform(42, 180, m) - r).min() for r in ref for _ in range(20)])
        uni = np.mean([np.abs(np.linspace(42, 180, m) - r).min() for r in ref])
        rows.append(dict(n_variants=k, candidates=m, physiological_oracle=G.loc[G.n_variants == k, "oracle_mae_all_data"].iloc[0], random_pool_oracle=rnd, uniform_pool_oracle=uni))
    I = pd.DataFrame(rows).round(3); I.to_csv(RES / "phase4_information_content.csv", index=False)
    print(I.to_string(index=False))
    json.dump(dict(order_all_data=order_all, fold_orders=orders, full_cost_ms=full_cost, base_cost_ms=base_cost), open(RES / "phase4_selection.json", "w"), indent=1)


if __name__ == "__main__":
    main()
