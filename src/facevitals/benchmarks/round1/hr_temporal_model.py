"""Experiment 5: small temporal CNN on V4 pooled RGB, clip-level supervision (pre-registered as D37).

    python -m facevitals.benchmarks.round1.hr_temporal_model --workers 14

Every setting (input normalisation, model, loss, early stopping, regularisation grid, folds,
seeds, comparisons, controls, stopping rule) is fixed in docs/DECISIONS.md D37 before results.
SRMC train only (the 192 clips of D36, same outer folds); validation and test are not used.
Raw cached RGB means are never modified: the model-side normalisation is computed on copies.
Labels are targets inside training folds and scoring only; they never enter the inputs.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1.hr_pooling import CANDS
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS, project
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.evaluation import bootstrap_diff_ci, paired_metrics
from facevitals.runtime import apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records

GRID_HZ, MAX_GAP_S, NORM_S, CLIP_PCT = 30.0, 0.2, 1.6, 10.0
CHANNELS, KERNEL, DILATIONS, DROPOUT = 32, 5, (1, 2, 4, 8, 16), 0.1
HUBER_BPM, Y_SCALE, LR, BATCH, MAX_EPOCHS, PATIENCE, INNER_FRAC = 5.0, 15.0, 1e-3, 16, 200, 25, 0.2
WEIGHT_DECAYS = (1e-4, 1e-2)
N_FOLDS, N_REPEATS, SEEDS = 5, 5, (0, 1, 2)
D36_RUN = Path("outputs/benchmarks/hr_readout_model/20261201-234124-srmc-train")
D33_RUN = Path("outputs/benchmarks/hr_pooling/20261201-224818-srmc-train")


# ---------------------------------------------------------------- inputs (model-side transform)
def resample(t: np.ndarray, x: np.ndarray, valid: np.ndarray, hz: float = GRID_HZ,
             max_gap_s: float = MAX_GAP_S) -> tuple[np.ndarray, np.ndarray]:
    """Uniform grid; linear interpolation between valid samples <= max_gap_s apart, else invalid."""
    tv, xv = t[valid], x[valid]
    grid = np.arange(t[0], t[-1] + 1e-9, 1 / hz)
    out, ok = np.zeros((grid.size, x.shape[1])), np.zeros(grid.size, bool)
    if tv.size < 2:
        return out, ok
    j = np.clip(np.searchsorted(tv, grid), 1, tv.size - 1)
    lo, hi = tv[j - 1], tv[j]
    inside = (grid >= tv[0]) & (grid <= tv[-1]) & (hi - lo <= max_gap_s + 1e-9)
    w = np.where(hi > lo, (grid - lo) / np.where(hi > lo, hi - lo, 1), 0)[:, None]
    out[inside] = ((1 - w) * xv[j - 1] + w * xv[j])[inside]
    ok[inside] = True
    return out, ok


def normalise(x: np.ndarray, ok: np.ndarray, hz: float = GRID_HZ) -> np.ndarray:
    """(4, L): per channel x / centred moving mean over valid points - 1, in %, clipped; + mask."""
    n = max(1, round(NORM_S * hz))
    k = np.ones(n)
    m = ok.astype(float)
    num = np.stack([np.convolve(x[:, c] * m, k, "same") for c in range(3)], 1)
    den = np.convolve(m, k, "same")[:, None]
    mean = np.divide(num, den, out=np.zeros_like(num), where=den > 0)
    z = np.divide(x, mean, out=np.zeros_like(x), where=mean > 0) - 1
    z = np.clip(100 * z, -CLIP_PCT, CLIP_PCT)
    z[~ok] = 0
    return np.vstack([z.T, m[None]]).astype(np.float32)


def build_input(job: tuple) -> tuple[str, np.ndarray]:
    cache_file, clip_id = job
    records, _ = load_records(Path(cache_file))
    spec = CANDS["V4"]
    t, x, v = [], [], []
    for r in records:
        o = project(r.obs, spec)
        t.append(r.timestamp_s)
        ok = o is not None and bool(o.valid[0])
        x.append(o.mean_rgb[0] if ok else np.zeros(3))
        v.append(ok)
    t, x, v = np.asarray(t, float), np.asarray(x, float), np.asarray(v, bool)
    g, ok = resample(t, x, v)
    return clip_id, normalise(g, ok)


# ---------------------------------------------------------------- model
def make_model():
    import torch
    from torch import nn

    class Block(nn.Module):
        def __init__(self, d):
            super().__init__()
            self.conv = nn.Conv1d(CHANNELS, CHANNELS, KERNEL, dilation=d, padding=d * (KERNEL - 1) // 2)
            self.drop = nn.Dropout(DROPOUT)

        def forward(self, h, mask):
            return (h + self.drop(torch.relu(self.conv(h)))) * mask

    class TCN(nn.Module):
        def __init__(self):
            super().__init__()
            self.inp = nn.Conv1d(4, CHANNELS, 1)
            self.blocks = nn.ModuleList(Block(d) for d in DILATIONS)
            self.head = nn.Linear(CHANNELS, 1)

        def forward(self, x):  # x: (B, 4, L); channel 3 = validity mask
            mask = x[:, 3:4]
            h = torch.relu(self.inp(x)) * mask
            for b in self.blocks:
                h = b(h, mask)
            pooled = h.sum(-1) / mask.sum(-1).clamp(min=1)
            return self.head(pooled).squeeze(-1)

    return TCN()


def n_params() -> int:
    return sum(p.numel() for p in make_model().parameters() if p.requires_grad)


def _objects(xs: list[np.ndarray]) -> np.ndarray:
    """1-D object array of per-clip arrays (np.array would try to broadcast equal leading dims)."""
    arr = np.empty(len(xs), dtype=object)
    for i, x in enumerate(xs):
        arr[i] = x
    return arr


_DATA: dict = {}


def _data(path: str):
    if path not in _DATA:
        z = np.load(path, allow_pickle=True)
        _DATA[path] = (list(z["x"]), z["y"].astype(np.float32), z["g"])
    return _DATA[path]


def _batch(xs: list[np.ndarray]):
    import torch

    L = max(a.shape[1] for a in xs)
    b = np.zeros((len(xs), 4, L), np.float32)
    for i, a in enumerate(xs):
        b[i, :, : a.shape[1]] = a
    return torch.from_numpy(b)


def _predict(model, xs: list[np.ndarray]) -> np.ndarray:
    import torch

    model.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(xs), 32):
            out.append(model(_batch(xs[i : i + 32])).numpy())
    return np.concatenate(out) if out else np.array([])


def _score(pred: np.ndarray, y: np.ndarray, const: float) -> float:
    """Inner selection score (D37): MAE / constant MAE - r (lower is better)."""
    mae = float(np.mean(np.abs(pred - y)))
    cm = float(np.mean(np.abs(const - y))) or 1.0
    r = float(np.corrcoef(pred, y)[0, 1]) if np.std(pred) > 1e-9 else 0.0
    return mae / cm - (r if np.isfinite(r) else 0.0)


def _disrupt(x: np.ndarray, rng) -> np.ndarray:
    """Permute the valid samples in time (keeps their values and the mask; destroys the order)."""
    z = x.copy()
    idx = np.flatnonzero(x[3] > 0)
    z[:3, idx] = x[:3, rng.permutation(idx)]
    return z


def train_fold(job: dict) -> dict:
    """One outer fold, one seed: grid over weight decay with inner early stopping; test predictions."""
    import torch

    torch.set_num_threads(1)
    xs, y, g = _data(job["data"])
    tr, te = np.asarray(job["train"]), np.asarray(job["test"])
    ytr = y[tr].copy()
    if job["shuffle_labels"]:
        ytr = np.random.default_rng(1000 + job["seed"]).permutation(ytr)
    med = float(np.median(ytr))
    rng = np.random.default_rng(job["inner_seed"])
    groups = np.unique(g[tr])
    inner_groups = rng.choice(groups, max(1, round(INNER_FRAC * groups.size)), replace=False)
    is_in = np.isin(g[tr], inner_groups)
    fit_i, in_i = tr[~is_in], tr[is_in]
    y_fit, y_in = ytr[~is_in], ytr[is_in]
    best = None
    for wd in WEIGHT_DECAYS:
        torch.manual_seed(job["seed"])
        model = make_model()
        opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=wd)
        loss_fn = torch.nn.HuberLoss(delta=HUBER_BPM / Y_SCALE)
        tgt = torch.from_numpy(((y_fit - med) / Y_SCALE).astype(np.float32))
        brng = np.random.default_rng(job["seed"])
        state, s_best, e_best, wait = None, np.inf, 0, 0
        for epoch in range(MAX_EPOCHS):
            model.train()
            order = brng.permutation(len(fit_i))
            for k in range(0, len(order), BATCH):
                b = order[k : k + BATCH]
                opt.zero_grad()
                loss = loss_fn(model(_batch([xs[i] for i in fit_i[b]])), tgt[b])
                loss.backward()
                opt.step()
            p_in = _predict(model, [xs[i] for i in in_i]) * Y_SCALE + med
            s = _score(p_in, y_in, med)
            if s < s_best - 1e-6:
                s_best, e_best, wait = s, epoch, 0
                state = {k: v.detach().clone() for k, v in model.state_dict().items()}
            else:
                wait += 1
                if wait >= PATIENCE:
                    break
        if best is None or s_best < best["score"]:
            model.load_state_dict(state)
            best = {"score": s_best, "epoch": e_best, "wd": wd, "model": model}
    m = best["model"]
    out = {"repeat": job["repeat"], "fold": job["fold"], "seed": job["seed"], "shuffle_labels": job["shuffle_labels"],
           "test": te.tolist(), "pred": (_predict(m, [xs[i] for i in te]) * Y_SCALE + med).tolist(),
           "const": med, "inner_score": best["score"], "best_epoch": best["epoch"], "weight_decay": best["wd"]}
    if job["disrupt"]:
        drng = np.random.default_rng(5000 + job["seed"])
        out["pred_disrupted"] = (_predict(m, [_disrupt(xs[i], drng) for i in te]) * Y_SCALE + med).tolist()
    return out


# ---------------------------------------------------------------- evaluation
def _d27(groups, cand, ref_pred, y, n_boot, seed) -> dict:
    d = {}
    for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r")):
        v, lo, hi = bootstrap_diff_ci(groups, cand, ref_pred, y, metric, n_boot, seed)
        d |= {key: v, f"{key}_lo": lo, f"{key}_hi": hi}
    rows = [{"method": "x", "value": v, "scoring": "common_all", "mae": paired_metrics(p, y)["mae"],
             "pearson_r": paired_metrics(p, y)["pearson_r"],
             "diff_mae_ci_low": 0.0 if v == "ref" else d["d_mae_lo"],
             "diff_mae_ci_high": 0.0 if v == "ref" else d["d_mae_hi"],
             "diff_pearson_r_ci_low": 0.0 if v == "ref" else d["d_r_lo"],
             "diff_pearson_r_ci_high": 0.0 if v == "ref" else d["d_r_hi"]} for v, p in (("ref", ref_pred), ("cand", cand))]
    r = decide(rows, ["ref", "cand"], ["x"])["x"]
    return d | {"chosen": r["chosen"] == "cand", "why": r["why"]}


def _m(p, y) -> dict:
    mt = paired_metrics(p, y)
    return {"mae": mt["mae"], "pearson_r": mt["pearson_r"], "within5_pct": mt["acc_5bpm_pct"], "bias": mt["bias"],
            "slope": float(np.polyfit(y, p, 1)[0]), "pred_sd": float(np.std(p))}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Experiment 5: temporal CNN on V4 RGB (D37).")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/hr_temporal_model"))
    p.add_argument("--workers", type=int, default=14)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    t0 = time.time()
    from sklearn.model_selection import GroupKFold

    cfg = apply_overrides(load_config(a.config), [f"roi.ids={ALL_IDS}"])
    key, _ = frontend_key(cfg)
    feat = pd.read_csv(D36_RUN / "features.csv")  # D36 clip order -> identical outer folds
    oof36 = pd.read_csv(D36_RUN / "oof_predictions.csv").set_index("clip_id").loc[feat.clip_id]
    pool = pd.read_csv(D33_RUN / "per_clip.csv").set_index("clip_id").loc[feat.clip_id]
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-srmc-train")
    out.mkdir(parents=True)
    jobs = [(str(cache_path(a.cache_root, key, c)), c) for c in feat.clip_id]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        built = dict(ex.map(build_input, jobs, chunksize=4))
    xs = [built[c] for c in feat.clip_id]
    y, g = feat.ref.to_numpy(float), feat.group_id.to_numpy()
    data = out / "inputs.npz"  # derived per-clip RGB traces (local outputs only, not for Git)
    np.savez(data, x=_objects(xs), y=y, g=g, clip_id=feat.clip_id.to_numpy())
    print(f"inputs: {len(xs)} clips, median length {np.median([x.shape[1] for x in xs]):.0f} samples, "
          f"valid {100 * np.mean([x[3].mean() for x in xs]):.1f} %; model parameters {n_params()}", file=sys.stderr)

    fold_jobs = []
    for rep in range(N_REPEATS):
        outer = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=a.seed + rep)
        for fold, (tr, te) in enumerate(outer.split(feat, y, g)):
            for seed in SEEDS:
                base = {"data": str(data), "repeat": rep, "fold": fold, "seed": seed, "train": tr.tolist(),
                        "test": te.tolist(), "inner_seed": 10_000 * rep + 100 * fold + seed}
                fold_jobs.append(base | {"shuffle_labels": False, "disrupt": rep == 0})
                if rep == 0:
                    fold_jobs.append(base | {"shuffle_labels": True, "disrupt": False})
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(train_fold, fold_jobs))
    (out / "fold_results.json").write_text(json.dumps(res))

    n = len(y)
    runs = {}
    for r in res:
        k = ("shuffled" if r["shuffle_labels"] else "tcn", r["repeat"], r["seed"])
        runs.setdefault(k, np.full(n, np.nan))[r["test"]] = r["pred"]
        if "pred_disrupted" in r:
            runs.setdefault(("disrupted", r["repeat"], r["seed"]), np.full(n, np.nan))[r["test"]] = r["pred_disrupted"]
    v4, r0 = pool["V4|chrom"].to_numpy(float), pool["R0|chrom"].to_numpy(float)
    ridge, const = oof36["ridge_V4"].to_numpy(float), oof36["constant"].to_numpy(float)
    ok = np.isfinite(v4) & np.isfinite(r0)
    single, comps = [], []
    for (kind, rep, seed), pred in sorted(runs.items()):
        s = ok & np.isfinite(pred)
        row = {"kind": kind, "repeat": rep, "seed": seed, "clips": int(s.sum()), **_m(pred[s], y[s])}
        if kind == "tcn":
            d = _d27(g[s], pred[s], v4[s], y[s], a.n_boot, a.seed)
            row |= {f"vsV4_{k}": v for k, v in d.items()}
            row["vsV4_r_not_lower"] = row["pearson_r"] >= paired_metrics(v4[s], y[s])["pearson_r"]
            row["vsV4_improves"] = bool(d["chosen"] and row["vsV4_r_not_lower"])
        single.append(row)
    single = pd.DataFrame(single)
    # ensemble (15 models; 15x inference cost) and baselines on the common clips
    ens = np.nanmean(np.stack([v for (k, _, _), v in runs.items() if k == "tcn"]), 0)
    s = ok & np.isfinite(ens)
    preds = {"constant (fold median)": const, "unlearned R0-CHROM": r0, "unlearned V4-CHROM": v4,
             "ridge V4 (D36)": ridge, "TCN ensemble of 15": ens}
    summary = [{"predictor": k, "clips": int(s.sum()), **_m(v[s], y[s])} for k, v in preds.items()]
    for k in ("tcn", "shuffled", "disrupted"):
        x = single[single.kind == k]
        if len(x):
            summary.append({"predictor": f"TCN single models [{k}] mean of {len(x)}", "clips": int(x.clips.median()),
                            **{c: float(x[c].mean()) for c in ("mae", "pearson_r", "within5_pct", "bias", "slope",
                                                                "pred_sd")}})
    for name, ref in (("vs unlearned V4-CHROM (primary comparator)", v4), ("vs unlearned R0-CHROM", r0),
                      ("vs ridge V4", ridge)):
        d = _d27(g[s], ens[s], ref[s], y[s], a.n_boot, a.seed)
        comps.append({"comparison": f"TCN ensemble {name}", **d})
    dm = bootstrap_diff_ci(g[s], ens[s], const[s], y[s], "mae", a.n_boot, a.seed)
    comps.append({"comparison": "TCN ensemble vs constant (MAE only)", "d_mae": dm[0], "d_mae_lo": dm[1],
                  "d_mae_hi": dm[2], "chosen": dm[2] < 0})
    tcn = single[single.kind == "tcn"]
    n_imp = int(tcn.vsV4_improves.sum())
    verdict = {"single_models_improving_on_V4_CHROM": f"{n_imp}/{len(tcn)}",
               "primary_passes": n_imp >= 8,
               "stopping_rule": "continue" if n_imp >= 8 else "stop expanding the neural search (D37)"}
    pd.DataFrame(summary).to_csv(out / "summary.csv", index=False)
    single.to_csv(out / "single_models.csv", index=False)
    pd.DataFrame(comps).to_csv(out / "comparisons.csv", index=False)
    pdf = pd.DataFrame({"clip_id": feat.clip_id, "group_id": g, "ref": y, "v4_chrom": v4, "r0_chrom": r0,
                        "ridge_v4": ridge, "constant": const, "tcn_ensemble": ens})
    pdf.to_csv(out / "oof_predictions.csv", index=False)
    hp = pd.DataFrame([{k: r[k] for k in ("repeat", "fold", "seed", "shuffle_labels", "best_epoch", "weight_decay",
                                          "inner_score")} for r in res])
    hp.to_csv(out / "training.csv", index=False)
    (out / "verdict.json").write_text(json.dumps(verdict, indent=2))
    (out / "run_meta.json").write_text(json.dumps(
        {"experiment": "Experiment 5 (D37)", "frontend_key": key, "params": n_params(), "n_clips": n,
         "folds": N_FOLDS, "repeats": N_REPEATS, "seeds": SEEDS, "weight_decays": WEIGHT_DECAYS,
         "d36_run": str(D36_RUN), "d33_run": str(D33_RUN), "criteria": __doc__,
         "elapsed_s": round(time.time() - t0, 1)}, indent=2, default=str))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(summary).round(3).to_string(index=False), file=sys.stderr)
    print("\n" + tcn[["repeat", "seed", "mae", "pearson_r", "slope", "vsV4_d_mae", "vsV4_d_mae_lo", "vsV4_d_mae_hi",
                      "vsV4_d_r", "vsV4_d_r_lo", "vsV4_d_r_hi", "vsV4_improves"]].round(3).to_string(index=False),
          file=sys.stderr)
    print("\n" + pd.DataFrame(comps).round(3).to_string(index=False), file=sys.stderr)
    print("\ntraining: " + hp.groupby("shuffle_labels")[["best_epoch", "weight_decay"]].describe().round(3)
          .to_string(), file=sys.stderr)
    print(f"\nverdict: {verdict}\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
