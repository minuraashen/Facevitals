#!/usr/bin/env python3
"""Evaluate a trained RepPhys-SSM experiment: neural branch, classical branch, spectral fusion, Bayesian tracking.

Hybrid hyper-parameters are selected on the VALIDATION split only; the held-out test split is read once for
the final numbers. Recording-level metrics with subject-cluster bootstrap CIs, subgroup tables, accuracy-vs-
coverage, accuracy-vs-observation-duration and negative controls are written to results/<name>/.
"""
from __future__ import annotations

import argparse
import itertools
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
from dsp.classical import ClassicalBranch, textbook_baselines
from utils.hybrid import HybridConfig, aggregate, hybrid_recording
from utils.metrics import accuracy_vs_coverage, age_group, hr_metrics, hr_range, paired_mae_difference, subgroup_metrics
from utils.pipeline import load_model, make_windows, split_table
from utils.training import aggregate_recordings, bpm_grid, predict_windows

VARIANTS = ["neural", "classical", "fused", "tracked"]


def classical_for(table: pd.DataFrame, cdir: Path, cache_out: Path, causal: bool = True) -> dict:
    cache_out.mkdir(parents=True, exist_ok=True)
    out, br = {}, ClassicalBranch()
    for v in table.video_id:
        f = cache_out / f"{v}_{'c' if causal else 'o'}.npz"
        if f.exists():
            d = np.load(f)
            out[v] = {k: d[k] for k in d.files}
            out[v]["clip_hr"] = float(out[v]["clip_hr"])
            continue
        d = np.load(cdir / f"{v}.npz")
        r = br.process({k: d[k] for k in ("t", "rgb", "cnt", "motion")}, causal=causal)
        slim = dict(t=r["t"], grid=r["grid"], spectra=r["spectra"], quality=r["quality"], clip_hr=r["clip_hr"], t0=float(d["t"][0]))
        np.savez_compressed(f, **slim)
        out[v] = slim
    return out


def neural_pass(model, cfg, table, cdir, split, device, stride, control=None, x_transform=None):
    ds, store = make_windows(cfg, table, cdir, split, stride)
    bpm = bpm_grid(cfg["data"]["bpm_lo"], cfg["data"]["bpm_hi"], cfg["data"]["bpm_step"], device)
    df_w, specs = predict_windows(model, ds, device, bpm, cfg["data"]["fs"], control=control, x_transform=x_transform)
    return ds, df_w, specs, bpm.cpu().numpy()


def recordings(ds, df_w, specs, bpm_np, classical: dict | None, hcfg: HybridConfig, win_s: float) -> pd.DataFrame:
    rows = []
    for vid, g in df_w.groupby("vid"):
        r = ds.tab.iloc[vid]
        S = specs[g.index.values]
        out = hybrid_recording(S, bpm_np, g["start"].values + win_s, g["q_mean"].values, g["speed"].values,
                               classical.get(r.video_id) if classical else None, hcfg,
                               t0=0.0 if not classical or r.video_id not in classical else 0.0)
        rows.append(dict(video_id=r.video_id, hr_ref=r.pr_bpm, subject=r.split_group, group=r.group, skin_tone=r.skin_tone,
                         age=r.age, sex=r.sex, condition=r.condition, task=r.task, n_windows=len(g),
                         est_neural=out["neural"], est_classical=out["classical"], est_fused=out["fused"],
                         est_tracked=out["tracked"], confidence=out["conf"], classical_ok=out["classical_ok"]))
    return pd.DataFrame(rows)


def with_t0(classical: dict, cdir: Path) -> dict:
    """Classical window-end times are on the cache's absolute clock; shift to start-of-video time."""
    out = {}
    for v, r in classical.items():
        r = dict(r)
        r["t"] = r["t"] - float(r["t0"])
        out[v] = r
    return out


def calibrate(ds, df_w, specs, bpm_np, classical, win_s) -> tuple[HybridConfig, pd.DataFrame]:
    rows, best = [], (1e9, None)
    for beta, sig, kap, agg in itertools.product([0.0, 2.0, 4.0, 8.0], [2.0, 3.0, 5.0], [0.5, 1.0, 2.0], ["median", "mean"]):
        h = HybridConfig(beta=beta, tracker_sigma_bpm=sig, tracker_kappa=kap, aggregator=agg)
        rec = recordings(ds, df_w, specs, bpm_np, classical, h, win_s)
        m = {v: hr_metrics(rec[f"est_{v}"].values, rec.hr_ref.values, n_boot=0)["mae"] for v in ("fused", "tracked")}
        rows.append(dict(beta=beta, sigma=sig, kappa=kap, agg=agg, **{f"val_mae_{k}": v for k, v in m.items()}))
        if m["tracked"] < best[0]:
            best = (m["tracked"], h)
    return best[1], pd.DataFrame(rows)


def evaluate_experiment(exp: Path, out: Path, ckpt: str = "best.pt", stride: float = 1.0, device=None,
                        use_classical: bool = True, calibrate_on_val: bool = True, n_boot: int = 2000, quick: bool = False) -> dict:
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out.mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load(open(exp / "training_config.yaml"))
    table, cdir = split_table(cfg)
    model, mcfg, st = load_model(exp / ckpt, device)
    win_s = cfg["data"]["win_s"]
    res = {}
    classical = {}
    if use_classical:
        classical = with_t0(classical_for(table[table.split.isin(["val", "test"])], cdir, REPO / "cache" / "classical" / cdir.name), cdir)
    # --- validation: neural windows + calibration of the hybrid hyper-parameters
    dsv, dfv, Sv, bpm_np = neural_pass(model, cfg, table, cdir, "val", device, stride)
    if calibrate_on_val and use_classical:
        hcfg, calib = calibrate(dsv, dfv, Sv, bpm_np, classical, win_s)
        calib.to_csv(out / "hybrid_calibration_val.csv", index=False)
    else:
        hcfg = HybridConfig(use_classical=use_classical)
    json.dump(hcfg.__dict__, open(out / "hybrid_config.json", "w"), indent=1)
    recv = recordings(dsv, dfv, Sv, bpm_np, classical, hcfg, win_s)
    recv.to_csv(out / "recordings_val.csv", index=False)
    # --- test (read once)
    dst, dft, St, _ = neural_pass(model, cfg, table, cdir, "test", device, stride)
    rec = recordings(dst, dft, St, bpm_np, classical, hcfg, win_s)
    rec["tracking_quality"] = pd.qcut(rec.confidence.rank(method="first"), 3, labels=["low", "mid", "high"])
    rec.to_csv(out / "recordings_test.csv", index=False)
    rows = []
    for split, r in (("val", recv), ("test", rec)):
        for v in VARIANTS:
            if v == "classical" and not use_classical:
                continue
            m = hr_metrics(r[f"est_{v}"].values, r.hr_ref.values, groups=r.subject.values, n_boot=n_boot if split == "test" else 0)
            rows.append(dict(split=split, variant=v, **m))
    mt = pd.DataFrame(rows)
    mt.to_csv(out / "metrics.csv", index=False)
    res["metrics"] = mt
    # --- test-only extras
    best_v = "tracked" if use_classical else "neural"
    rec["abs_err"] = (rec[f"est_{best_v}"] - rec.hr_ref).abs()
    rec["age_group"] = age_group(rec.age.values)
    rec["elderly_60"] = np.where(rec.age >= 60, "60+", "<60")
    rec["hr_range"] = hr_range(rec.hr_ref.values)
    sub = subgroup_metrics(rec, f"est_{best_v}", "hr_ref", "subject", by=["group", "skin_tone", "sex", "age_group", "elderly_60", "condition", "task", "hr_range", "tracking_quality"], n_boot=500)
    sub.to_csv(out / "subgroup_test.csv", index=False)
    res["subgroup"] = sub
    acc_cov = accuracy_vs_coverage(rec[f"est_{best_v}"].values, rec.hr_ref.values, rec.confidence.values)
    acc_cov.to_csv(out / "accuracy_vs_coverage_test.csv", index=False)
    # negative controls (neural branch, test): temporal shuffle and static frame must not recover the label
    ctrl = {}
    for c in ("shuffle", "static"):
        ds_c, dfc, Sc, _ = neural_pass(model, cfg, table, cdir, "test", device, 4.0, control=c)
        rc = aggregate_recordings(dfc, Sc, ds_c.tab, bpm_np)
        ctrl[c] = hr_metrics(rc.hr_est.values, rc.hr_ref.values, groups=rc.subject.values, n_boot=0)
    rng = np.random.default_rng(0)
    ch = [np.abs(rec.est_neural.values - rng.permutation(rec.hr_ref.values)).mean() for _ in range(500)]
    ctrl["shuffled_label_chance_mae"] = dict(mean=float(np.mean(ch)), p2_5=float(np.percentile(ch, 2.5)))
    json.dump(ctrl, open(out / "negative_controls.json", "w"), indent=1, default=float)
    res["controls"] = ctrl
    # accuracy vs observation duration (neural branch, windows with end <= D seconds)
    dur = []
    for D in (10, 15, 20, 25, 30, 40):
        est = []
        for vid, g in dft.groupby("vid"):
            keep = (g["start"].values + win_s) <= D + 1e-6
            if keep.sum() == 0:
                est.append((dst.tab.iloc[vid].pr_bpm, np.nan, dst.tab.iloc[vid].split_group)); continue
            S = St[g.index.values[keep]]
            est.append((dst.tab.iloc[vid].pr_bpm, aggregate(S, g["q_mean"].values[keep] * S.max(1), bpm_np), dst.tab.iloc[vid].split_group))
        e = pd.DataFrame(est, columns=["ref", "est", "grp"])
        m = hr_metrics(e.est.values, e.ref.values, groups=e.grp.values, n_boot=300)
        dur.append(dict(duration_s=D, mae=m["mae"], ci_lo=m["mae_ci_lo"], ci_hi=m["mae_ci_hi"], coverage=m["coverage"]))
    pd.DataFrame(dur).to_csv(out / "accuracy_vs_duration_test.csv", index=False)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp-dir", required=True)
    ap.add_argument("--ckpt", default="best.pt")
    ap.add_argument("--out", help="default results/<exp name>")
    ap.add_argument("--stride", type=float, default=1.0)
    ap.add_argument("--no-classical", action="store_true")
    a = ap.parse_args()
    exp = Path(a.exp_dir)
    out = Path(a.out) if a.out else REPO / "results" / exp.name
    t0 = time.time()
    r = evaluate_experiment(exp, out, a.ckpt, a.stride, use_classical=not a.no_classical)
    cols = ["split", "variant", "n_covered", "coverage", "mae", "mae_ci_lo", "mae_ci_hi", "rmse", "pearson", "within5_pct", "within10_pct"]
    print(r["metrics"][cols].round(2).to_string(index=False))
    print("negative controls (neural, test): shuffle MAE %.2f | static MAE %.2f | shuffled-label chance %.2f" % (
        r["controls"]["shuffle"]["mae"], r["controls"]["static"]["mae"], r["controls"]["shuffled_label_chance_mae"]["mean"]))
    print(f"results in {out}  ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
