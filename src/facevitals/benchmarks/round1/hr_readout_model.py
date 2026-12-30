"""Experiment 4: learned clip-level readout from the supplied GT (pre-registered as D36).

    python -m facevitals.benchmarks.round1.hr_readout_model                 # features + grouped CV (SRMC train)
    python -m facevitals.benchmarks.round1.hr_readout_model --features-from <run dir>   # CV only

Feature definitions, model, folds and comparisons are fixed in docs/DECISIONS.md D36 (frozen
before any result). SRMC train only; validation is not used (development evidence), the test
split is never touched. Labels are used as regression targets inside training folds and for
scoring; they never enter feature extraction.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_pooling import CANDS
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS, project
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.evaluation import bootstrap_diff_ci, paired_metrics
from facevitals.rppg.classical import extract_waveform
from facevitals.runtime import SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records
from facevitals.signal.spectrum import band_spectrum

REPS = ["R0", "V4"]
METHODS = ["chrom", "pos"]
PER_METHOD = ["median", "early", "middle", "late", "iqr", "conc", "valid"]
CONC_HW_HZ = 0.1
ALPHAS = np.logspace(-2, 4, 13)
N_FOLDS, N_REPEATS = 5, 5


def feature_names(rep: str) -> list[str]:
    return [f"{rep}_{m}_{f}" for m in METHODS for f in PER_METHOD] + [f"{rep}_disagree"]


def concentration(x: np.ndarray, fs: float, band, f_peak_hz: float) -> float:
    """In-band power within +-CONC_HW_HZ of the reported peak / total in-band power."""
    sp = band_spectrum(x, fs, band)
    if sp is None:
        return float("nan")
    f, p = sp
    tot = p.sum()
    return float(p[np.abs(f - f_peak_hz) <= CONC_HW_HZ].sum() / tot) if tot > 0 else float("nan")


def clip_features(rows: list[dict], t_start: float, t_end: float, rep: str) -> dict:
    """Clip features (D36) from per-update rows {t_mid, method, value, conc, ready}."""
    d = pd.DataFrame(rows)
    out = {}
    span = max(t_end - t_start, 1e-9)
    for m in METHODS:
        x = d[d.method == m] if len(d) else d
        ready = int(x.ready.sum()) if len(x) else 0
        ok = x[x.value.notna()] if len(x) else x
        v = ok.value.to_numpy(float) if len(ok) else np.array([])
        third = np.clip(((ok.t_mid.to_numpy(float) - t_start) / span * 3).astype(int), 0, 2) if len(ok) else []
        f = {"median": np.median(v) if v.size else np.nan,
             "iqr": float(np.subtract(*np.percentile(v, [75, 25]))) if v.size else np.nan,
             "conc": float(np.nanmedian(ok.conc)) if len(ok) and ok.conc.notna().any() else np.nan,
             "valid": v.size / ready if ready else np.nan}
        for k, name in enumerate(("early", "middle", "late")):
            s = v[np.asarray(third) == k] if v.size else v
            f[name] = float(np.median(s)) if s.size else np.nan
        out |= {f"{rep}_{m}_{k}": float(f[k]) for k in PER_METHOD}
    if len(d):
        w = d.pivot_table(index="t_mid", columns="method", values="value", aggfunc="first")
        both = w.dropna() if set(METHODS) <= set(w.columns) else pd.DataFrame()
        out[f"{rep}_disagree"] = float(np.median(np.abs(both.chrom - both.pos))) if len(both) else np.nan
    else:
        out[f"{rep}_disagree"] = np.nan
    return out


def extract_clip(job: tuple) -> dict | None:
    cache_file, cfg, clip = job
    if not Path(cache_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    ts = [r.timestamp_s for r in records]
    out = {"clip_id": clip["clip_id"], "subject_id": clip["subject_id"], "group_id": clip["group_id"],
           "ref": float(clip["hr_bpm"])}
    for rep in REPS:
        spec = CANDS[rep]
        vcfg = apply_overrides(cfg, [f"roi.ids={[o for o, _ in spec]}", f"rppg.methods={METHODS}"]
                               + [f"quality.{k}=null" for k in (cfg.get("quality") or {})])
        stage = SignalStage.from_config(vcfg)
        est = stage.estimator
        rows = []
        for rec in records:
            u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, spec)))
            if u is None:
                continue
            win = stage.buffer.window().window
            ready = win is not None and u.buffer_state == "ready"
            t_mid = float((win.timestamps_s[0] + win.timestamps_s[-1]) / 2) if win is not None else u.output_timestamp_s
            for m in METHODS:
                val, conc = u.results[m].value, np.nan
                if val is not None and ready:
                    cs = []
                    for roi_hr in u.per_roi[m]:
                        if not roi_hr.usable:
                            continue
                        roi = next(x for x in win.roi_ids if x.value == roi_hr.roi)
                        wave = extract_waveform(win, m, roi, band=est.band, max_gap_s=est.max_gap_s,
                                                max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                                                detrend_cutoff_hz=est.detrend_cutoff_hz,
                                                bandpass_order=est.bandpass_order, **est.method_kwargs.get(m, {}))
                        cs.append(concentration(wave.values, wave.metadata["fs_hz"], est.band, roi_hr.bpm / 60))
                    conc = float(np.nanmedian(cs)) if cs and np.isfinite(cs).any() else np.nan
                rows.append({"t_mid": t_mid, "method": m, "value": val, "conc": conc, "ready": ready})
        out |= clip_features(rows, ts[0], ts[-1], rep)
    return out


def _model():
    return make_pipeline(SimpleImputer(strategy="median"), StandardScaler(), Ridge())


def fit_predict(xtr, ytr, gtr, xte) -> tuple[np.ndarray, float, np.ndarray]:
    """Inner grouped CV picks alpha (MAE); refit on the whole training fold."""
    inner = GroupKFold(n_splits=min(N_FOLDS, len(set(gtr))))
    best, best_mae = ALPHAS[0], np.inf
    for a in ALPHAS:
        err = []
        for i, j in inner.split(xtr, ytr, gtr):
            m = _model().set_params(ridge__alpha=a).fit(xtr[i], ytr[i])
            err.append(np.abs(m.predict(xtr[j]) - ytr[j]))
        mae = float(np.mean(np.concatenate(err)))
        if mae < best_mae:
            best, best_mae = a, mae
    m = _model().set_params(ridge__alpha=best).fit(xtr, ytr)
    coef = m.named_steps["ridge"].coef_
    return m.predict(xte), float(best), coef


def cross_validate(feat: pd.DataFrame, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    y, g = feat.ref.to_numpy(float), feat.group_id.to_numpy()
    sets = {"ridge_R0": feature_names("R0"), "ridge_V4": feature_names("V4"),
            "ridge_both": feature_names("R0") + feature_names("V4")}
    preds = {k: np.zeros((N_REPEATS, len(y))) for k in [*sets, "constant"]}
    alphas, coefs = [], []
    for rep in range(N_REPEATS):
        outer = GroupKFold(n_splits=N_FOLDS, shuffle=True, random_state=seed + rep)
        for fold, (tr, te) in enumerate(outer.split(feat, y, g)):
            preds["constant"][rep, te] = np.median(y[tr])
            for name, cols in sets.items():
                x = feat[cols].to_numpy(float)
                p, a, c = fit_predict(x[tr], y[tr], g[tr], x[te])
                preds[name][rep, te] = p
                alphas.append({"repeat": rep, "fold": fold, "model": name, "alpha": a})
                coefs += [{"repeat": rep, "fold": fold, "model": name, "feature": f, "coef_std": v}
                          for f, v in zip(cols, c, strict=True)]
    oof = feat[["clip_id", "subject_id", "group_id", "ref"]].copy()
    for k, v in preds.items():
        oof[k] = v.mean(0)
        oof[f"{k}_repeat_sd"] = v.std(0)
    return oof, pd.DataFrame(alphas), pd.DataFrame(coefs)


COMPARISONS = [  # (question, reference, candidate)
    ("video beats constant (R0 features)", "constant", "ridge_R0"),
    ("video beats constant (V4 features)", "constant", "ridge_V4"),
    ("video beats constant (both)", "constant", "ridge_both"),
    ("unlearned deployed vs constant", "constant", "unlearned_R0_chrom"),
    ("learning improves deployed estimator", "unlearned_R0_chrom", "ridge_R0"),
    ("pooling supplies more useful information", "ridge_R0", "ridge_V4"),
    ("representations complementary (vs R0)", "ridge_R0", "ridge_both"),
    ("representations complementary (vs V4)", "ridge_V4", "ridge_both"),
]


def evaluate(oof: pd.DataFrame, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    y, g = oof.ref.to_numpy(float), oof.group_id.to_numpy()
    cols = ["constant", "unlearned_R0_chrom", "unlearned_R0_pos_gated", "ridge_R0", "ridge_V4", "ridge_both"]
    ok = np.all([np.isfinite(oof[c].to_numpy(float)) for c in cols if c != "unlearned_R0_pos_gated"], axis=0)
    rows = []
    for c in cols:
        p = oof[c].to_numpy(float)
        s = ok & np.isfinite(p)
        mt = paired_metrics(p[s], y[s])
        rows.append({"predictor": c, "clips": int(s.sum()), "groups": len(set(g[s])), "mae": mt["mae"],
                     "pearson_r": mt["pearson_r"], "rmse": mt["rmse"], "bias": mt["bias"],
                     "within5_pct": mt["acc_5bpm_pct"], "slope_est_on_ref": float(np.polyfit(y[s], p[s], 1)[0])})
    comp, dec = [], {}
    for q, ref, cand in COMPARISONS:
        a, b = oof[cand].to_numpy(float), oof[ref].to_numpy(float)
        s = ok
        d = {"question": q, "reference": ref, "candidate": cand, "clips": int(s.sum())}
        for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r"), ("acc_5bpm_pct", "d_within5")):
            v, lo, hi = bootstrap_diff_ci(g[s], a[s], b[s], y[s], metric, n_boot, seed)
            d |= {key: v, f"{key}_lo": lo, f"{key}_hi": hi}
        comp.append(d)
        drows = [{"method": "x", "value": v, "scoring": "common_all", "mae": paired_metrics(p[s], y[s])["mae"],
                  "pearson_r": paired_metrics(p[s], y[s])["pearson_r"],
                  "diff_mae_ci_low": 0.0 if v == ref else d["d_mae_lo"],
                  "diff_mae_ci_high": 0.0 if v == ref else d["d_mae_hi"],
                  "diff_pearson_r_ci_low": 0.0 if v == ref else d["d_r_lo"],
                  "diff_pearson_r_ci_high": 0.0 if v == ref else d["d_r_hi"]}
                 for v, p in ((ref, b), (cand, a))]
        if ref == "constant":
            # a fold-wise constant has an artefactual out-of-fold r: compare on MAE only (D36 correction)
            better = d["d_mae_hi"] < 0
            dec[q] = {"chosen": cand if better else ref,
                      "why": "lower MAE than the constant" if better else "MAE not significantly lower: constant kept"}
        else:
            r = decide(drows, [ref, cand], ["x"])["x"]
            dec[q] = {"chosen": r["chosen"], "why": r["why"]}
    return pd.DataFrame(rows), pd.DataFrame(comp), dec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Experiment 4: learned clip-level readout (D36).")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/hr_readout_model"))
    p.add_argument("--features-from", type=Path, default=None)
    p.add_argument("--rescore", type=Path, default=None,
                   help="re-evaluate a finished run's oof_predictions.csv (writes decision_corrected.json)")
    p.add_argument("--pooling-run", type=Path, default=Path("outputs/benchmarks/hr_pooling/20261201-224818-srmc-train"),
                   help="D33 replay providing the unlearned R0 readouts (gated POS)")
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    if a.rescore is not None:
        _, comp, dec = evaluate(pd.read_csv(a.rescore / "oof_predictions.csv"), a.n_boot, a.seed)
        (a.rescore / "decision_corrected.json").write_text(json.dumps(dec, indent=2))
        print(json.dumps(dec, indent=1), file=sys.stderr)
        return 0
    t0 = time.time()
    cfg = apply_overrides(load_config(a.config), [f"roi.ids={ALL_IDS}"])
    key, _ = frontend_key(cfg)
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-srmc-train")
    if a.features_from is None:
        clips = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train", clips=None, limit=None))
        jobs = [(str(cache_path(a.cache_root, key, c["clip_id"])), cfg, c) for c in clips]
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
            feat = pd.DataFrame([r for r in ex.map(extract_clip, jobs, chunksize=2) if r is not None])
    else:
        feat = pd.read_csv(a.features_from / "features.csv")
    # unlearned deployed readouts (same replay as hr_pooling; gate applied for POS)
    pool = pd.read_csv(a.pooling_run / "per_clip.csv")
    feat = feat.merge(pool[["clip_id", "R0|chrom", "R0|pos_gated"]].rename(
        columns={"R0|chrom": "unlearned_R0_chrom", "R0|pos_gated": "unlearned_R0_pos_gated"}), on="clip_id", how="left")
    assert np.allclose(feat.unlearned_R0_chrom, feat.R0_chrom_median, equal_nan=True), "replays disagree"
    oof, alphas, coefs = cross_validate(feat, a.seed)
    oof = oof.merge(feat[["clip_id", "unlearned_R0_chrom", "unlearned_R0_pos_gated"]], on="clip_id")
    metrics, comp, dec = evaluate(oof, a.n_boot, a.seed)
    out.mkdir(parents=True)
    feat.to_csv(out / "features.csv", index=False)
    oof.to_csv(out / "oof_predictions.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    comp.to_csv(out / "comparisons.csv", index=False)
    alphas.to_csv(out / "alphas.csv", index=False)
    cs = coefs.groupby(["model", "feature"]).coef_std.agg(["mean", "std"]).reset_index()
    cs.to_csv(out / "coefficients.csv", index=False)
    (out / "decision.json").write_text(json.dumps(dec, indent=2))
    (out / "run_meta.json").write_text(json.dumps(
        {"experiment": "Experiment 4 (D36)", "frontend_key": key, "config_version": cfg.get("config_version"),
         "n_clips": len(feat), "folds": N_FOLDS, "repeats": N_REPEATS, "alphas": ALPHAS.tolist(),
         "conc_half_width_hz": CONC_HW_HZ, "seed": a.seed, "criteria": __doc__,
         "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 250)
    print(metrics.round(3).to_string(index=False), file=sys.stderr)
    print("\n" + comp[["question", "d_mae", "d_mae_lo", "d_mae_hi", "d_r", "d_r_lo", "d_r_hi"]].round(3)
          .to_string(index=False), file=sys.stderr)
    print("\n" + json.dumps(dec, indent=1), file=sys.stderr)
    print("\nalpha chosen:\n" + alphas.groupby("model").alpha.describe().round(2).to_string(), file=sys.stderr)
    for mdl in ("ridge_R0", "ridge_V4", "ridge_both"):
        c = cs[cs.model == mdl].reindex(cs[cs.model == mdl]["mean"].abs().sort_values(ascending=False).index)
        print(f"\n{mdl} top coefficients (standardised):\n" + c.head(6).round(3).to_string(index=False), file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
