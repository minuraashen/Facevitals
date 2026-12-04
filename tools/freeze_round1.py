"""Freeze the Round 1 configuration (docs/14 §6). Uses the TRAIN split of the baseline condition only
(SRMC_N + SRMC_AB recordings with ground truth).

Fits two small things on train:
  (1) the population HR prior (mean, SD of train PR);
  (2) the confidence calibrator P(|raw error| <= 10 bpm) from peak_mass_raw, win_consistency and motion_s (v3).
Before freezing, it reports the 5-fold subject-grouped out-of-fold (OOF) validation of the final estimator:
prior and calibrator are refitted without the held-out fold, so these numbers are honest validation results
(criterion 2). Writes config/round1_frozen.json (loaded by facevitals.pipeline) and outputs/eval/cv_round1*.csv.
Usage: python tools/freeze_round1.py [--cv-only]
"""
from __future__ import annotations

import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev, metrics   # noqa: E402
from facevitals.config import BackEndConfig        # noqa: E402
from facevitals.hr import CLIP_MODES, clip_from_spectra   # noqa: E402
from facevitals.pipeline import clip_shrink         # noqa: E402
from facevitals.quality import auroc, fit           # noqa: E402

# chosen in tools/sweep_backend.py on train (docs/14 §6.2). Filter edges 0.5/3.3 Hz lie outside the 40-180 bpm
# search range (0.65/3.0 Hz cost 4.8 dB at 40 bpm, 6 dB at 180 bpm). N+AB train: dMAE -0.31 [-1.46, +0.80],
# PR < 55 bpm clips 21.5 -> 12.0 (outputs/experiments/exp_band.py).
# Codec-pattern handling off: on N+AB train it hurt C5 by 2.0-2.6 bpm raw MAE (c5_bf significant) and gave
# base only +0.25 [-0.01, +0.66] (outputs/experiments/exp_gop.py).
# Peak selection (docs/14 §6.2, 2 Dec): geometric fusion across ROIs/methods + Viterbi track median + prior
# strength 0.75 (best mean final MAE over baseline, C1, C4, C5 on the train subset: 11.55 vs 12.21). Train OOF vs
# the previous freeze: raw MAE -1.18 [-2.36, -0.11], r 0.41 -> 0.51; final 11.63 -> 11.31, r 0.31 -> 0.39.
# Harmonic support and longer windows were worse (rejected).
# v3 (2 Dec 2026, train only, docs/14 §6.8): the prior acts once at clip level (final = w*raw + (1-w)*mu, w = confidence)
# instead of on every window, and the confidence uses three features. Train OOF vs v2: final MAE 11.31 -> 9.78,
# dMAE -1.53 [-2.39, -0.74], r 0.39 -> 0.55; N <-> AB transfer 9.8 / 10.3 vs 11.2 / 11.5 (tools/compare_candidates.py).
# v2 (window prior, gamma_max 0.75, peak_mass_raw only): config/round1_v2.json.
BACKEND = dict(win_s=8.0, skin_floor=0.7, regress_ridge=0.05, band_lo_hz=0.5, band_hi_hz=3.3, gop_comb="off",
               fusion="geo", clip_estimator="track_median", prior_mode="clip", shrink_k=1.0, shrink_keep=1.01)
GATED = dict(feature=("peak_mass_raw", "win_consistency", "motion_s"), tol_bpm=10.0, l2=1.0, gamma_max=0.75)


def fit_cal(df: pd.DataFrame):
    ok = (np.abs(df.hr_raw - df.pr_bpm) <= GATED["tol_bpm"]).values
    return fit(df[list(GATED["feature"])].to_dict("records"), ok, l2=GATED["l2"], tol_bpm=GATED["tol_bpm"],
               features=GATED["feature"])


def oof(df: pd.DataFrame, spectra: dict, backend: dict) -> pd.DataFrame:
    """Out-of-fold final estimate: calibrator and prior refitted on the other 4 folds."""
    grid = next(iter(spectra.values()))[1]
    d = BackEndConfig(**{k: v for k, v in backend.items() if k in BackEndConfig.__dataclass_fields__})
    mode = d.clip_estimator if d.clip_estimator in CLIP_MODES else "posterior"
    out = df.copy()
    out["conf_oof"], out["hr_final_oof"], out["mean_pred_oof"] = np.nan, np.nan, np.nan
    for f in sorted(df.fold.unique()):
        tr, te = df.fold != f, df.fold == f
        cal = fit_cal(df[tr])
        mu, sd = df[tr].pr_bpm.mean(), df[tr].pr_bpm.std()
        conf = cal.predict(df[te][list(GATED["feature"])].to_dict("records"))
        out.loc[te, "conf_oof"] = conf
        out.loc[te, "mean_pred_oof"] = mu
        out.loc[te, "hr_final_oof"] = final_estimates(df[te], conf, spectra, grid, mu, sd, d, mode)
    return out


def final_estimates(rows: pd.DataFrame, conf, spectra: dict, grid, mu: float, sd: float, d: BackEndConfig, mode: str):
    if d.prior_mode == "clip":           # v3: clip-level shrinkage of the physics estimate
        return [clip_shrink(r, c, mu, d.shrink_k, d.shrink_keep) for r, c in zip(rows.hr_raw, conf)]
    return [clip_from_spectra(spectra[v][0], grid, mu, sd, GATED["gamma_max"] * (1 - c), mode, d.track_sigma_bpm,
                              d.track_jump) for v, c in zip(rows.video_id, conf)]


def cross_group(df: pd.DataFrame, spectra: dict, backend: dict) -> pd.DataFrame:
    """Transfer check: prior and calibrator fitted on one subject group (N or AB), applied to the other."""
    grid = next(iter(spectra.values()))[1]
    d = BackEndConfig(**{k: v for k, v in backend.items() if k in BackEndConfig.__dataclass_fields__})
    mode = d.clip_estimator if d.clip_estimator in CLIP_MODES else "posterior"
    rows = []
    for a, b in (("N", "AB"), ("AB", "N")):
        tr, te = df[df.group == a], df[df.group == b]
        cal = fit_cal(tr)
        conf = cal.predict(te[list(GATED["feature"])].to_dict("records"))
        est = np.array(final_estimates(te, conf, spectra, grid, tr.pr_bpm.mean(), tr.pr_bpm.std(), d, mode))
        s = metrics.summary(est, te.pr_bpm)
        ok = (np.abs(te.hr_raw - te.pr_bpm) <= GATED["tol_bpm"]).values
        rows.append(dict(fit_on=a, applied_to=b, n=len(te), mae=s["mae"], r=s["r"], within5=s["within5"],
                         within10=s["within10"], auroc=auroc(conf, ok), weights=np.round(cal.w, 3).tolist()))
    return pd.DataFrame(rows)


def report(o: pd.DataFrame) -> pd.DataFrame:
    rows = []
    strata = [("all", o)] + [(f"group={k}", g) for k, g in o.groupby("group")] + \
             [(f"device={k}", g) for k, g in o.groupby("device")] + \
             [(f"skin={k}", g) for k, g in o.groupby("skin_tone")] + \
             [(f"task={k}", g) for k, g in o.groupby(o.task.fillna("Resting"))]
    for name, g in strata:
        for est, col in (("mean predictor", "mean_pred_oof"), ("raw physics", "hr_raw"), ("final (gated)", "hr_final_oof")):
            s = metrics.summary(g[col], g.pr_bpm)
            row = dict(stratum=name, estimator=est, **{k: s.get(k) for k in
                       ("n", "mae", "rmse", "r", "bias", "loa_lo", "loa_hi", "within5", "within10")})
            if est != "mean predictor" and len(g) > 5:
                c = metrics.shuffled_chance(g[col], g.pr_bpm)
                row.update(chance_within5=c["chance_within5"], chance_within5_p975=c["chance_within5_p975"],
                           chance_mae=c["chance_mae"])
            rows.append(row)
    R = pd.DataFrame(rows)
    ok = np.abs(o.hr_raw - o.pr_bpm) <= GATED["tol_bpm"]
    R.attrs["auroc"] = auroc(o.conf_oof.values, ok.values)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cv-only", action="store_true", help="report the validation, do not write the config")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--set", nargs="*", default=[], help="back-end overrides key=value (with --cv-only, to compare)")
    ap.add_argument("--gamma-max", type=float, default=GATED["gamma_max"], help="prior strength for unconfident clips")
    ap.add_argument("--tag", default="", help="with --cv-only: suffix of the validation csv files")
    ap.add_argument("--features", default=None, help="calibrator features, comma-separated (default: the v3 three)")
    ap.add_argument("--cross-group", action="store_true", help="also report the N <-> AB transfer check")
    ap.add_argument("--out", default=None, help="write the configuration here instead of config/round1_frozen.json")
    a = ap.parse_args()
    GATED["gamma_max"] = a.gamma_max
    if a.features:
        GATED["feature"] = tuple(a.features.split(","))
    backend = dict(BACKEND, **{k: ast.literal_eval(v) for k, v in (kv.split("=", 1) for kv in a.set)})
    m = ev.load_table("base", include_test=False)
    df, spectra = ev.run_all(m, backend, a.workers)
    df = df[df.video_id.isin(spectra)].reset_index(drop=True)
    df["device"] = ev.device(df)
    o = oof(df, spectra, backend)
    R = report(o)
    out_dir = REPO / "outputs" / "eval"
    out_dir.mkdir(parents=True, exist_ok=True)
    tag = f"_{a.tag}" if (a.cv_only and a.tag) else ""
    o.drop(columns=["trace"]).to_csv(out_dir / f"cv_round1{tag}_clips.csv", index=False)
    R.to_csv(out_dir / f"cv_round1{tag}.csv", index=False)
    pd.set_option("display.width", 220)
    print(R[["stratum", "estimator", "n", "mae", "rmse", "r", "within5", "within10", "chance_within5_p975"]]
          .round(2).to_string(index=False))
    print(f"confidence AUROC (OOF): {R.attrs['auroc']:.3f}")
    if a.cross_group:
        X = cross_group(df, spectra, backend)
        X.to_csv(out_dir / f"cv_round1{tag}_crossgroup.csv", index=False)
        print(X.round(3).to_string(index=False))
    if a.cv_only:
        return
    cal = fit_cal(df)
    groups = df.groupby("group").size().to_dict()
    out = dict(
        note=("Frozen on the train split of the organizer data (SRMC_N + SRMC_AB) by tools/freeze_round1.py. "
              "Do not edit by hand."),
        backend=dict(backend, prior_mu=float(df.pr_bpm.mean()), prior_sd=float(df.pr_bpm.std()), prior_gamma=0.0),
        gating=dict(gamma_max=GATED["gamma_max"]),
        calibrator=json.loads(cal.to_json()),
        trained_on=dict(videos=int(len(df)), groups=int(df.split_group.nunique()),
                        videos_per_group={k: int(v) for k, v in groups.items()}),
    )
    path = Path(a.out) if a.out else REPO / "config" / "round1_frozen.json"
    path.write_text(json.dumps(out, indent=2))
    print("wrote", path)
    print(json.dumps(out["backend"], indent=2), json.dumps(out["trained_on"]))


if __name__ == "__main__":
    main()
