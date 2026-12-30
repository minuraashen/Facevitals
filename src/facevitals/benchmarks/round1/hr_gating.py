"""Quality gating: diagnose features, fit thresholds on train, apply frozen to validation (D30).

    python -m facevitals.benchmarks.round1.hr_gating --train-run outputs/benchmarks/hr_baseline/<train run> \
        --val-run outputs/benchmarks/hr_baseline/<val run>

Works on the per-update rows of two ``hr_baseline`` runs made with the gate off. Gating only
changes which OK updates are reported (never the values, buffer or schedule), so a gated clip
HR = median of the OK updates that pass; this equals running the pipeline with the threshold
set (checked once with ``hr_baseline --set quality.<feature>=...``).

Criteria, fixed before results (D30 plan):
Step 0 (train, per method, on OK updates; "correct" = within +-5 bpm of the clip reference):
- useful: AUROC of the feature (oriented so higher = better) for correct vs not >= 0.55;
- not frequency-biased: |Spearman(feature, reference HR)| <= 0.3 among correct updates
  (a correct estimate's quality must not depend on the heart rate itself).
Fit (train, per method, each feature that passes step 0, one feature at a time): thresholds at
the quantiles keeping 100, 95, ..., 30 % of OK updates. Feasible if >= 90 % of the clips that
have a value ungated still have one. Per feature: the feasible threshold with the lowest MAE.
Paired group-bootstrap CIs (unit group_id; subject_id before the D33 correction) vs ungated on the
clips the gate keeps: accepted if the MAE
difference CI < 0 and r is not significantly lower (D27). Per method, the accepted feature
with the most negative MAE difference wins; none accepted -> no gate for that method.
Validation: the frozen choice once; reported, not retuned. Fairness: MAE and coverage by
reference-HR range and lighting, ungated vs gated.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from facevitals.evaluation import bootstrap_diff_ci, clip_estimate, paired_metrics
from facevitals.vitals import QUALITY_FEATURES

KEEP_FRACS = np.round(np.arange(1.0, 0.299, -0.05), 2)
MIN_CLIP_COVERAGE = 0.90
AUROC_MIN, BIAS_MAX = 0.55, 0.3
HR_BINS = [(0, 70, "<70"), (70, 90, "70-90"), (90, 999, ">=90")]


def load_run(run: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    clips = pd.read_csv(run / "per_clip.csv")
    upd = pd.read_csv(run / "updates.csv", low_memory=False)
    upd = upd[upd.validity == "ok"].merge(clips[["clip_id", "subject_id", "ref_hr_bpm"]], on="clip_id")
    upd["err"] = (upd.hr_bpm - upd.ref_hr_bpm).abs()
    return clips, upd


def oriented(x: pd.Series, feature: str) -> np.ndarray:
    v = x.to_numpy(float)
    return v if QUALITY_FEATURES[feature] == "min" else -v


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    ok = np.isfinite(score) | np.isinf(score)
    score, label = score[ok & ~np.isnan(score)], label[ok & ~np.isnan(score)]
    pos, neg = score[label], score[~label]
    if pos.size == 0 or neg.size == 0:
        return float("nan")
    ranks = pd.Series(np.concatenate([pos, neg])).rank().to_numpy()
    return float((ranks[: pos.size].sum() - pos.size * (pos.size + 1) / 2) / (pos.size * neg.size))


def diagnose(upd: pd.DataFrame, methods: list[str]) -> pd.DataFrame:
    rows = []
    for m in methods:
        d = upd[upd.method == m]
        correct = (d.err <= 5).to_numpy()
        for f in QUALITY_FEATURES:
            col = f"q_{f}"
            if col not in d:
                continue
            s = oriented(d[col], f)
            fin = np.isfinite(d[col].to_numpy(float))
            c = d[correct & fin]
            rho_bias = spearmanr(c[col], c.ref_hr_bpm).statistic if len(c) > 10 else np.nan
            rho_err = spearmanr(d[col][fin], d.err[fin]).statistic if fin.sum() > 10 else np.nan
            rho_est = spearmanr(d[col][fin], d.hr_bpm[fin]).statistic if fin.sum() > 10 else np.nan
            a = auroc(s, correct)
            rows.append({"method": m, "feature": f, "n": len(d), "nan_pct": 100 * (1 - fin.mean()),
                         "auroc": a, "rho_err": rho_err, "rho_est_hr": rho_est, "rho_ref_hr_correct": rho_bias,
                         "useful": bool(a >= AUROC_MIN), "unbiased": bool(abs(rho_bias) <= BIAS_MAX),
                         "passes": bool(a >= AUROC_MIN and abs(rho_bias) <= BIAS_MAX)})
    return pd.DataFrame(rows)


def gated_clip_hr(upd_m: pd.DataFrame, clips: pd.DataFrame, feature: str | None, thr: float | None) -> np.ndarray:
    """Clip HR (median of passing OK updates) aligned to ``clips``; NaN when nothing passes."""
    d = upd_m
    if feature is not None:
        x = d[f"q_{feature}"].to_numpy(float)
        keep = ~np.isnan(x) & (x >= thr if QUALITY_FEATURES[feature] == "min" else x <= thr)
        d = d[keep]
    est = d.groupby("clip_id").hr_bpm.apply(lambda v: clip_estimate(list(v)))
    return clips.clip_id.map(est).to_numpy(float)


def threshold_for(x: np.ndarray, feature: str, keep: float) -> float:
    x = x[~np.isnan(x)]
    q = 1 - keep if QUALITY_FEATURES[feature] == "min" else keep
    return float(np.quantile(x, q, method="lower" if QUALITY_FEATURES[feature] == "min" else "higher"))


def _metrics(pred: np.ndarray, ref: np.ndarray) -> dict:
    ok = np.isfinite(pred)
    return paired_metrics(pred[ok], ref[ok]) if ok.sum() >= 3 else {"n": int(ok.sum())}


def fit(upd: pd.DataFrame, clips: pd.DataFrame, methods: list[str], diag: pd.DataFrame,
        n_boot: int, seed: int) -> tuple[pd.DataFrame, dict]:
    ref = clips.ref_hr_bpm.to_numpy(float)
    subj = clips.group_id.to_numpy()  # bootstrap unit: identity group (D33 correction)
    curves, choice = [], {}
    for m in methods:
        d = upd[upd.method == m]
        base = gated_clip_hr(d, clips, None, None)
        n_base = int(np.isfinite(base).sum())
        cands = []
        for f in diag[(diag.method == m) & diag.passes].feature:
            x = d[f"q_{f}"].to_numpy(float)
            best = None
            for keep in KEEP_FRACS:
                thr = threshold_for(x, f, keep)
                pred = gated_clip_hr(d, clips, f, thr)
                cov = np.isfinite(pred).sum() / n_base
                met = _metrics(pred, ref)
                same = _metrics(np.where(np.isfinite(pred), base, np.nan), ref)
                row = {"method": m, "feature": f, "keep_updates": keep, "threshold": thr, "clip_coverage": cov,
                       "mae": met.get("mae"), "pearson_r": met.get("pearson_r"), "mae_ungated_same": same.get("mae"),
                       "r_ungated_same": same.get("pearson_r"), "feasible": cov >= MIN_CLIP_COVERAGE}
                curves.append(row)
                if row["feasible"] and (best is None or row["mae"] < best["mae"]):
                    best = row | {"pred": pred}
            if best is None or best["keep_updates"] == 1.0:
                continue
            dm = bootstrap_diff_ci(subj, best["pred"], base, ref, "mae", n_boot, seed)
            dr = bootstrap_diff_ci(subj, best["pred"], base, ref, "pearson_r", n_boot, seed)
            acc = bool(dm[2] < 0 and not dr[2] < 0)
            cands.append({k: v for k, v in best.items() if k != "pred"}
                         | {"d_mae": dm[0], "d_mae_ci": [dm[1], dm[2]], "d_r": dr[0], "d_r_ci": [dr[1], dr[2]],
                            "accepted": acc})
        accepted = [c for c in cands if c["accepted"]]
        win = min(accepted, key=lambda c: c["d_mae"]) if accepted else None
        choice[m] = {"chosen": None if win is None else {"feature": win["feature"], "threshold": win["threshold"]},
                     "candidates": cands, "ungated": _metrics(base, ref) | {"n_clips": n_base}}
    return pd.DataFrame(curves), choice


def apply(upd: pd.DataFrame, clips: pd.DataFrame, methods: list[str], choice: dict, split: str,
          n_boot: int, seed: int) -> tuple[list[dict], list[dict]]:
    ref = clips.ref_hr_bpm.to_numpy(float)
    subj = clips.group_id.to_numpy()  # bootstrap unit: identity group (D33 correction)
    rows, fair = [], []
    for m in methods:
        d = upd[upd.method == m]
        base = gated_clip_hr(d, clips, None, None)
        ch = choice[m]["chosen"]
        pred = base if ch is None else gated_clip_hr(d, clips, ch["feature"], ch["threshold"])
        g, u = _metrics(pred, ref), _metrics(np.where(np.isfinite(pred), base, np.nan), ref)
        row = {"split": split, "method": m, "gate": "none" if ch is None else f"{ch['feature']} {ch['threshold']:.3g}",
               "clips_ungated": int(np.isfinite(base).sum()), "clips_gated": int(np.isfinite(pred).sum()),
               "mae_gated": g.get("mae"), "r_gated": g.get("pearson_r"), "acc5_gated": g.get("acc_5bpm_pct"),
               "bias_gated": g.get("bias"), "mae_ungated_same": u.get("mae"), "r_ungated_same": u.get("pearson_r"),
               "acc5_ungated_same": u.get("acc_5bpm_pct")}
        if ch is not None:
            for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r")):
                dv, lo, hi = bootstrap_diff_ci(subj, pred, base, ref, metric, n_boot, seed)
                row |= {key: dv, f"{key}_lo": lo, f"{key}_hi": hi}
        rows.append(row)
        groups = [(f"ref_hr {lab}", (ref >= lo) & (ref < hi)) for lo, hi, lab in HR_BINS]
        groups += [(f"lighting={v}", (clips.lighting == v).to_numpy()) for v in sorted(clips.lighting.dropna().unique())]
        for name, sel in groups:
            fb, fg = _metrics(np.where(sel, base, np.nan), ref), _metrics(np.where(sel, pred, np.nan), ref)
            fu = _metrics(np.where(sel & np.isfinite(pred), base, np.nan), ref)
            fair.append({"split": split, "method": m, "group": name, "clips_ungated": fb.get("n", 0),
                         "clips_gated": fg.get("n", 0), "mae_ungated_all": fb.get("mae"),
                         "mae_ungated_same": fu.get("mae"), "mae_gated": fg.get("mae")})
    return rows, fair


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--train-run", type=Path, required=True)
    p.add_argument("--val-run", type=Path, required=True)
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/hr_gating"))
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    t0 = time.time()
    for run, split in ((a.train_run, "train"), (a.val_run, "val")):
        meta = json.loads((run / "run_meta.json").read_text()) if (run / "run_meta.json").exists() else {}
        got = meta.get("args", {}).get("split", split)
        if got != split:
            raise SystemExit(f"{run} is a {got} run, expected {split}")
    tr_clips, tr = load_run(a.train_run)
    va_clips, va = load_run(a.val_run)
    methods = list(dict.fromkeys(tr.method))
    out = a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)

    diag = diagnose(tr, methods)
    diag.to_csv(out / "diagnostic.csv", index=False)
    curves, choice = fit(tr, tr_clips, methods, diag, a.n_boot, a.seed)
    curves.to_csv(out / "curves.csv", index=False)
    (out / "choice.json").write_text(json.dumps(choice, indent=2, default=float))
    rows, fair = [], []
    for upd, clips, split in ((tr, tr_clips, "train"), (va, va_clips, "val")):
        r, f = apply(upd, clips, methods, choice, split, a.n_boot, a.seed)
        rows += r
        fair += f
    pd.DataFrame(rows).to_csv(out / "result.csv", index=False)
    pd.DataFrame(fair).to_csv(out / "fairness.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(
        {"train_run": str(a.train_run), "val_run": str(a.val_run), "n_boot": a.n_boot, "seed": a.seed,
         "criteria": __doc__, "keep_fracs": KEEP_FRACS.tolist(), "elapsed_s": round(time.time() - t0, 1)},
        indent=2))

    pd.set_option("display.width", 200)
    print("step 0 (train):\n" + diag.drop(columns=["n"]).round(3).to_string(index=False), file=sys.stderr)
    for m in methods:
        print(f"\n{m}: chosen {choice[m]['chosen']}", file=sys.stderr)
        for c in choice[m]["candidates"]:
            print(f"   {c['feature']:<18} keep {c['keep_updates']:.2f} thr {c['threshold']:.3g} cov "
                  f"{c['clip_coverage']:.2f} MAE {c['mae']:.2f} (ungated same clips {c['mae_ungated_same']:.2f}) "
                  f"dMAE {c['d_mae']:+.2f} [{c['d_mae_ci'][0]:+.2f},{c['d_mae_ci'][1]:+.2f}] r {c['pearson_r']:.3f} "
                  f"dr {c['d_r']:+.3f} [{c['d_r_ci'][0]:+.3f},{c['d_r_ci'][1]:+.3f}] accepted={c['accepted']}",
                  file=sys.stderr)
    print("\n" + pd.DataFrame(rows).round(3).to_string(index=False), file=sys.stderr)
    print(f"\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
