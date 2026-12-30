"""One-parameter HR comparison by replaying the frontend cache (one change at a time, D12).

    python -m facevitals.benchmarks.round1.hr_sweep --param buffer.observation_window_s --values 10 15 20 30
    python -m facevitals.benchmarks.round1.hr_sweep --param buffer.observation_window_s --values 10 15 20 30 --split val
    python -m facevitals.benchmarks.round1.hr_sweep --tag detrend \
        --variant none:rppg.detrend=none --variant linear:rppg.detrend=linear \
        --variant "sp0.3:rppg.detrend=smoothness_priors;rppg.detrend_cutoff_hz=0.3"

``--variant NAME:key=value;key=value`` sets several keys per candidate. List candidates
simplest first (for numeric values: ascending).

Only rPPG-side settings can be swept (frontend sections change the cache key; use hr_baseline).
For every value and method, three scorings:
- ``own``: all clips that value covers (what the system would deliver; coverage stated);
- ``common_all``: only clips covered by every value (fair accuracy comparison);
- ``common_excl_<largest>``: clips covered by every value except the largest (when the largest
  value covers few clips, e.g. a 30 s window on ~31 s clips).
Metrics: MAE, RMSE, Pearson r, within +-5 bpm, bias, LoA, coverage, valid share of ready updates,
median time to first value, mean spread of a clip's 1 s outputs, and group-bootstrap 95 % CIs (unit ``group_id``; runs before 2026-12-01 D33 used ``subject_id``).

Decision rule (D27: MAE and Pearson r are the primary metrics). The first-listed value is the
reference (current / simplest setting). On ``common_all``, every other value gets paired
group-bootstrap 95 % CIs of its MAE and r differences to the reference. Per method:
1. values with significantly lower MAE (CI < 0) and r not significantly lower win; the lowest
   MAE among them is chosen (then higher r, then first listed);
2. otherwise values with significantly higher r (CI > 0) and MAE not significantly higher win;
   the highest r is chosen;
3. otherwise the reference stays.
Pipeline value: among values not significantly worse than the reference on MAE or r for any
method, the one chosen by the most methods (ties: first listed). A choice is adopted only if
the validation run shows the same MAE direction and no significantly lower r.
Within +-5 bpm, RMSE, bias, LoA and coverage are reported, not used in the rule.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from facevitals.benchmarks.round1.face_detection import _git_state, _sha256
from facevitals.benchmarks.round1.hr_baseline import _clips, _write_csv, run_frontend, score_clips
from facevitals.evaluation import bootstrap_ci, bootstrap_diff_ci, paired_metrics
from facevitals.runtime import apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import write_key_description

FRONTEND_SECTIONS = ("vision", "roi")
PRIMARY, SECONDARY = "mae", "pearson_r"  # D27; lower MAE better, higher r better
DIFF_METRICS = ("mae", "pearson_r", "acc_5bpm_pct")


def parse_variant(spec: str) -> tuple[str, list[str]]:
    """``NAME:key=value;key=value`` -> (NAME, ["key=value", ...])."""
    name, sep, body = spec.partition(":")
    sets = [x.strip() for x in body.split(";") if x.strip()]
    if not sep or not name or not sets:
        raise ValueError(f"variant {spec!r} must look like NAME:key=value[;key=value]")
    return name, sets


def _score(sel: np.ndarray, subjects, pred, ref, n_boot: int, seed: int) -> dict:
    m = paired_metrics(pred[sel], ref[sel])
    lo, hi = bootstrap_ci(subjects[sel], pred[sel], ref[sel], PRIMARY, n_boot, seed)
    mlo, mhi = bootstrap_ci(subjects[sel], pred[sel], ref[sel], SECONDARY, n_boot, seed)
    return m | {f"{PRIMARY}_ci_low": lo, f"{PRIMARY}_ci_high": hi, f"{SECONDARY}_ci_low": mlo, f"{SECONDARY}_ci_high": mhi}


def decide(rows: list[dict], values: list, methods: list[str], scoring: str = "common_all") -> dict:
    """Apply the D27 rule (module docstring) to rows carrying ``diff_<metric>_ci_*`` vs the reference."""
    ref, out = values[0], {}
    worse_any: set = set()
    for m in methods:
        r = {x["value"]: x for x in rows if x["method"] == m and x["scoring"] == scoring}

        def ci(v, metric, r=r):
            return r[v][f"diff_{metric}_ci_low"], r[v][f"diff_{metric}_ci_high"]

        better_mae = [v for v in values[1:] if ci(v, "mae")[1] < 0 and not ci(v, "pearson_r")[1] < 0]
        better_r = [v for v in values[1:] if ci(v, "pearson_r")[0] > 0 and not ci(v, "mae")[0] > 0]
        worse = [v for v in values[1:] if ci(v, "mae")[0] > 0 or ci(v, "pearson_r")[1] < 0]
        worse_any |= set(worse)

        def status(v, better_mae=better_mae, better_r=better_r, worse=worse):  # vs the reference, paired CIs
            b_, w_ = v in better_mae or v in better_r, v in worse
            return "mixed" if b_ and w_ else ("significantly better" if b_ else
                                             "significantly worse" if w_ else "inconclusive")

        if better_mae:
            chosen, why = min(better_mae, key=lambda v: (r[v]["mae"], -r[v]["pearson_r"], values.index(v))), "lower MAE"
        elif better_r:
            chosen, why = max(better_r, key=lambda v: (r[v]["pearson_r"], -values.index(v))), "higher r"
        elif worse:
            chosen, why = ref, f"reference kept: candidate significantly worse ({', '.join(map(str, worse))})"
        else:
            chosen, why = ref, "reference kept: inconclusive (no significant MAE or r difference)"
        out[m] = {"chosen": chosen, "why": why, "lower_mae": better_mae, "higher_r": better_r, "worse": worse,
                  "status": {str(v): status(v) for v in values[1:]}}
    votes = {v: sum(out[m]["chosen"] == v for m in methods) for v in values if v not in worse_any}
    out["all_methods"] = max(votes, key=lambda v: (votes[v], -values.index(v))) if votes else ref
    out["reference"] = ref
    return out


def compare(per_value: dict, values: list, methods: list[str], n_boot: int, seed: int,
            unit: str = "group_id") -> tuple[list[dict], dict]:
    """Per-value scorings and paired differences to the first-listed value (bootstrap unit ``unit``)."""
    base = per_value[values[0]]
    subjects = np.array([r[unit] for r in base])  # bootstrap unit (D33 correction: group_id)
    ref = np.array([r["ref_hr_bpm"] for r in base])
    rows = []
    for m in methods:
        pred = {v: np.array([r[f"hr_{m}"] for r in per_value[v]]) for v in values}
        have = {v: np.isfinite(pred[v]) for v in values}
        scorings = {"common_all": np.logical_and.reduce([have[v] for v in values])}
        if len(values) > 2:
            scorings[f"common_excl_{values[-1]}"] = np.logical_and.reduce([have[v] for v in values[:-1]])
        for v in values:
            first = np.array([r[f"first_ok_s_{m}"] for r in per_value[v]], float)
            spread = np.array([r[f"spread_{m}"] for r in per_value[v]], float)
            extra = {"first_value_s_median": float(np.nanmedian(first)) if np.isfinite(first).any() else np.nan,
                     "spread_bpm_mean": float(np.nanmean(spread)) if np.isfinite(spread).any() else np.nan}
            own = np.ones(len(base), bool)
            rows.append({"method": m, "value": v, "scoring": "own",
                         **_score(own, subjects, pred[v], ref, n_boot, seed), **extra})
            for name, sel in scorings.items():
                if name.startswith("common_excl_") and v == values[-1]:
                    continue
                rows.append({"method": m, "value": v, "scoring": name,
                             **_score(sel, subjects, pred[v], ref, n_boot, seed), **extra})
        # paired differences to the reference (first-listed value) on each common scoring
        for name, sel in scorings.items():
            vals = [v for v in values if not (name.startswith("common_excl_") and v == values[-1])]
            r = {x["value"]: x for x in rows if x["method"] == m and x["scoring"] == name}
            for v in vals:
                for metric in DIFF_METRICS:
                    d, lo, hi = bootstrap_diff_ci(subjects[sel], pred[v][sel], pred[vals[0]][sel], ref[sel], metric,
                                                  n_boot, seed)
                    r[v] |= {f"diff_{metric}": d, f"diff_{metric}_ci_low": lo, f"diff_{metric}_ci_high": hi,
                             "reference_value": vals[0]}
    return rows, scorings


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="One-parameter HR comparison on the frontend cache.")
    p.add_argument("--param", help="dotted config key, e.g. buffer.observation_window_s")
    p.add_argument("--values", nargs="+")
    p.add_argument("--variant", action="append", default=[], help="NAME:key=value[;key=value] (repeatable)")
    p.add_argument("--tag", help="run name (default: the param's last part)")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--data-root", type=Path, default=Path("datasets/raw/FaceVitals"))
    p.add_argument("--split", default="train", choices=["train", "val"], help="the test split is never run here")
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/hr_sweep"))
    p.add_argument("--workers", type=int, default=5, help="parallel processes (frontend for uncached clips, and the replay)")
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--limit", type=int, help="first N clips only (quick check)")
    p.add_argument("--clips", nargs="*", help="only these clip IDs")
    a = p.parse_args(argv)
    if bool(a.variant) == bool(a.param and a.values):
        p.error("give either --param with --values, or --variant (repeatable)")
    if a.variant:
        variants = dict(parse_variant(v) for v in a.variant)
        a.values = list(variants)
    else:
        variants = {v: [f"{a.param}={v}"] for v in a.values}
    for sets in variants.values():
        for item in sets:
            if item.split(".")[0] in FRONTEND_SECTIONS:
                p.error(f"{item} changes the frontend cache; sweep rPPG-side settings only")

    cfg = load_config(a.config)
    cfgs = {v: apply_overrides(cfg, variants[v]) for v in a.values}  # fails early on unknown keys
    key, desc = frontend_key(cfg)
    write_key_description(a.cache_root, key, desc)
    clips = _clips(a)
    tag = a.tag or (a.param.split(".")[-1] if a.param else "variants")
    out = a.out_root / f"{datetime.now().strftime('%Y%m%d-%H%M%S')}-{tag}-{a.split}"
    out.mkdir(parents=True)
    t0 = time.time()
    fe = run_frontend(a, cfg, clips, key)
    _write_csv(out / "frontend.csv", fe)

    methods = list(cfg["rppg"]["methods"])
    per_value = {}
    for v in a.values:
        per_clip, _ = score_clips(a.cache_root, cfgs[v], clips, key, a.workers)
        per_value[v] = per_clip
        _write_csv(out / f"per_clip_{tag}={v}.csv", per_clip)
        print(f"scored {v}: {';'.join(variants[v])}", file=sys.stderr)

    rows, scorings = compare(per_value, a.values, methods, a.n_boot, a.seed)
    _write_csv(out / "comparison.csv", rows)
    decision = decide(rows, a.values, methods)
    (out / "decision.json").write_text(json.dumps(decision, indent=2))
    meta = {"run_id": out.name, "param": a.param, "values": a.values, "variants": variants, "split": a.split,
            "args": {k: str(v) for k, v in vars(a).items()}, "config_version": cfg.get("config_version"),
            "frontend_key": key, "n_clips": len(clips), "n_boot": a.n_boot, "decision_rule": __doc__,
            "data": {"manifest_sha256": _sha256(a.manifest), "splits_sha256": _sha256(a.splits)},
            "software": {"python": platform.python_version(), "numpy": np.__version__,
                         "platform": platform.platform(), "cpu_count": os.cpu_count()},
            "git": _git_state(), "elapsed_s": round(time.time() - t0, 1)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))

    for scoring in ["own", *scorings]:
        print(f"\n[{scoring}]", file=sys.stderr)
        for x in rows:
            if x["scoring"] != scoring:
                continue
            diff = ""
            if "diff_mae" in x:
                diff = (f" | vs ref dMAE {x['diff_mae']:+.2f} [{x['diff_mae_ci_low']:+.2f},{x['diff_mae_ci_high']:+.2f}]"
                        f" dr {x['diff_pearson_r']:+.3f} [{x['diff_pearson_r_ci_low']:+.3f},{x['diff_pearson_r_ci_high']:+.3f}]")
            print(f"{x['method']:>6} {tag}={x['value']:>4}: n={x['n']:>3}/{x['n_total']} MAE {x['mae']:5.2f} "
                  f"[{x['mae_ci_low']:.2f},{x['mae_ci_high']:.2f}] r {x['pearson_r']:+.3f} "
                  f"[{x['pearson_r_ci_low']:+.2f},{x['pearson_r_ci_high']:+.2f}] within5 {x['acc_5bpm_pct']:4.1f}% "
                  f"RMSE {x['rmse']:5.2f} bias {x['bias']:+.1f} first {x['first_value_s_median']:.1f}s "
                  f"spread {x['spread_bpm_mean']:.1f}{diff}", file=sys.stderr)
    print(f"\ndecision: {json.dumps(decision)}\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
