"""Group-bootstrap rescoring of the D24-D31 decisions from their saved predictions (D33 correction).

    python -m facevitals.benchmarks.round1.group_rescore

The original runs resampled ``subject_id``; the conservative unit is ``group_id`` (SRMC train 140
ids / 138 groups). Nothing is re-extracted: the saved per-clip predictions are re-scored with
both units (same 2000 resamples, seed 2027), so point estimates are identical and only the CIs
can change. Original outputs are untouched; results go to ``outputs/benchmarks/group_rescore/``.

Per decision run and method, for each candidate vs the reference (first-listed value) on the
original comparison population (``common_all``): clips, groups, constant-baseline MAE on those
exact clips (training median), the paired MAE / r / within-5 differences with subject and group
CIs, whether significance flips, and the D27 choice under each unit. D24-D26 were decided before
D27 with the within +-5 bpm rule; their within-5 CIs are reported so that rule can be re-checked.
D30 (gating) is re-run by ``hr_gating`` (cheap: it reads saved per-update rows) and compared.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1 import hr_aggregation, hr_gating
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_sweep import compare, decide

SWEEP = Path("outputs/benchmarks/hr_sweep")
RUNS = [  # (decision, sweep run folder)
    ("D24", "20261201-185943-observation_window_s-train"), ("D24", "20261201-191334-observation_window_s-val"),
    ("D25", "20261201-192838-detrend-train"), ("D25", "20261201-193100-detrend-val"),
    ("D26", "20261201-193152-estimator-none-train"), ("D26", "20261201-193335-estimator-sp0.5-train"),
    ("D26", "20261201-193527-estimator-none-val"), ("D26", "20261201-193559-estimator-sp0.5-val"),
    ("D28", "20261201-195007-order-train"), ("D28", "20261201-195150-order-nodetrend-train"),
    ("D28", "20261201-195333-order-val"), ("D28", "20261201-195406-order-nodetrend-val"),
    ("D29", "20261201-200305-roicomb-train"), ("D29", "20261201-200523-roicomb-single-train"),
    ("D29", "20261201-200744-roicomb-val"), ("D29", "20261201-200828-roicomb-single-val"),
]
AGG = Path("outputs/benchmarks/hr_aggregation")
AGG_RUNS = ["20261201-215523-srmc-train", "20261201-215548-srmc-val", "20261201-215611-ubfc-raw",
            "20261201-215634-ubfc-x264_bpp0.15_gop30"]
GATING_OLD = Path("outputs/benchmarks/hr_gating/20261201-201927")


def _sig(lo: float, hi: float) -> str:
    return "lower" if hi < 0 else "higher" if lo > 0 else "n.s."


def load_sweep(run: Path) -> tuple[dict, list, list[str]]:
    meta = json.loads((run / "run_meta.json").read_text())
    values = [str(v) for v in meta["values"]]
    per_value = {}
    for v in values:
        f = next(x for x in run.glob("per_clip_*.csv") if x.stem.split("=", 1)[1] == v)
        per_value[v] = pd.read_csv(f).to_dict("records")
    methods = [c[3:] for c in pd.read_csv(f).columns if c.startswith("hr_")]
    return per_value, values, methods


def rescore_sweep(decision: str, run: Path, const: float, n_boot: int, seed: int) -> tuple[list[dict], dict]:
    per_value, values, methods = load_sweep(run)
    rows_s, scorings = compare(per_value, values, methods, n_boot, seed, unit="subject_id")
    rows_g, _ = compare(per_value, values, methods, n_boot, seed, unit="group_id")
    base = pd.DataFrame(per_value[values[0]])
    out = []
    dec = {"decision": decision, "run": run.name}
    for name in scorings:  # common_all, and common_excl_<largest> when > 2 values
        vals = [v for v in values if not (name.startswith("common_excl_") and v == values[-1])]
        for m in methods:
            sel = np.logical_and.reduce([np.isfinite(pd.DataFrame(per_value[v])[f"hr_{m}"].to_numpy(float))
                                         for v in vals])
            ref = base.ref_hr_bpm.to_numpy(float)[sel]
            groups = base.group_id.to_numpy()[sel]
            cmae = float(np.mean(np.abs(const - ref))) if sel.any() else float("nan")
            rs = {x["value"]: x for x in rows_s if x["method"] == m and x["scoring"] == name}
            rg = {x["value"]: x for x in rows_g if x["method"] == m and x["scoring"] == name}
            for v in vals[1:]:
                row = {"decision": decision, "run": run.name, "scoring": name, "method": m, "reference": vals[0],
                       "candidate": v, "clips": int(sel.sum()), "groups": len(set(groups)),
                       "subjects": int(base.subject_id[sel].nunique()), "const_mae_same_clips": cmae,
                       "mae_ref": rs[vals[0]]["mae"], "mae_cand": rs[v]["mae"],
                       "r_ref": rs[vals[0]]["pearson_r"], "r_cand": rs[v]["pearson_r"]}
                flips = []
                for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r"), ("acc_5bpm_pct", "d_within5")):
                    s_lo, s_hi = rs[v][f"diff_{metric}_ci_low"], rs[v][f"diff_{metric}_ci_high"]
                    g_lo, g_hi = rg[v][f"diff_{metric}_ci_low"], rg[v][f"diff_{metric}_ci_high"]
                    row |= {key: rs[v][f"diff_{metric}"], f"{key}_subj_lo": s_lo, f"{key}_subj_hi": s_hi,
                            f"{key}_grp_lo": g_lo, f"{key}_grp_hi": g_hi}
                    if _sig(s_lo, s_hi) != _sig(g_lo, g_hi):
                        flips.append(f"{key}: {_sig(s_lo, s_hi)} -> {_sig(g_lo, g_hi)}")
                row["significance_flips"] = "; ".join(flips)
                out.append(row)
        ds, dg = decide(rows_s, vals, methods, name), decide(rows_g, vals, methods, name)
        dec[name] = {"subject": {m: ds[m]["chosen"] for m in methods} | {"pipeline": ds["all_methods"]},
                     "group": {m: dg[m]["chosen"] for m in methods} | {"pipeline": dg["all_methods"]}}
    return out, dec


def rescore_aggregation(run: Path, n_boot: int, seed: int) -> tuple[list[dict], dict]:
    per = pd.read_csv(run / "per_clip.csv").drop(columns=["pos_gated|D_whole_spectrum"], errors="ignore")  # as hr_aggregation.main
    meta = json.loads((run / "run_meta.json").read_text())
    const = meta.get("constant_bpm", 84.0)
    cols = [c for c in ["green", "pos", "chrom", "pos_gated"] if f"{c}|A_median" in per]
    mg, _, dg = hr_aggregation.evaluate(per, cols, const, n_boot, seed)
    mod = per.copy()
    mod["group_id"] = mod.subject_id  # same code path, subject unit
    ms, _, ds = hr_aggregation.evaluate(mod, cols, const, n_boot, seed)
    out = []
    for a, b in zip(ms, mg, strict=True):
        if b["aggregation"] == "A_median":
            continue
        flips = [f"{k}: {_sig(a[k + '_lo'], a[k + '_hi'])} -> {_sig(b[k + '_lo'], b[k + '_hi'])}"
                 for k in ("d_mae", "d_r") if _sig(a[k + "_lo"], a[k + "_hi"]) != _sig(b[k + "_lo"], b[k + "_hi"])]
        out.append({"decision": "D31", "run": run.name, "method": b["method"], "reference": "A_median",
                    "candidate": b["aggregation"], "clips": b["common_clips"],
                    "groups": int(per.group_id[np.isfinite(per[f"{b['method']}|A_median"])].nunique()),
                    "const_mae_same_clips": b["const_mae_same_clips"], "mae_cand": b["mae"], "r_cand": b["pearson_r"],
                    "d_mae": b["d_mae"], "d_mae_subj_lo": a["d_mae_lo"], "d_mae_subj_hi": a["d_mae_hi"],
                    "d_mae_grp_lo": b["d_mae_lo"], "d_mae_grp_hi": b["d_mae_hi"], "d_r": b["d_r"],
                    "d_r_subj_lo": a["d_r_lo"], "d_r_subj_hi": a["d_r_hi"], "d_r_grp_lo": b["d_r_lo"],
                    "d_r_grp_hi": b["d_r_hi"], "significance_flips": "; ".join(flips)})
    dec = {"decision": "D31", "run": run.name, "subject": {m: ds[m]["chosen"] for m in cols},
           "group": {m: dg[m]["chosen"] for m in cols}}
    return out, dec


def main(argv: list[str] | None = None) -> int:
    n_boot, seed = 2000, 2027
    out = Path("outputs/benchmarks/group_rescore") / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    train = _clips(SimpleNamespace(splits=Path("datasets/splits/srmc_v1.csv"),
                                   manifest=Path("datasets/manifests/manifest.csv"), split="train", clips=None,
                                   limit=None))
    const = float(np.median([float(c["hr_bpm"]) for c in train]))
    rows, decs = [], []
    for d, r in RUNS:
        x, y = rescore_sweep(d, SWEEP / r, const, n_boot, seed)
        rows += x
        decs.append(y)
        print(f"rescored {r}", file=sys.stderr)
    for r in AGG_RUNS:
        x, y = rescore_aggregation(AGG / r, n_boot, seed)
        rows += x
        decs.append(y)
        print(f"rescored {r}", file=sys.stderr)
    # D30: re-run the gating fit with the group unit and compare the choices
    old = json.loads((GATING_OLD / "run_meta.json").read_text())
    gate_out = Path("outputs/benchmarks/hr_gating")
    before = set(gate_out.iterdir())
    hr_gating.main(["--train-run", old["train_run"], "--val-run", old["val_run"]])
    new_dir = next(iter(set(gate_out.iterdir()) - before))
    oc = json.loads((GATING_OLD / "choice.json").read_text())
    nc = json.loads((new_dir / "choice.json").read_text())

    def chosen(c):
        return {m: (v["chosen"]["feature"] if isinstance(v.get("chosen"), dict) else v.get("chosen"))
                for m, v in c.items() if isinstance(v, dict) and "candidates" in v}

    gate = {"old_run": GATING_OLD.name, "new_run": new_dir.name, "subject": chosen(oc), "group": chosen(nc),
            "candidates_group": {m: [{k: c[k] for k in ("feature", "d_mae", "d_mae_ci", "d_r", "d_r_ci", "accepted")}
                                     for c in v["candidates"]] for m, v in nc.items()
                                 if isinstance(v, dict) and "candidates" in v},
            "candidates_subject": {m: [{k: c[k] for k in ("feature", "d_mae", "d_mae_ci", "d_r", "d_r_ci", "accepted")}
                                       for c in v["candidates"]] for m, v in oc.items()
                                   if isinstance(v, dict) and "candidates" in v}}
    df = pd.DataFrame(rows)
    df.to_csv(out / "rescored.csv", index=False)
    (out / "decisions.json").write_text(json.dumps({"sweeps_and_aggregation": decs, "gating": gate}, indent=2,
                                                   default=float))
    (out / "run_meta.json").write_text(json.dumps({"criteria": __doc__, "constant_bpm": const, "n_boot": n_boot,
                                                   "seed": seed}, indent=2))
    pd.set_option("display.width", 250)
    changed = [d for d in decs if any(v["subject"] != v["group"] for k, v in d.items() if isinstance(v, dict)
                                      and "subject" in v) or d.get("subject") != d.get("group")]
    print(f"\nflips:\n{df[df.significance_flips != ''][['decision', 'run', 'scoring', 'method', 'candidate', 'significance_flips']].to_string(index=False)}",
          file=sys.stderr)
    print(f"\nchanged choices: {json.dumps(changed, indent=1)}\ngating: {json.dumps({k: gate[k] for k in ('subject', 'group')})}",
          file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
