"""D44 evaluation: forehead-mark exclusion (V4x18) and area control (V4xctrl) vs frozen V4.

    python -m facevitals.benchmarks.round1.hr_mark_exclusion --run outputs/benchmarks/hr_pooling/<run>-d44

Reads the per-clip estimates of an ``hr_pooling`` run with candidates R0 V4 V4x18 V4xctrl and
applies the pre-registered D44 rule: reference = V4; common clips of all candidates; paired
group bootstrap (MAE, r, within +-5); D27 choice on CHROM; clip-coverage condition (>= V4 - 1
pp); gated POS not significantly worse. Mechanism: V4x18 vs V4xctrl. The annotated qualifying
clips are summarised descriptively only. The constant is the training median (MAE only).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.evaluation import bootstrap_diff_ci, paired_metrics

CANDS = ["V4", "V4x18", "V4xctrl", "R0"]
QUALIFYING = ["S_AB81_Resting", "S_AB83_Resting", "S_N45_Bright_Task1", "S_N74_Resting", "S_N77_Dim_Task1",
              "S_N77_Dim_Task2", "S_N77_Dim_Task3", "S_N79_Dim_Task2"]  # D44 annotation result


def evaluate(per: pd.DataFrame, const: float, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    ref, grp = per.ref.to_numpy(float), per.group_id.to_numpy()
    mrows, crows, dec = [], [], {}
    for out in ("chrom", "pos_gated"):
        P = {c: per[f"{c}|{out}"].to_numpy(float) for c in CANDS}
        sel = np.all([np.isfinite(P[c]) for c in CANDS], axis=0)
        cm = paired_metrics(np.full(sel.sum(), const), ref[sel])
        for c in CANDS:
            m = paired_metrics(P[c][sel], ref[sel])
            mrows.append({"output": out, "candidate": c, "common_clips": int(sel.sum()),
                          "groups": len(set(grp[sel])), "own_clips": int(np.isfinite(P[c]).sum()),
                          "clip_coverage_pct": 100 * np.isfinite(P[c]).mean(), "mae": m["mae"], "rmse": m["rmse"],
                          "pearson_r": m["pearson_r"], "within5_pct": m["acc_5bpm_pct"], "bias": m["bias"],
                          "const_mae_same_clips": cm["mae"]})
        drows = []
        for a, b in (("V4x18", "V4"), ("V4xctrl", "V4"), ("V4x18", "V4xctrl"), ("V4", "R0")):
            r = {"output": out, "comparison": f"{a} - {b}", "clips": int(sel.sum())}
            for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r"), ("acc_5bpm_pct", "d_within5")):
                v, lo, hi = bootstrap_diff_ci(grp[sel], P[a][sel], P[b][sel], ref[sel], metric, n_boot, seed)
                r |= {key: v, f"{key}_lo": lo, f"{key}_hi": hi}
            crows.append(r)
            if b == "V4" and a in ("V4x18", "V4xctrl"):
                m = paired_metrics(P[a][sel], ref[sel])
                drows.append({"method": out, "value": a, "scoring": "common_all", "mae": m["mae"],
                              "pearson_r": m["pearson_r"], "diff_mae_ci_low": r["d_mae_lo"],
                              "diff_mae_ci_high": r["d_mae_hi"], "diff_pearson_r_ci_low": r["d_r_lo"],
                              "diff_pearson_r_ci_high": r["d_r_hi"]})
        m4 = paired_metrics(P["V4"][sel], ref[sel])
        drows.insert(0, {"method": out, "value": "V4", "scoring": "common_all", "mae": m4["mae"],
                         "pearson_r": m4["pearson_r"]})
        dec[out] = decide([d for d in drows if d["value"] == "V4x18"], ["V4", "V4x18"], [out])[out]
    mt, cp = pd.DataFrame(mrows), pd.DataFrame(crows)
    cov = mt[mt.output == "chrom"].set_index("candidate").clip_coverage_pct
    pg = cp[(cp.output == "pos_gated") & (cp.comparison == "V4x18 - V4")].iloc[0]
    pos_worse = bool(pg.d_mae_lo > 0 or pg.d_r_hi < 0)
    adopt = dec["chrom"]["chosen"] == "V4x18" and cov["V4x18"] >= cov["V4"] - 1 and not pos_worse
    dec["adoption"] = {"d27_chrom_chooses_V4x18": dec["chrom"]["chosen"] == "V4x18",
                       "coverage_ok": bool(cov["V4x18"] >= cov["V4"] - 1), "pos_gated_significantly_worse": pos_worse,
                       "adopt_V4x18": bool(adopt)}
    return mt, cp, dec


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="D44 mark-exclusion evaluation.")
    p.add_argument("--run", type=Path, required=True)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    per = pd.read_csv(a.run / "per_clip.csv")
    const = float(json.loads((a.run / "run_meta.json").read_text()).get("constant_bpm", np.median(per.ref)))
    mt, cp, dec = evaluate(per, const, a.n_boot, a.seed)
    q = per[per.clip_id.isin(QUALIFYING)]
    sub = pd.DataFrame([{"candidate": c, "clips": int(np.isfinite(q[f"{c}|chrom"]).sum()), "groups": q.group_id.nunique(),
                         "mae": paired_metrics(q[f"{c}|chrom"].to_numpy(float)[np.isfinite(q[f"{c}|chrom"])],
                                               q.ref.to_numpy(float)[np.isfinite(q[f"{c}|chrom"])])["mae"]}
                        for c in CANDS])
    out = a.run / "d44"
    out.mkdir(exist_ok=True)
    mt.to_csv(out / "metrics.csv", index=False)
    cp.to_csv(out / "comparisons.csv", index=False)
    sub.to_csv(out / "qualifying_clips_descriptive.csv", index=False)
    (out / "decision.json").write_text(json.dumps(dec | {"constant_bpm": const, "criteria": __doc__}, indent=2,
                                                  default=str))
    pd.set_option("display.width", 250)
    print(mt.round(2).to_string(index=False), file=sys.stderr)
    print(cp.round(2).to_string(index=False), file=sys.stderr)
    print(sub.round(2).to_string(index=False), file=sys.stderr)
    print(json.dumps(dec, indent=2, default=str), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
