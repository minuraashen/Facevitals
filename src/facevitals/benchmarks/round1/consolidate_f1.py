"""D69: one F1-CHROM vs R0 development table from saved predictions (no re-run, no new selection).

    python -m facevitals.benchmarks.round1.consolidate_f1

Source: the D65/D66 replay per-clip estimates (``outputs/benchmarks/hr_asf``), where F1 and R0 come
from the same frozen cache and harness (parity checked in that run). Per split and condition: matching
clips (both F1 and R0 produced an estimate), MAE, RMSE, r, +/-5 and +/-10 bpm, bias, clip coverage
of each method, and the train-median constant on the same clips (MAE only). Paired F1 - R0 differences
with a group bootstrap. Development / validation evidence only; the spent test split is not used.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1.constraints import CONDITIONS
from facevitals.benchmarks.round1.hr_2sr import _cmp
from facevitals.evaluation import paired_metrics

RUNS = {"srmc-train": "outputs/benchmarks/hr_asf/20261202-215912-srmc-train",
        "srmc-val": "outputs/benchmarks/hr_asf/20261202-215951-srmc-val",
        "ubfc (19 clips, supporting)": "outputs/benchmarks/hr_asf/20261202-215614-ubfc"}
OUT_ROOT = Path("outputs/benchmarks/consolidate_f1")


def main() -> int:
    rows, meta = [], {}
    for split, run in RUNS.items():
        per = pd.read_csv(Path(run) / "per_clip.csv")
        m = json.loads((Path(run) / "run_meta.json").read_text())
        assert m["harness_parity_ok"] and m["scored"]
        const = float(m["constant_bpm"])
        meta[split] = {"run": run, "constant_bpm": const, "missing_caches": m["missing_caches"]}
        for cond in CONDITIONS:
            d = per[per.condition == cond]
            y = d.ref.to_numpy(float)
            f, r = d["F1|hr"].to_numpy(float), d["R0|hr"].to_numpy(float)
            both = np.isfinite(f) & np.isfinite(r)
            c = _cmp(d, "F1", "R0", "hr", "hr", 2000, 2027)
            for name, p in (("F1-CHROM", f), ("R0", r)):
                pm = paired_metrics(p[both], y[both])
                e = np.abs(p[both] - y[both])
                rows.append({"split": split, "condition": cond, "method": name, "clips": len(d),
                             "coverage_pct": 100 * np.isfinite(p).mean(), "matching": int(both.sum()),
                             "mae": pm["mae"], "rmse": pm["rmse"], "r": pm["pearson_r"],
                             "within5_pct": 100 * np.mean(e <= 5), "within10_pct": 100 * np.mean(e <= 10),
                             "bias": pm["bias"], "const_mae": float(np.mean(np.abs(const - y[both]))),
                             "f1_minus_r0_mae": f"{c['d_mae']:+.2f} [{c['d_mae_lo']:+.2f}, {c['d_mae_hi']:+.2f}]",
                             "f1_minus_r0_r": f"{c['d_r']:+.2f} [{c['d_r_lo']:+.2f}, {c['d_r_hi']:+.2f}]",
                             "status": c["status"]})
    t = pd.DataFrame(rows)
    out = OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    t.to_csv(out / "table.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({"experiment": "D69 consolidation", "sources": meta}, indent=2))
    pd.set_option("display.width", 260)
    print(t.round(2).to_string(index=False), file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
