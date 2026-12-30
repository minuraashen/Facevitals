"""One table of every untrained HR method on the 59 development videos -> docs/HR_RESULTS.md.

    python -m facevitals.benchmarks.hr_table run --workers 5   # older formula-based methods, from cached face colours
    python -m facevitals.benchmarks.hr_table table             # metrics of all methods, MCD-rPPG and UBFC apart

The older methods use the frozen Round 1 signal settings (10 s window every 1 s, median of the 1 s values), on two
regions: forehead + cheeks (R0) and full-face skin (F1). Nothing is fitted here.
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from facevitals.benchmarks.hr_steps import PUBLIC, STEPS
from facevitals.benchmarks.mcd_pilot import OUT, SEGMENT_S, subset
from facevitals.benchmarks.public_compare import CACHE, LAYOUT, constant_logo
from facevitals.evaluation.hr_metrics import paired_metrics
from facevitals.rppg.classical import METHODS, chrom
from facevitals.rppg.classical.asf import asf
from facevitals.runtime import SignalStage, apply_overrides, load_config
from facevitals.runtime.roi_cache import load_records

DIR = OUT.parent / "hr_table"
OLD = {"green": "GREEN", "pos": "POS", "chrom": "CHROM", "omit": "OMIT", "green_ssa": "GREEN + SSA", "asf_chrom": "ASF + CHROM"}
REGION = {"R0": "forehead + cheeks", "F1": "full face"}
SAVED_UBFC = {"2SR, forehead + cheeks": ("hr_2sr/20261202-181957-ubfc", "2SR-R0|chrom"),
              "2SR, full face": ("hr_2sr/20261202-181957-ubfc", "2SR-F1|chrom"),
              "CHROM, 21 face patches (V4)": ("hr_fullskin/20261202-153600-ubfc", "V4|chrom"),
              "CHROM + noise removal, full face": ("hr_artefact/20261204-210315-ubfc", "F1+AR|hr")}
GROUPS = {"whole": "MCD-rPPG, 40 full videos (about 3 min, 20 people)", "ubfc": "UBFC-rPPG, 19 full videos (12 groups)",
          "30s": "MCD-rPPG, the same 40 videos cut into 215 pieces of 30 s"}


def register() -> None:
    METHODS.setdefault("asf_chrom", lambda rgb, fs: chrom(asf(rgb), fs))


def medians(records: list, region: str) -> dict[str, float]:
    ids = LAYOUT[region]
    cfg = apply_overrides(load_config(), [f"roi.ids={list(ids)}", f"rppg.methods={list(OLD)}"])
    up = list(SignalStage.from_config(cfg).replay(subset(records, ids)))
    out = {}
    for m in OLD:
        v = [u.results[m].value for u in up if u.results[m].value is not None]
        out[f"{region}|{m}"] = float(np.median(v)) if v else float("nan")
    return out


def job(a: tuple[str, list[dict]]) -> str:
    name, rows = a
    register()
    records = load_records((CACHE if rows[0]["kind"] == "ubfc" else OUT / "chrom") / f"{name}.npz")[0]
    out = []
    for r in rows:
        s = r.get("start", 0.0)
        rec = [x for x in records if s <= x.timestamp_s < s + SEGMENT_S + 1e-6] if r["kind"] == "30s" else records
        out.append({"key": key(r)} | medians(rec, "R0") | medians(rec, "F1"))
    (DIR / f"{name}.json").write_text(json.dumps(out))
    return name


def key(r: dict) -> str:
    return r["clip"] if r["kind"] == "ubfc" else f"{r['pid']}_{r['step']}_{r['kind']}_{r['start']:g}"


def clip(r: dict) -> str:
    return r["clip"] if r["kind"] == "ubfc" else f"{r['pid']}_FullHDwebcam_{r['step']}"


def metrics(hr: np.ndarray, ref: np.ndarray) -> dict:
    ok = np.isfinite(hr)
    m, e = paired_metrics(hr[ok], ref[ok]), np.abs(hr[ok] - ref[ok])
    return {"mae": m["mae"], "rmse": m["rmse"], "r": float(np.corrcoef(hr[ok], ref[ok])[0, 1]) if np.ptp(hr[ok]) else float("nan"),
            "within5": 100 * float((e <= 5).mean()), "within10": 100 * float((e <= 10).mean()), "shown": int(ok.sum()), "n": len(ok)}


def table() -> dict:
    rows = json.loads((STEPS / "step3_rows.json").read_text())
    s2 = {key(r): r["step2"] for r in json.loads((STEPS / "step2_rows.json").read_text())}
    old = {x["key"]: x for r in {clip(r) for r in rows} for x in json.loads((DIR / f"{r}.json").read_text())}
    v11 = {f"{r['pid']}_{r['step']}_30s_{r['start']:g}": r["v1.1"] for r in json.loads((OUT / "rows_move.json").read_text()) if r["cond"] == "normal"}
    v11 |= {f"{n.split('_')[0]}_{n.split('_')[2]}_whole": v[1] for n, v in json.loads((OUT / "whole_v11.json").read_text()).items()}
    v11 |= {r["clip"]: r["v1.1"] for r in json.loads((OUT / "rows_ubfc.json").read_text())}
    saved = {}
    for m, (run, col) in SAVED_UBFC.items():
        with (OUT.parent / run / "per_clip.csv").open() as fh:
            saved[m] = {r["clip_id"]: float(r[col] or "nan") for r in csv.DictReader(fh) if r["condition"] == "baseline"}
    out = {}
    for kind in GROUPS:
        d = [r for r in rows if r["kind"] == kind]
        ref = np.array([r["ref"] for r in d])
        hr = {f"{OLD[m]}, {REGION[g]}": [old[key(r)][f"{g}|{m}"] for r in d] for m in OLD for g in REGION}
        if kind == "ubfc":
            hr |= {m: [v[r["clip"]] for r in d] for m, v in saved.items()}
        hr |= {"HR v3": [r["v3"] for r in d], "F1+ v1.0": [r["F1+"] for r in d],
               "F1+ v1.1 (movement check)": [v11[f"{r['pid']}_{r['step']}_whole" if kind == "whole" else key(r)] for r in d],
               "F1+ with step 1": [r["step1"] for r in d], "F1+ with steps 1 + 2": [s2[key(r)] for r in d],
               "F1+ with steps 1 + 3": [r["step1"] if r["shown"] else float("nan") for r in d],
               "Always guess the average": list(constant_logo(ref, np.array([r["pid"] for r in d])))}
        out[kind] = {m: metrics(np.array(v, float), ref) for m, v in hr.items()}
        gap = {g: max(abs(old[key(r)][f"{g}|chrom"] - r[g]) for r in d if g in r and np.isfinite(r[g])) for g in REGION if g in d[0]}
        if kind == "ubfc":
            with (PUBLIC / "per_clip.csv").open() as fh:
                p = {r["clip_id"]: r for r in csv.DictReader(fh) if (r["dataset"], r["condition"]) == ("ubfc", "baseline")}
            gap = {g: max(abs(old[key(r)][f"{g}|chrom"] - float(p[r["clip"]][g])) for r in d) for g in REGION}
        print(kind, "largest difference to earlier CHROM results", gap)
    (DIR / "table.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("run", "table"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    DIR.mkdir(parents=True, exist_ok=True)
    if a.stage == "table":
        for kind, t in table().items():
            print(f"\n{GROUPS[kind]}")
            for m, v in sorted(t.items(), key=lambda x: x[1]["mae"]):
                print(f"{m:36s} {v['mae']:6.2f} {v['rmse']:6.2f} {v['r']:6.2f} {v['within5']:5.1f} {v['within10']:5.1f}  {v['shown']}/{v['n']}")
        return 0
    by: dict[str, list] = {}
    for r in json.loads((STEPS / "step3_rows.json").read_text()):
        by.setdefault(clip(r), []).append({k: r[k] for k in ("kind", "clip", "pid", "step", "start") if k in r})
    jobs = [(n, v) for n, v in by.items() if not (DIR / f"{n}.json").exists()]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        for n in pool.map(job, jobs):
            print(n, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
