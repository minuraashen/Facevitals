"""D70: C1 low-light evaluation of frozen F1-CHROM and R0.

    python -m facevitals.benchmarks.round1.c1_lowlight --dataset srmc --split train
    python -m facevitals.benchmarks.round1.c1_lowlight --dataset srmc --split val
    python -m facevitals.benchmarks.round1.c1_lowlight --dataset ubfc

Frontend on the C1 frames (D73: ``degradation.simulate.low_light_linear``, with the D71 low-light mode) into the D54
cache (``outputs/roi_cache_2sr``, ``<clip>@c1``), then the D65 replay for baseline and c1 (F1 and R0
from one harness; parity required). Rules: D70 (fixed). Labels are used for scoring only; the spent
SRMC test split is never used.
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1.hr_2sr import CACHE_ROOT, IDS, R0_CFG, _cmp, frontend_clip
from facevitals.benchmarks.round1.hr_asf import replay
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import DATA_ROOTS
from facevitals.datasets.records import read_manifest
from facevitals.degradation.simulate import C1_LIN
from facevitals.evaluation import paired_metrics
from facevitals.runtime import apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, write_key_description

OUT_ROOT = Path("outputs/benchmarks/c1_lowlight")
METHODS = {"F1-CHROM": "F1", "R0": "R0"}
CONDS = ["baseline", "c1"]
FE_OPTS = {"gpu_noise": True, "moments": False}  # D74
C1_COND = "c1lin"  # D73: linear-light model (main-pipeline definition); "c1" = official recipe on stored values


def _paired(da: pd.DataFrame, a: str, db: pd.DataFrame, b: str, n_boot: int, seed: int) -> dict:
    """Paired comparison of column a in da vs column b in db (same clips), via the D55 ``_cmp``."""
    m = da[["clip_id", "group_id", "ref", f"{a}|hr"]].merge(db[["clip_id", f"{b}|hr"]].rename(
        columns={f"{b}|hr": "B|hr"}), on="clip_id").rename(columns={f"{a}|hr": "A|hr"})
    return _cmp(m, "A", "B", "hr", "hr", n_boot, seed)


def evaluate(per: pd.DataFrame, const: float, n_boot: int, seed: int):
    rows, comps = [], []
    for cond in CONDS:
        d = per[per.condition == cond]
        y = d.ref.to_numpy(float)
        both = np.all([np.isfinite(d[f"{c}|hr"].to_numpy(float)) for c in METHODS.values()], axis=0)
        for name, col in METHODS.items():
            p = d[f"{col}|hr"].to_numpy(float)
            pm = paired_metrics(p[both], y[both])
            e = np.abs(p[both] - y[both])
            rows.append({"condition": cond, "method": name, "clips": len(d), "coverage_pct": 100 * np.isfinite(p).mean(),
                         "matching": int(both.sum()), "mae": pm["mae"], "rmse": pm["rmse"], "r": pm["pearson_r"],
                         "within5_pct": 100 * np.mean(e <= 5), "within10_pct": 100 * np.mean(e <= 10),
                         "bias": pm["bias"], "const_mae": float(np.mean(np.abs(const - y[both])))})
    base, c1 = per[per.condition == "baseline"], per[per.condition == "c1"]
    for name, col in METHODS.items():
        comps.append({"comparison": f"{name}: c1 - baseline", **_paired(c1, col, base, col, n_boot, seed)})
    comps.append({"comparison": "F1-CHROM - R0 @ c1", **_paired(c1, "F1", c1, "R0", n_boot, seed)})
    comps.append({"comparison": "F1-CHROM - R0 @ baseline", **_paired(base, "F1", base, "R0", n_boot, seed)})
    return pd.DataFrame(rows), pd.DataFrame(comps)


def rule(metrics: pd.DataFrame, comps: pd.DataFrame) -> dict:
    m = metrics.set_index(["condition", "method"])
    c = comps.set_index("comparison")
    out = {}
    for name in METHODS:
        d = c.loc[f"{name}: c1 - baseline"]
        a = bool(m.loc[("c1", name), "coverage_pct"] >= m.loc[("baseline", name), "coverage_pct"] - 5)
        b = bool(d["d_mae"] <= 2.0 and d["d_mae_lo"] <= 2.0)
        cc = bool(m.loc[("c1", name), "mae"] < m.loc[("c1", name), "const_mae"])
        out[name] = {"a_coverage": a, "b_mae_increase_le_2": b, "c_below_constant": cc, "addresses_c1": a and b and cc}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="C1 low-light evaluation (D70).")
    p.add_argument("--dataset", choices=["srmc", "ubfc"], default="srmc")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 2))
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "VECLIB_MAXIMUM_THREADS"):
        os.environ[v] = "1"
    t0 = time.time()
    cfg = apply_overrides(load_config(R0_CFG), [f"roi.ids={IDS}"])
    key, _ = frontend_key(cfg)
    ns = SimpleNamespace(splits=a.splits, manifest=a.manifest, clips=None, limit=None)
    const = float(np.median([float(c["hr_bpm"]) for c in _clips(SimpleNamespace(**vars(ns), split="train"))]))
    if a.dataset == "srmc":
        clips, root, tag = _clips(SimpleNamespace(**vars(ns), split=a.split)), DATA_ROOTS["srmc"], f"srmc-{a.split}"
    else:
        clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                       key=lambda r: r["clip_id"])
        root, tag = DATA_ROOTS["ubfc"], "ubfc"
    cfg_c1 = copy.deepcopy(cfg)
    cfg_c1["vision"]["low_light"] = {"enabled": True, "enter_p99": 100.0, "exit_p99": 140.0}  # D71 mode, D74 thresholds
    key_c1, _ = frontend_key(cfg_c1)
    write_key_description(CACHE_ROOT, key_c1, frontend_key(cfg_c1)[1] | {"moments": "count, mean, corr per region (D54)"})
    fe_jobs = []
    for c in clips:
        cid = f"{c['clip_id']}@{C1_COND}"
        cf = cache_path(CACHE_ROOT, key_c1, cid)
        if not cf.is_file():
            fe_jobs.append((cid, str(root / c["video_path"]), cfg_c1, str(cf), C1_COND, FE_OPTS))
    print(f"frontend: {len(fe_jobs)} c1 clips to run", file=sys.stderr)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        fe = pd.DataFrame(list(ex.map(frontend_clip, fe_jobs))) if fe_jobs else pd.DataFrame()
    jobs = [(str(cache_path(CACHE_ROOT, key, c["clip_id"])), c, "baseline") for c in clips]
    jobs += [(str(cache_path(CACHE_ROOT, key_c1, f"{c['clip_id']}@{C1_COND}")), c, "c1") for c in clips]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        per = pd.DataFrame([r for r in ex.map(replay, jobs, chunksize=2) if r is not None])
    parity_ok = bool(per.parity_maxdiff.max() < 1e-9 and per.parity_validity_mismatch.max() == 0)
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{tag}")
    out.mkdir(parents=True)
    per.drop(columns=[c for c in per.columns if c.startswith("F1+ASF")]).to_csv(out / "per_clip.csv", index=False)
    if len(fe):
        fe.to_csv(out / "frontend.csv", index=False)
    meta = {"experiment": "D70/D73 C1 low light", "c1_condition": C1_COND, "c1_model": C1_LIN, "frontend_opts": FE_OPTS, "dataset": a.dataset, "frontend_key": key, "frontend_key_c1": key_c1, "low_light_mode": "D71", "cache": str(CACHE_ROOT),
            "constant_bpm": const, "frontend_errors": int((fe.error != "").sum()) if len(fe) else 0,
            "missing_caches": len(jobs) - len(per), "harness_parity_ok": parity_ok, "criteria": __doc__}
    if not parity_ok:
        (out / "run_meta.json").write_text(json.dumps(meta | {"scored": False}, indent=2, default=str))
        print(f"HARNESS PARITY FAILED: not scored; wrote {out}", file=sys.stderr)
        return 1
    metrics, comps = evaluate(per, const, a.n_boot, a.seed)
    verdict = rule(metrics, comps)
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    (out / "decision.json").write_text(json.dumps(verdict, indent=2))
    (out / "run_meta.json").write_text(json.dumps(meta | {"scored": True, "elapsed_s": round(time.time() - t0, 1)},
                                                  indent=2, default=str))
    pd.set_option("display.width", 250)
    print(metrics.round(2).to_string(index=False), file=sys.stderr)
    print(comps[["comparison", "clips", "mae_a", "mae_b", "d_mae", "d_mae_lo", "d_mae_hi", "d_r", "d_r_lo", "d_r_hi",
                 "status"]].round(2).to_string(index=False), file=sys.stderr)
    print(json.dumps(verdict, indent=1), f"frontend errors {meta['frontend_errors']}, missing caches "
          f"{meta['missing_caches']}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
