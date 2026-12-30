"""Experiment P3-2 (D65): F1-CHROM with amplitude-selective filtering (ASF) vs frozen F1-CHROM.

    python -m facevitals.benchmarks.round1.hr_asf --dataset ubfc            # F-c gate
    python -m facevitals.benchmarks.round1.hr_asf --dataset srmc --split train
    python -m facevitals.benchmarks.round1.hr_asf --dataset srmc --split val

Replays the existing D54 frontend cache (``outputs/roi_cache_2sr``; F1 = ``full_skin``) through the
real ``SignalStage``. Per update the harness recomputes F1 CHROM on the same window by the
``extract_waveform`` path (parity with the pipeline's CHROM required before scoring) and the same
path with ``asf`` applied to the window's resampled RGB before CHROM. R0 comes from the same replay.
Rules: D65 (fixed). Labels are used for scoring only; the spent SRMC test split is never used.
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

from facevitals.benchmarks.round1.constraints import CONDITIONS
from facevitals.benchmarks.round1.hr_2sr import _OK, CACHE_ROOT, IDS, R0_CFG, _bpm, _cmp, _combine
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import project
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.datasets.records import read_manifest
from facevitals.evaluation import clip_estimate, paired_metrics
from facevitals.rppg.classical._common import MIN_STD
from facevitals.rppg.classical.asf import asf
from facevitals.rppg.classical.chrom import chrom
from facevitals.rppg.classical.extract import extract_waveform
from facevitals.runtime import SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import bandpass
from facevitals.signal.gaps import check_gaps
from facevitals.signal.resample import resample_uniform

OUT_ROOT = Path("outputs/benchmarks/hr_asf")
CANDS = ["F1+ASF", "F1", "R0"]


def asf_waveform(win, k: int, est) -> tuple[np.ndarray | None, float]:
    """The ``extract_waveform`` CHROM path with ASF on the resampled window RGB before CHROM."""
    v = win.valid[:, k]
    gaps = check_gaps(win.timestamps_s, v, est.max_gap_s, est.max_fill_frac)
    if not gaps.usable:
        return None, 0.0
    _, rgb, fs = resample_uniform(win.timestamps_s[v], win.mean_rgb[v, k, :], win.effective_fps)
    wave = bandpass(detrend_signal(chrom(asf(rgb), fs), fs, est.detrend, est.detrend_cutoff_hz), fs, est.band,
                    order=est.bandpass_order)
    return (None if not float(np.std(wave)) > MIN_STD else wave), fs


def _replay(records, spec, overrides, with_asf: bool) -> dict:
    cfg = apply_overrides(load_config(R0_CFG), overrides)
    stage = SignalStage.from_config(cfg)
    est = stage.estimator
    out = {"chrom": [], "h_chrom": [], "asf": [], "ready": 0}
    for rec in records:
        u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, spec)))
        if u is None:
            continue
        out["ready"] += u.buffer_state == "ready"
        out["chrom"].append(u.results["chrom"].value)
        h, a = None, None
        if u.results["chrom"].validity.value in _OK:
            bw = stage.buffer.window()
            win = bw.window
            hb, ab = [], []
            for k, roi in enumerate(win.roi_ids):
                if not bw.roi_ready[k]:
                    continue
                cand = extract_waveform(win, "chrom", roi, band=est.band, max_gap_s=est.max_gap_s,
                                        max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                                        detrend_cutoff_hz=est.detrend_cutoff_hz, bandpass_order=est.bandpass_order)
                if cand.valid.all() and not cand.metadata.get("flat"):
                    hb.append(_bpm(est, cand.values, cand.metadata["fs_hz"]))
                if with_asf:
                    wave, fs = asf_waveform(win, k, est)
                    if wave is not None:
                        ab.append(_bpm(est, wave, fs))
            h, a = _combine(est, hb), _combine(est, ab)
        out["h_chrom"].append(h)
        out["asf"].append(a)
    return out


def replay(job: tuple) -> dict | None:
    cache_file, clip, condition = job
    if not Path(cache_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    f1 = _replay(records, [("full_skin", ["full_skin"])], ["roi.ids=['full_skin']"], True)
    r0 = _replay(records, [(r, [r]) for r in IDS[:3]], [], False)
    a = np.array([np.nan if v is None else v for v in f1["chrom"]])
    b = np.array([np.nan if v is None else v for v in f1["h_chrom"]])
    return {"clip_id": clip["clip_id"], "group_id": clip.get("group_id", clip["clip_id"]), "ref": float(clip["hr_bpm"]),
            "condition": condition,
            "parity_maxdiff": float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0,
            "parity_validity_mismatch": int(np.sum(np.isfinite(a) != np.isfinite(b))),
            "F1+ASF|hr": clip_estimate(f1["asf"]), "F1|hr": clip_estimate(f1["chrom"]), "R0|hr": clip_estimate(r0["chrom"]),
            "F1+ASF|valid": sum(v is not None for v in f1["asf"]), "F1|valid": sum(v is not None for v in f1["chrom"]),
            "ready": f1["ready"],
            "updates_changed_gt_0p5": int(np.sum(np.abs(np.array([np.nan if v is None else v for v in f1["asf"]])
                                                        - b) > 0.5))}


def evaluate(per, const, n_boot, seed):
    rows, comps, dec = [], [], {}
    for cond in CONDITIONS:
        d = per[per.condition == cond]
        if d.empty:
            continue
        y = d.ref.to_numpy(float)
        common = np.all([np.isfinite(d[f"{c}|hr"].to_numpy(float)) for c in CANDS], axis=0)
        for c in CANDS:
            p = d[f"{c}|hr"].to_numpy(float)
            ok = np.isfinite(p)
            m = paired_metrics(p[common], y[common])
            rows.append({"condition": cond, "candidate": c, "eligible": len(d), "own_clips": int(ok.sum()),
                         "clip_coverage_pct": 100 * ok.mean(), "common_clips": int(common.sum()), "mae": m["mae"],
                         "rmse": m["rmse"], "pearson_r": m["pearson_r"], "within5_pct": m["acc_5bpm_pct"],
                         "bias": m["bias"], "const_mae_common": float(np.mean(np.abs(const - y[common])))})
        for a_, b_ in (("F1+ASF", "F1"), ("F1+ASF", "R0"), ("F1", "R0")):
            r = _cmp(d, a_, b_, "hr", "hr", n_boot, seed)
            ok = np.isfinite(d[f"{a_}|hr"].to_numpy(float)) & np.isfinite(d[f"{b_}|hr"].to_numpy(float))
            comps.append({"condition": cond, "comparison": f"{a_} - {b_}",
                          "const_mae_same_clips": float(np.mean(np.abs(const - y[ok]))), **r})
            c = comps[-1]
            drows = [{"method": "hr", "value": b_, "scoring": "common_all", "mae": c["mae_b"], "pearson_r": c["r_b"]},
                     {"method": "hr", "value": a_, "scoring": "common_all", "mae": c["mae_a"], "pearson_r": c["r_a"],
                      "diff_mae_ci_low": c["d_mae_lo"], "diff_mae_ci_high": c["d_mae_hi"],
                      "diff_pearson_r_ci_low": c["d_r_lo"], "diff_pearson_r_ci_high": c["d_r_hi"]}]
            dec[f"{a_} vs {b_} @ {cond}"] = decide(drows, [b_, a_], ["hr"])["hr"]
    return pd.DataFrame(rows), pd.DataFrame(comps), dec


def rule(metrics, comps, dec) -> dict:
    cov = metrics.set_index(["condition", "candidate"]).clip_coverage_pct
    c = comps.set_index(["comparison", "condition"])
    base = c.loc[("F1+ASF - F1", "baseline")]
    worse = [bool(c.loc[("F1+ASF - F1", k), "status"] == "a significantly worse")
             for k in ("c4_vga", "c4_qvga", "c5") if ("F1+ASF - F1", k) in c.index]
    out = {"i_d27_and_gain_ge_0p5": bool(dec.get("F1+ASF vs F1 @ baseline", {}).get("chosen") == "F1+ASF"
                                         and base["d_mae"] <= -0.5),
           "iii_coverage_ok": bool(all(cov.get((k, "F1+ASF"), np.nan) >= cov.get((k, "F1"), np.nan) - 1
                                       for k in ("baseline", "c4_vga"))),
           "iv_not_worse_under_constraints": not any(worse)}
    out["split_criteria_pass"] = all(out.values())
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P3-2 ASF before F1-CHROM (D65).")
    p.add_argument("--dataset", choices=["srmc", "ubfc"], default="srmc")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--workers", type=int, default=10)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    t0 = time.time()
    cfg = apply_overrides(load_config(R0_CFG), [f"roi.ids={IDS}"])
    key, _ = frontend_key(cfg)
    ns = SimpleNamespace(splits=a.splits, manifest=a.manifest, clips=None, limit=None)
    const = float(np.median([float(c["hr_bpm"]) for c in _clips(SimpleNamespace(**vars(ns), split="train"))]))
    if a.dataset == "srmc":
        clips, tag, conds = _clips(SimpleNamespace(**vars(ns), split=a.split)), f"srmc-{a.split}", CONDITIONS
    else:
        clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                       key=lambda r: r["clip_id"])
        tag, conds = "ubfc", CONDITIONS
    jobs = [(str(cache_path(CACHE_ROOT, key, c["clip_id"] if cond == "baseline" else f"{c['clip_id']}@{cond}")), c, cond)
            for cond in conds for c in clips]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        rows = [r for r in ex.map(replay, jobs, chunksize=2) if r is not None]
    per = pd.DataFrame(rows)
    parity_ok = bool(per.parity_maxdiff.max() < 1e-9 and per.parity_validity_mismatch.max() == 0)
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{tag}")
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    meta = {"experiment": "P3-2 (D65)", "dataset": a.dataset, "frontend_key": key, "cache": str(CACHE_ROOT),
            "constant_bpm": const, "missing_caches": len(jobs) - len(per), "harness_parity_ok": parity_ok,
            "updates_changed_gt_0p5_total": int(per.updates_changed_gt_0p5.sum()),
            "valid_updates_total": int(per["F1|valid"].sum()), "criteria": __doc__}
    if not parity_ok:
        (out / "run_meta.json").write_text(json.dumps(meta | {"scored": False}, indent=2, default=str))
        print(f"HARNESS PARITY FAILED: not scored; wrote {out}", file=sys.stderr)
        return 1
    metrics, comps, dec = evaluate(per, const, a.n_boot, a.seed)
    verdict = rule(metrics, comps, dec) if a.dataset == "srmc" else None
    if a.dataset == "ubfc":
        b = metrics[metrics.condition == "baseline"].set_index("candidate")
        verdict = {"F_c_mae_ok": bool(b.loc["F1+ASF", "mae"] <= b.loc["F1", "mae"] + 0.5),
                   "F_c_coverage_ok": bool(b.loc["F1+ASF", "clip_coverage_pct"] >= b.loc["F1", "clip_coverage_pct"])}
        verdict["F_c_pass"] = all(verdict.values())
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    (out / "decision.json").write_text(json.dumps({"d27": dec, "d65": verdict}, indent=2, default=str))
    (out / "run_meta.json").write_text(json.dumps(meta | {"scored": True, "elapsed_s": round(time.time() - t0, 1)},
                                                  indent=2, default=str))
    pd.set_option("display.width", 250)
    print(metrics[["condition", "candidate", "own_clips", "clip_coverage_pct", "common_clips", "mae", "pearson_r",
                   "within5_pct", "bias", "const_mae_common"]].round(2).to_string(index=False), file=sys.stderr)
    print(comps[["condition", "comparison", "clips", "mae_a", "mae_b", "d_mae", "d_mae_lo", "d_mae_hi", "d_r",
                 "d_r_lo", "d_r_hi", "status"]].round(2).to_string(index=False), file=sys.stderr)
    print(json.dumps(verdict, indent=1), f"changed updates {meta['updates_changed_gt_0p5_total']} of "
          f"{meta['valid_updates_total']}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
