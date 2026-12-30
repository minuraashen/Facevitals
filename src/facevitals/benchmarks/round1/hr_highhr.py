"""Experiment P4-3 (D80): high-HR underestimation, readout on F1-CHROM, SRMC only.

    python -m facevitals.benchmarks.round1.hr_highhr --split train
    python -m facevitals.benchmarks.round1.hr_highhr --split val --selected H1

Replays the D54 cache (F1 = ``full_skin``) through the real ``SignalStage``. Per update: H0 = the
pipeline's F1 CHROM and its peak dominance; the harness rebuilds the CHROM signal by the
``extract_waveform`` steps (narrow copy must equal the pipeline path), a wide-band copy, and the
harmonic-supported peak (H2). H1 / H3 = dominance-weighted clip medians of H0 / H2.
Rules: D80 (fixed). Labels for scoring only; the spent SRMC test split is never used.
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

from facevitals.benchmarks.round1.hr_2sr import CACHE_ROOT, IDS, R0_CFG, _cmp
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import project
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.evaluation import clip_estimate, paired_metrics
from facevitals.rppg.classical.chrom import chrom
from facevitals.rppg.classical.extract import extract_waveform
from facevitals.rppg.classical.readout import (
    bpm_grid,
    dominance_weight,
    grid_spectrum,
    harmonic_score,
    weighted_median,
)
from facevitals.runtime import SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import bandpass
from facevitals.signal.gaps import check_gaps
from facevitals.signal.resample import resample_uniform

OUT_ROOT = Path("outputs/benchmarks/hr_highhr")
CANDS = ["H0", "H1", "H2", "H3"]
BANDS = [(0, 85), (85, 100), (100, 400)]


def _replay(records) -> dict:
    cfg = apply_overrides(load_config(R0_CFG), ["roi.ids=['full_skin']"])
    stage = SignalStage.from_config(cfg)
    est = stage.estimator
    grid = bpm_grid(est.band)
    lo, hi = est.output_range
    out = {"H0": [], "H2": [], "w": []}
    narrow_diff, pipe_diff = 0.0, 0.0
    for rec in records:
        u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, [("full_skin", ["full_skin"])])))
        if u is None:
            continue
        res = u.results["chrom"]
        ok = res.validity.value == "ok" and res.value is not None
        out["H0"].append(res.value if ok else None)
        out["w"].append(dominance_weight(u.quality.get("chrom", {}).get("peak_dominance_db", float("nan"))))
        h2 = None
        if ok:
            bw = stage.buffer.window()
            win, k = bw.window, 0
            roi = win.roi_ids[k]
            ref = extract_waveform(win, "chrom", roi, band=est.band, max_gap_s=est.max_gap_s,
                                   max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                                   detrend_cutoff_hz=est.detrend_cutoff_hz, bandpass_order=est.bandpass_order)
            v = win.valid[:, k]
            if check_gaps(win.timestamps_s, v, est.max_gap_s, est.max_fill_frac).usable:
                _, rgb, fs = resample_uniform(win.timestamps_s[v], win.mean_rgb[v, k, :], win.effective_fps)
                d = detrend_signal(chrom(rgb, fs), fs, est.detrend, est.detrend_cutoff_hz)
                nb = bandpass(d, fs, est.band, order=est.bandpass_order)
                narrow_diff = max(narrow_diff, float(np.max(np.abs(nb - ref.values))))
                q = grid_spectrum(nb, fs, est.band, grid)
                p0 = float(grid[np.argmax(q)]) if q is not None else np.nan
                pipe_diff = max(pipe_diff, abs(p0 - res.value)) if np.isfinite(p0) else pipe_diff
                hi_w = min(2 * est.band[1] + 0.2, 0.45 * fs)
                if q is not None and hi_w > est.band[1]:
                    wide = bandpass(d, fs, (est.band[0], hi_w), order=est.bandpass_order)
                    val = float(grid[np.argmax(harmonic_score(q, wide, fs, grid, hi_w))])
                    h2 = val if lo <= val <= hi else None
        out["H2"].append(h2)
    out["narrow_diff"], out["grid_diff"] = narrow_diff, pipe_diff
    return out


def replay(job: tuple) -> dict | None:
    cache_file, clip = job
    if not Path(cache_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    o = _replay(records)
    return {"clip_id": clip["clip_id"], "group_id": clip.get("group_id", clip["clip_id"]), "ref": float(clip["hr_bpm"]),
            "narrow_diff": o["narrow_diff"], "grid_diff": o["grid_diff"],
            "H0|hr": clip_estimate(o["H0"]), "H1|hr": weighted_median(o["H0"], o["w"]),
            "H2|hr": clip_estimate(o["H2"]), "H3|hr": weighted_median(o["H2"], o["w"]),
            "H0|valid": sum(v is not None for v in o["H0"]), "H2|valid": sum(v is not None for v in o["H2"])}


def evaluate(per, const, n_boot, seed):
    rows, comps, dec, bands = [], [], {}, []
    y = per.ref.to_numpy(float)
    common = np.all([np.isfinite(per[f"{c}|hr"].to_numpy(float)) for c in CANDS], axis=0)
    for c in CANDS:
        p = per[f"{c}|hr"].to_numpy(float)
        ok = np.isfinite(p)
        m = paired_metrics(p[common], y[common])
        rows.append({"candidate": c, "own_clips": int(ok.sum()), "clip_coverage_pct": 100 * ok.mean(),
                     "scored_clips": int(common.sum()), "mae": m["mae"], "rmse": m["rmse"], "pearson_r": m["pearson_r"],
                     "within5_pct": m["acc_5bpm_pct"],
                     "within10_pct": paired_metrics(p[common], y[common], 10.0)["acc_10bpm_pct"], "bias": m["bias"],
                     "const_mae_common": float(np.mean(np.abs(const - y[common])))})
        for blo, bhi in BANDS:
            s = common & (y > blo) & (y <= bhi)
            e = p[s] - y[s]
            bands.append({"candidate": c, "ref_band": f"{blo}-{bhi}", "clips": int(s.sum()),
                          "bias": float(e.mean()), "mae": float(np.abs(e).mean())})
    for a_ in CANDS[1:]:
        r = _cmp(per, a_, "H0", "hr", "hr", n_boot, seed)
        comps.append({"comparison": f"{a_} - H0", **r})
        c = comps[-1]
        drows = [{"method": "hr", "value": "H0", "scoring": "common_all", "mae": c["mae_b"], "pearson_r": c["r_b"]},
                 {"method": "hr", "value": a_, "scoring": "common_all", "mae": c["mae_a"], "pearson_r": c["r_a"],
                  "diff_mae_ci_low": c["d_mae_lo"], "diff_mae_ci_high": c["d_mae_hi"],
                  "diff_pearson_r_ci_low": c["d_r_lo"], "diff_pearson_r_ci_high": c["d_r_hi"]}]
        dec[f"{a_} vs H0"] = decide(drows, ["H0", a_], ["hr"])["hr"]
    return pd.DataFrame(rows), pd.DataFrame(comps), dec, pd.DataFrame(bands)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P4-3 high-HR readout on F1-CHROM (D80), SRMC only.")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--selected", help="val only: the candidate selected on train")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--workers", type=int, default=13)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N clips only (not for scoring)")
    a = p.parse_args(argv)
    t0 = time.time()
    key, _ = frontend_key(apply_overrides(load_config(R0_CFG), [f"roi.ids={IDS}"]))
    ns = SimpleNamespace(splits=a.splits, manifest=a.manifest, clips=None, limit=None)
    const = float(np.median([float(c["hr_bpm"]) for c in _clips(SimpleNamespace(**vars(ns), split="train"))]))
    clips = _clips(SimpleNamespace(**vars(ns), split=a.split))
    clips = clips[:a.limit] if a.limit else clips
    jobs = [(str(cache_path(CACHE_ROOT, key, c["clip_id"])), c) for c in clips]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        per = pd.DataFrame([r for r in ex.map(replay, jobs, chunksize=2) if r is not None])
    parity_ok = bool(per.narrow_diff.max() < 1e-9)
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-srmc-{a.split}" + ("-SMOKE" if a.limit else ""))
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    meta = {"experiment": "P4-3 (D80)", "split": a.split, "frontend_key": key, "constant_bpm": const,
            "eligible_clips": len(clips), "scored_rows": len(per), "narrow_diff_max": float(per.narrow_diff.max()),
            "grid_vs_pipeline_max_bpm": float(per.grid_diff.max()), "parity_ok": parity_ok, "limit": a.limit,
            "criteria": __doc__}
    if not parity_ok:
        (out / "run_meta.json").write_text(json.dumps(meta | {"scored": False}, indent=2, default=str))
        print(f"PARITY FAILED: not scored; {meta}", file=sys.stderr)
        return 1
    metrics, comps, dec, bands = evaluate(per, const, a.n_boot, a.seed)
    cov, mae = metrics.set_index("candidate").clip_coverage_pct, metrics.set_index("candidate").mae
    c = comps.set_index("comparison")
    if a.split == "train":
        elig = [k for k in CANDS[1:] if dec[f"{k} vs H0"].get("chosen") == k and c.loc[f"{k} - H0", "d_mae"] <= -0.5
                and cov[k] >= cov["H0"] - 1]
        sel = min(elig, key=lambda k: mae[k]) if elig else None
        verdict = {"eligible": elig, "selected": sel, "train_pass": sel is not None}
    elif a.selected:
        r = c.loc[f"{a.selected} - H0"]
        verdict = {"selected": a.selected, "same_direction": bool(r["d_mae"] < 0),
                   "r_not_significantly_lower": bool(not r["d_r_hi"] < 0),
                   "coverage_ok": bool(cov[a.selected] >= cov["H0"] - 1)}
        verdict["val_pass"] = all(v for k, v in verdict.items() if k != "selected")
    else:
        verdict = {"note": "no candidate selected on train"}
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    bands.to_csv(out / "by_ref_band.csv", index=False)
    (out / "decision.json").write_text(json.dumps({"d27": dec, "d80": verdict}, indent=2, default=str))
    (out / "run_meta.json").write_text(json.dumps(meta | {"scored": True, "elapsed_s": round(time.time() - t0, 1)},
                                                  indent=2, default=str))
    pd.set_option("display.width", 250)
    print(metrics.round(2).to_string(index=False), file=sys.stderr)
    print(comps[["comparison", "clips", "mae_a", "mae_b", "d_mae", "d_mae_lo", "d_mae_hi", "d_r", "d_r_lo", "d_r_hi",
                 "status"]].round(2).to_string(index=False), file=sys.stderr)
    print(bands.pivot(index="candidate", columns="ref_band", values=["bias", "mae"]).round(1).to_string(),
          file=sys.stderr)
    print(json.dumps(verdict, indent=1), f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
