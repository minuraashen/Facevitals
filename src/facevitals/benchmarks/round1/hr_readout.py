"""Experiment P4-2 (D78): HR readout (peak selection) on F1, SRMC only.

    python -m facevitals.benchmarks.round1.hr_readout --split train
    python -m facevitals.benchmarks.round1.hr_readout --split val

Replays the D54 frontend cache (``outputs/roi_cache_2sr``; F1 = ``full_skin``) through the real
``SignalStage``. Per update: PS0 = the pipeline's F1 CHROM; the harness rebuilds F1 CHROM (parity) and
POS by ``extract_waveform``, their grid spectra, and the candidates PS1 (geo fusion), PS2 (CHROM + causal
Viterbi), PS3 (fusion + causal Viterbi); descriptive PS2-off / PS3-off (forward-backward over each run of
assessed windows) and R0. Candidate values are reported only where the pipeline's CHROM is OK and in range.
Rules: D78 (fixed). Labels for scoring only; the spent SRMC test split is never used.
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

from facevitals.benchmarks.round1.hr_2sr import _OK, CACHE_ROOT, IDS, R0_CFG, _bpm, _cmp
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import project
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.evaluation import clip_estimate, paired_metrics
from facevitals.rppg.classical.extract import extract_waveform
from facevitals.rppg.classical.readout import (
    CausalTracker,
    bpm_grid,
    geo_fuse,
    grid_spectrum,
    viterbi_offline,
)
from facevitals.runtime import SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records

OUT_ROOT = Path("outputs/benchmarks/hr_readout")
CANDS = ["PS0", "PS1", "PS2", "PS3"]
DESCRIPTIVE = ["PS2-off", "PS3-off", "R0"]


def _wave(win, method, roi, est):
    c = extract_waveform(win, method, roi, band=est.band, max_gap_s=est.max_gap_s, max_fill_frac=est.max_fill_frac,
                         detrend=est.detrend, detrend_cutoff_hz=est.detrend_cutoff_hz,
                         bandpass_order=est.bandpass_order, **est.method_kwargs.get(method, {}))
    return c if c.valid.all() and not c.metadata.get("flat") else None


def _replay_f1(records) -> dict:
    cfg = apply_overrides(load_config(R0_CFG), ["roi.ids=['full_skin']"])
    stage = SignalStage.from_config(cfg)
    est = stage.estimator
    grid = bpm_grid(est.band)
    lo, hi = est.output_range
    trc, trf = CausalTracker(grid), CausalTracker(grid)
    out = {k: [] for k in ("PS0", "h", "PS1", "PS2", "PS3", "ok")}
    seg, segs = [], []  # offline: runs of assessed windows (update index, qc, qf)
    grid_ok = grid_n = 0
    resets = None
    for rec in records:
        u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, [("full_skin", ["full_skin"])])))
        if u is None:
            continue
        res = u.results["chrom"]
        out["PS0"].append(res.value)
        ok = res.validity.value == "ok" and res.value is not None
        out["ok"].append(ok)
        h = p1 = p2 = p3 = None
        bw = stage.buffer.window()
        if resets is not None and bw.resets != resets:
            trc.reset(), trf.reset()
            if seg:
                segs.append(seg)
            seg = []
        resets = bw.resets
        assessed = res.validity.value in _OK and bool(bw.roi_ready[0])
        if assessed:
            roi = bw.window.roi_ids[0]
            cc, cp = _wave(bw.window, "chrom", roi, est), _wave(bw.window, "pos", roi, est)
            if cc is not None:
                h = _bpm(est, cc.values, cc.metadata["fs_hz"])
                h = h if np.isfinite(h) and lo <= h <= hi else None
                qc = grid_spectrum(cc.values, cc.metadata["fs_hz"], est.band, grid)
                qp = None if cp is None else grid_spectrum(cp.values, cp.metadata["fs_hz"], est.band, grid)
                if qc is not None:
                    qf = geo_fuse([qc, qp])
                    p1, p2, p3 = float(grid[np.argmax(qf)]), trc.update(qc), trf.update(qf)
                    seg.append((len(out["PS0"]) - 1, qc, qf))
                    if ok:
                        grid_n += 1
                        grid_ok += abs(float(grid[np.argmax(qc)]) - res.value) <= 0.5
        else:
            trc.reset(), trf.reset()
            if seg:
                segs.append(seg)
            seg = []
        out["h"].append(h)
        for k, v in (("PS1", p1), ("PS2", p2), ("PS3", p3)):
            out[k].append(v if ok and v is not None and lo <= v <= hi else None)
    if seg:
        segs.append(seg)
    n = len(out["PS0"])
    for name, j in (("PS2-off", 1), ("PS3-off", 2)):
        vals = [None] * n
        for s in segs:
            path = viterbi_offline(grid, [x[j] for x in s])
            for (i, *_), v in zip(s, path):
                vals[i] = float(v) if out["ok"][i] and lo <= v <= hi else None
        out[name] = vals
    out["grid_ok"], out["grid_n"] = grid_ok, grid_n
    return out


def _replay_r0(records) -> list:
    stage = SignalStage.from_config(load_config(R0_CFG))
    vals = []
    for rec in records:
        u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, [(r, [r]) for r in IDS[:3]])))
        if u is not None:
            vals.append(u.results["chrom"].value)
    return vals


def _arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def replay(job: tuple) -> dict | None:
    cache_file, clip = job
    if not Path(cache_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    f1 = _replay_f1(records)
    a, b = _arr(f1["PS0"]), _arr(f1["h"])
    okm = np.isfinite(a)
    row = {"clip_id": clip["clip_id"], "group_id": clip.get("group_id", clip["clip_id"]), "ref": float(clip["hr_bpm"]),
           "parity_maxdiff": float(np.nanmax(np.abs(a[okm] - b[okm]))) if okm.any() else 0.0,
           "parity_missing": int(np.sum(okm & ~np.isfinite(b))),
           "grid_ok": f1["grid_ok"], "grid_n": f1["grid_n"]}
    for k in ["PS0", "PS1", "PS2", "PS3", "PS2-off", "PS3-off"]:
        row[f"{k}|hr"] = clip_estimate(f1[k])
        row[f"{k}|valid"] = int(np.isfinite(_arr(f1[k])).sum())
    r0 = _replay_r0(records)
    row["R0|hr"], row["R0|valid"] = clip_estimate(r0), int(np.isfinite(_arr(r0)).sum())
    return row


def evaluate(per, const, n_boot, seed):
    rows, comps, dec = [], [], {}
    y = per.ref.to_numpy(float)
    common = np.all([np.isfinite(per[f"{c}|hr"].to_numpy(float)) for c in CANDS], axis=0)
    for c in CANDS + DESCRIPTIVE:
        p = per[f"{c}|hr"].to_numpy(float)
        ok = np.isfinite(p)
        s = common & ok
        m = paired_metrics(p[s], y[s])
        rows.append({"candidate": c, "role": "primary" if c in CANDS else "descriptive", "eligible": len(per),
                     "own_clips": int(ok.sum()), "clip_coverage_pct": 100 * ok.mean(), "scored_clips": int(s.sum()),
                     "mae": m["mae"], "rmse": m["rmse"], "pearson_r": m["pearson_r"], "within5_pct": m["acc_5bpm_pct"],
                     "within10_pct": paired_metrics(p[s], y[s], 10.0)["acc_10bpm_pct"], "bias": m["bias"],
                     "const_mae_common": float(np.mean(np.abs(const - y[s])))})
    for a_ in ["PS1", "PS2", "PS3", "PS2-off", "PS3-off", "R0"]:
        r = _cmp(per, a_, "PS0", "hr", "hr", n_boot, seed)
        ok = np.isfinite(per[f"{a_}|hr"].to_numpy(float)) & np.isfinite(per["PS0|hr"].to_numpy(float))
        comps.append({"comparison": f"{a_} - PS0", "const_mae_same_clips": float(np.mean(np.abs(const - y[ok]))), **r})
        c = comps[-1]
        drows = [{"method": "hr", "value": "PS0", "scoring": "common_all", "mae": c["mae_b"], "pearson_r": c["r_b"]},
                 {"method": "hr", "value": a_, "scoring": "common_all", "mae": c["mae_a"], "pearson_r": c["r_a"],
                  "diff_mae_ci_low": c["d_mae_lo"], "diff_mae_ci_high": c["d_mae_hi"],
                  "diff_pearson_r_ci_low": c["d_r_lo"], "diff_pearson_r_ci_high": c["d_r_hi"]}]
        dec[f"{a_} vs PS0"] = decide(drows, ["PS0", a_], ["hr"])["hr"]
    return pd.DataFrame(rows), pd.DataFrame(comps), dec


def rule_train(metrics, comps, dec) -> dict:
    cov = metrics.set_index("candidate").clip_coverage_pct
    mae = metrics.set_index("candidate").mae
    c = comps.set_index("comparison")
    elig = [k for k in ("PS1", "PS2", "PS3") if dec[f"{k} vs PS0"].get("chosen") == k
            and c.loc[f"{k} - PS0", "d_mae"] <= -0.5 and cov[k] >= cov["PS0"] - 1]
    sel = min(elig, key=lambda k: mae[k]) if elig else None
    return {"eligible": elig, "selected": sel, "train_pass": sel is not None}


def rule_val(metrics, comps, selected: str) -> dict:
    cov = metrics.set_index("candidate").clip_coverage_pct
    c = comps.set_index("comparison").loc[f"{selected} - PS0"]
    out = {"selected": selected, "same_direction": bool(c["d_mae"] < 0), "r_not_significantly_lower": bool(not c["d_r_hi"] < 0),
           "coverage_ok": bool(cov[selected] >= cov["PS0"] - 1)}
    out["val_pass"] = out["same_direction"] and out["r_not_significantly_lower"] and out["coverage_ok"]
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P4-2 HR readout on F1 (D78), SRMC only.")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--selected", help="val only: the candidate selected on train (from the train decision.json)")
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
    grid_frac = float(per.grid_ok.sum() / max(per.grid_n.sum(), 1))
    parity_ok = bool(per.parity_maxdiff.max() < 1e-9 and per.parity_missing.max() == 0 and grid_frac >= 0.99)
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-srmc-{a.split}" + ("-SMOKE" if a.limit else ""))
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    meta = {"experiment": "P4-2 (D78)", "split": a.split, "frontend_key": key, "cache": str(CACHE_ROOT),
            "constant_bpm": const, "eligible_clips": len(clips), "scored_rows": len(per),
            "parity_maxdiff": float(per.parity_maxdiff.max()), "parity_missing": int(per.parity_missing.max()),
            "grid_argmax_within_0p5_frac": grid_frac, "parity_ok": parity_ok, "limit": a.limit, "criteria": __doc__}
    if not parity_ok:
        (out / "run_meta.json").write_text(json.dumps(meta | {"scored": False}, indent=2, default=str))
        print(f"PARITY FAILED: not scored; {meta}", file=sys.stderr)
        return 1
    metrics, comps, dec = evaluate(per, const, a.n_boot, a.seed)
    if a.split == "train":
        verdict = rule_train(metrics, comps, dec)
    else:
        verdict = rule_val(metrics, comps, a.selected) if a.selected else {"note": "no candidate selected on train"}
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    (out / "decision.json").write_text(json.dumps({"d27": dec, "d78": verdict}, indent=2, default=str))
    (out / "run_meta.json").write_text(json.dumps(meta | {"scored": True, "elapsed_s": round(time.time() - t0, 1)},
                                                  indent=2, default=str))
    pd.set_option("display.width", 250)
    print(metrics[["candidate", "own_clips", "clip_coverage_pct", "scored_clips", "mae", "rmse", "pearson_r",
                   "within5_pct", "within10_pct", "bias", "const_mae_common"]].round(2).to_string(index=False),
          file=sys.stderr)
    print(comps[["comparison", "clips", "mae_a", "mae_b", "d_mae", "d_mae_lo", "d_mae_hi", "d_r", "d_r_lo", "d_r_hi",
                 "status"]].round(2).to_string(index=False), file=sys.stderr)
    print(json.dumps(verdict, indent=1), f"grid parity {grid_frac:.4f}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
