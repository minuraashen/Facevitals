"""Whole-video temporal aggregation (Experiment 1 of ROUND1_HR_WHOLE_VIDEO_EXPERIMENT_PROTOCOL).

    python -m facevitals.benchmarks.round1.hr_aggregation --split train
    python -m facevitals.benchmarks.round1.hr_aggregation --split val
    python -m facevitals.benchmarks.round1.hr_aggregation --dataset ubfc            # secondary check

Same frontend cache, extraction, band, 10 s observation window and 1 s updates as the current
pipeline; only the recording-level readout changes:
- ``A_median``: median of the valid window HRs (current ``clip_estimate``);
- ``B_time_mean``: time-weighted mean. Each valid window j covers its actual interval I_j
  (first to last timestamp of the window used). h(t) = mean of the window HRs covering t;
  video HR = integral of h over the union C of covered intervals / |C|. Overlaps are not
  counted twice; nothing is extrapolated outside C;
- ``C_trimmed_mean``: as B after trimming 5 % of represented duration from each HR tail (fixed);
- ``D_whole_spectrum``: per contiguous buffer segment (no reset inside; >= observation window),
  one HR from the whole segment's waveform (same internal POS window / overlap-add, detrend,
  band-pass and periodogram; method HR = median of ROIs as now); several segments combined by
  duration-weighted mean (counted as ``n_multi_segment``).
POS is scored ungated (``pos``) and with the D30 gate (``pos_gated``, A-C only; the gate is a
per-update rule). Constant baseline: training-split median reference, on the same clips.
Time coverage = |C| / video duration (D: covered segment duration / video duration).

Decision (D27, fixed): per method on clips covered by every aggregation, paired group-bootstrap
CIs of MAE and r vs ``A_median``; first rule of ``hr_sweep.decide``; validation must show the same
MAE direction and no significantly lower r. Strata (evaluation only): Resting vs task,
reference HR < 70 / 70-90 / >= 90. GT is never used to choose windows, peaks or ROIs.
"""

from __future__ import annotations

import argparse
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

from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.buffer import BufferState, SignalBuffer
from facevitals.datasets.records import read_manifest
from facevitals.evaluation import bootstrap_diff_ci, clip_estimate, paired_metrics
from facevitals.runtime import SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records
from facevitals.vitals import QualityGate

AGGS = ["A_median", "B_time_mean", "C_trimmed_mean", "D_whole_spectrum"]
TRIM = 0.05
GRID_S = 0.02
HR_BINS = [(0, 70, "<70"), (70, 90, "70-90"), (90, 999, ">=90")]


def time_weighted(intervals: list[tuple[float, float]], values: list[float], trim: float = 0.0) -> tuple[float, float]:
    """(time-weighted HR over the union of intervals, covered duration). Equal weight per window
    covering a time point; optional symmetric trim of the represented duration."""
    if not intervals:
        return float("nan"), 0.0
    lo = min(a for a, _ in intervals)
    hi = max(b for _, b in intervals)
    t = np.arange(lo, hi + GRID_S / 2, GRID_S) + GRID_S / 2
    s, n = np.zeros(t.size), np.zeros(t.size)
    for (a, b), v in zip(intervals, values, strict=True):
        m = (t >= a) & (t < b)
        s[m] += v
        n[m] += 1
    cov = n > 0
    if not cov.any():
        return float("nan"), 0.0
    h = np.sort(s[cov] / n[cov])
    if trim > 0:
        k = int(np.floor(trim * h.size))
        h = h[k: h.size - k] if h.size > 2 * k else h
    return float(h.mean()), float(cov.sum() * GRID_S)


def _segments(records) -> list[tuple[int, int]]:
    """Index ranges [i, j) of records the buffer keeps without a reset."""
    buf = SignalBuffer(window_s=1.0)
    segs, start = [], None
    for i, r in enumerate(records):
        reason = buf.push(r.obs, r.epoch)
        if r.obs is None:
            if start is not None:
                segs.append((start, i))
            start = None
            continue
        if reason is not None and start is not None:
            segs.append((start, i))
            start = None
        if start is None:
            start = i
    if start is not None:
        segs.append((start, len(records)))
    return segs


def analyse(job: tuple) -> dict | None:
    cache_file, cfg, clip = job
    if not Path(cache_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    gate = QualityGate(cfg.get("quality") or {})
    free = apply_overrides(cfg, [f"quality.{k}=null" for k in (cfg.get("quality") or {})])
    stage = SignalStage.from_config(free)
    est = stage.estimator
    methods = list(est.methods)
    cols = methods + (["pos_gated"] if "pos" in methods else [])
    wins = {m: [] for m in cols}
    vals = {m: [] for m in cols}
    rows = []
    ready = 0
    for rec in records:
        u = stage.push(rec)
        if u is None:
            continue
        w = stage.buffer.window().window
        if u.buffer_state == "ready":
            ready += 1
        for m in methods:
            r = u.results[m]
            outs = [(m, r.value)]
            if m == "pos":
                g = r.value if (r.value is not None and not gate.failures("pos", u.quality.get("pos", {}))) else None
                outs.append(("pos_gated", g))
            for name, v in outs:
                vals[name].append(v)
                if v is not None and w is not None:
                    iv = (float(w.timestamps_s[0]), float(w.timestamps_s[-1]))
                    wins[name].append((iv, float(v)))
                    rows.append({"clip_id": clip["clip_id"], "method": name, "t0": iv[0], "t1": iv[1], "hr": float(v)})
    t_all = [r.timestamp_s for r in records]
    dur = float(t_all[-1] - t_all[0]) if len(t_all) > 1 else 0.0
    out = {"clip_id": clip["clip_id"], "subject_id": clip["subject_id"], "group_id": clip.get("group_id", ""),
           "task": clip.get("task", ""), "ref": float(clip["hr_bpm"]), "duration_s": dur, "ready_updates": ready}
    for m in cols:
        ivs = [a for a, _ in wins[m]]
        hs = [b for _, b in wins[m]]
        out[f"{m}|A_median"] = clip_estimate(vals[m])
        out[f"{m}|B_time_mean"], cov = time_weighted(ivs, hs)
        out[f"{m}|C_trimmed_mean"], _ = time_weighted(ivs, hs, TRIM)
        out[f"{m}|cov_ABC"] = cov / dur if dur > 0 else np.nan
        out[f"{m}|n_ok"] = len(hs)
    # D: whole contiguous segments
    win_s = float(cfg["buffer"]["observation_window_s"])
    seg_hr = {m: [] for m in methods}
    seg_dur = []
    for i, j in _segments(records):
        ts = records[j - 1].timestamp_s - records[i].timestamp_s
        if ts < win_s:
            continue
        bc = dict(free["buffer"], observation_window_s=ts - 0.05)
        buf = SignalBuffer.from_config(bc, free["roi"]["ids"])
        for r in records[i:j]:
            buf.push(r.obs, r.epoch)
        bw = buf.window()
        if bw.state is not BufferState.READY:
            continue
        u = est.estimate(bw, records[j - 1].timestamp_s)
        seg_dur.append(ts)
        for m in methods:
            seg_hr[m].append(u.results[m].value)
    out["D_segments"] = len(seg_dur)
    for m in methods:
        pairs = [(h, d) for h, d in zip(seg_hr[m], seg_dur, strict=True) if h is not None]
        out[f"{m}|D_whole_spectrum"] = (float(np.average([h for h, _ in pairs], weights=[d for _, d in pairs]))
                                        if pairs else np.nan)
        out[f"{m}|cov_D"] = sum(d for _, d in pairs) / dur if dur > 0 and pairs else 0.0
    return {"clip": out, "windows": rows}


def evaluate(per: pd.DataFrame, cols: list[str], const: float, n_boot: int, seed: int) -> tuple[list, list, dict]:
    metrics, paired, dec_rows = [], [], []
    ref = per.ref.to_numpy(float)
    subj = per.group_id.to_numpy()  # bootstrap unit: identity group (D33 correction)
    for m in cols:
        aggs = [a for a in AGGS if f"{m}|{a}" in per]
        P = {a: per[f"{m}|{a}"].to_numpy(float) for a in aggs}
        common = np.all([np.isfinite(P[a]) for a in aggs], axis=0)
        for a in aggs:
            own = np.isfinite(P[a])
            row = {"method": m, "aggregation": a, "eligible": len(per), "own_clips": int(own.sum()),
                   "common_clips": int(common.sum())}
            mc = paired_metrics(P[a][common], ref[common]) if common.sum() >= 3 else {}
            row |= {k: mc.get(k) for k in ("mae", "pearson_r", "rmse", "bias", "acc_5bpm_pct")}
            cm = paired_metrics(np.full(common.sum(), const), ref[common]) if common.sum() >= 3 else {}
            row |= {"const_mae_same_clips": cm.get("mae"), "const_within5_same_clips": cm.get("acc_5bpm_pct")}
            cov = per[f"{m}|cov_D"] if a.startswith("D") else per[f"{m}|cov_ABC"]
            row |= {"clip_coverage_pct": 100 * own.mean(), "time_coverage_pct": 100 * float(np.nanmean(cov))}
            d = {}
            for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r")):
                dv, lo, hi = bootstrap_diff_ci(subj[common], P[a][common], P["A_median"][common], ref[common], metric,
                                               n_boot, seed)
                d |= {key: dv, f"{key}_lo": lo, f"{key}_hi": hi}
            row |= d
            metrics.append(row)
            paired.append({"method": m, "aggregation": a, **d})
            dec_rows.append({"method": m, "value": a, "scoring": "common_all", "mae": row["mae"],
                             "pearson_r": row["pearson_r"], "diff_mae_ci_low": d["d_mae_lo"],
                             "diff_mae_ci_high": d["d_mae_hi"], "diff_pearson_r_ci_low": d["d_r_lo"],
                             "diff_pearson_r_ci_high": d["d_r_hi"]})
    decision = {}
    for m in cols:
        aggs = [a for a in AGGS if f"{m}|{a}" in per]
        decision[m] = decide([r for r in dec_rows if r["method"] == m], aggs, [m])[m]
    return metrics, paired, decision


def subgroups(per: pd.DataFrame, cols: list[str], const: float) -> list[dict]:
    out = []
    ref = per.ref.to_numpy(float)
    groups = [("Resting", (per.task == "Resting").to_numpy()), ("Task1-3", per.task.str.startswith("Task").to_numpy())]
    groups += [(f"ref {lab}", (ref >= lo) & (ref < hi)) for lo, hi, lab in HR_BINS]
    for m in cols:
        aggs = [a for a in AGGS if f"{m}|{a}" in per]
        common = np.all([np.isfinite(per[f"{m}|{a}"].to_numpy(float)) for a in aggs], axis=0)
        for name, sel in groups:
            s = sel & common
            if s.sum() < 3:
                continue
            row = {"method": m, "group": name, "n": int(s.sum()),
                   "const_mae": float(np.mean(np.abs(const - ref[s])))}
            for a in aggs:
                p = per[f"{m}|{a}"].to_numpy(float)[s]
                row[f"{a}_mae"] = float(np.mean(np.abs(p - ref[s])))
                row[f"{a}_bias"] = float(np.mean(p - ref[s]))
            out.append(row)
    return out


def thirds(win: pd.DataFrame, per: pd.DataFrame, cols: list[str]) -> list[dict]:
    """Exploratory: early / middle / late third (elapsed time of the window centre) vs the label."""
    out = []
    w = win.merge(per[["clip_id", "ref", "task"]], on="clip_id")
    w["mid"] = (w.t0 + w.t1) / 2
    span = w.groupby("clip_id").mid.agg(["min", "max"])
    w = w.join(span, on="clip_id")
    w["third"] = np.clip(((w.mid - w["min"]) / (w["max"] - w["min"] + 1e-9) * 3).astype(int), 0, 2)
    for m in cols:
        for grp, g in (("all", w[w.method == m]), ("Resting", w[(w.method == m) & (w.task == "Resting")]),
                       ("Task1-3", w[(w.method == m) & w.task.str.startswith("Task")])):
            c = g.groupby(["clip_id", "third"]).hr.median().unstack()
            r = g.groupby("clip_id").ref.first()
            row = {"method": m, "group": grp}
            for k, lab in enumerate(["early", "middle", "late"]):
                if k in c:
                    e = (c[k] - r.loc[c.index]).dropna()
                    row |= {f"{lab}_mae": float(e.abs().mean()), f"{lab}_bias": float(e.mean()),
                            f"{lab}_hr": float(c[k].median())}
            out.append(row)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Whole-video aggregation (Experiment 1).")
    p.add_argument("--dataset", choices=["srmc", "ubfc"], default="srmc")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/hr_aggregation"))
    p.add_argument("--ubfc-level", default="", help="'' for raw, else a compression_test level, e.g. x264_bpp0.15_gop30")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    a = p.parse_args(argv)
    t0 = time.time()
    cfg = apply_overrides(load_config(a.config), a.overrides)
    key, _ = frontend_key(cfg)
    if a.dataset == "srmc":
        clips = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split=a.split, clips=None, limit=None))
        train = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train", clips=None, limit=None))
        const = float(np.median([float(c["hr_bpm"]) for c in train]))
        tag = f"srmc-{a.split}"
    else:
        clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                       key=lambda r: r["clip_id"])
        if a.ubfc_level:
            clips = [dict(c, clip_id=f"{c['clip_id']}@{a.ubfc_level}") for c in clips]
        const = float(np.median([float(c["hr_bpm"]) for c in clips]))  # descriptive only (no UBFC split yet)
        tag = f"ubfc-{a.ubfc_level or 'raw'}"
    jobs = [(str(cache_path(a.cache_root, key, c["clip_id"])), cfg, c) for c in clips]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        res = [r for r in ex.map(analyse, jobs, chunksize=2) if r is not None]
    per = pd.DataFrame([r["clip"] for r in res])
    win = pd.DataFrame([x for r in res for x in r["windows"]])
    cols = [c for c in ["green", "pos", "chrom", "pos_gated"] if f"{c}|A_median" in per]
    for m in cols:  # D is not defined for the per-update gate
        if m == "pos_gated":
            per[f"{m}|D_whole_spectrum"] = np.nan
    metrics, paired, decision = evaluate(per.drop(columns=["pos_gated|D_whole_spectrum"], errors="ignore"),
                                         cols, const, a.n_boot, a.seed)
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{tag}")
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    win.to_csv(out / "per_window.csv", index=False)
    pd.DataFrame(metrics).to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(paired).to_csv(out / "paired_differences.csv", index=False)
    pd.DataFrame(subgroups(per, cols, const)).to_csv(out / "subgroups.csv", index=False)
    if len(win):
        pd.DataFrame(thirds(win, per, cols)).to_csv(out / "thirds.csv", index=False)
    (out / "decision.json").write_text(json.dumps(decision, indent=2))
    (out / "run_meta.json").write_text(json.dumps(
        {"experiment": "whole-video protocol, Experiment 1", "dataset": a.dataset, "split": a.split,
         "ubfc_level": a.ubfc_level, "config_version": cfg.get("config_version"), "frontend_key": key,
         "constant_bpm": const, "trim": TRIM, "n_boot": a.n_boot, "seed": a.seed, "n_clips": len(per),
         "multi_segment_clips": int((per.D_segments > 1).sum()), "criteria": __doc__,
         "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 250)
    show = pd.DataFrame(metrics)[["method", "aggregation", "common_clips", "mae", "d_mae", "d_mae_lo", "d_mae_hi",
                                  "pearson_r", "d_r", "d_r_lo", "d_r_hi", "acc_5bpm_pct", "bias", "const_mae_same_clips",
                                  "clip_coverage_pct", "time_coverage_pct"]]
    print(show.round(3).to_string(index=False), file=sys.stderr)
    print("\n" + json.dumps({m: (d["chosen"], d["why"]) for m, d in decision.items()}), file=sys.stderr)
    print(f"multi-segment clips: {int((per.D_segments > 1).sum())}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
