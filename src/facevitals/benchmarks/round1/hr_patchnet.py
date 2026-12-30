"""Experiment P5-1 (D82): PatchNet (small learned signal-level model) vs F1-CHROM, SRMC only.

    python -m facevitals.benchmarks.round1.hr_patchnet --split train   # 5-fold CV by group inside train
    python -m facevitals.benchmarks.round1.hr_patchnet --split val     # final model (all train) on val, once

Inputs come from the all-region cache (``outputs/roi_cache/59cb9df8c9fe``: 21 patches + ``full_skin``).
F1-CHROM and the update times / validity come from replaying the same cache's ``full_skin`` through the
real ``SignalStage``; the model is applied to the 10 s ending at each OK update and read by the pipeline
steps. Rules: D82 (fixed). Labels for scoring and training targets only; the spent test split is never used.
"""

from __future__ import annotations

import argparse
import dataclasses
import hashlib
import io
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

from facevitals.benchmarks.round1.hr_2sr import CACHE_ROOT, IDS, R0_CFG, _bpm, _cmp
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import project
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.evaluation import clip_estimate, paired_metrics
from facevitals.rppg.classical.extract import extract_waveform
from facevitals.rppg.classical.readout import bpm_grid, geo_fuse, grid_spectrum
from facevitals.rppg.neural import patchnet as pn
from facevitals.runtime import SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import bandpass

ALL_CACHE = Path("outputs/roi_cache/59cb9df8c9fe")
OUT_ROOT = Path("outputs/benchmarks/hr_patchnet")
N_FOLDS = 5
BANDS = [(0, 85), (85, 100), (100, 400)]


def prepare(job: tuple) -> dict:
    """Per clip: segments, F1-CHROM updates (time, value, F1 grid spectrum), F1 parity vs the D54 cache."""
    clip, d54_file = job
    f = ALL_CACHE / f"{clip['clip_id']}.npz"
    records, _ = load_records(f)
    roi_ids = [getattr(r, "value", str(r))
               for r in records[next(i for i, r in enumerate(records) if r.obs is not None)].obs.roi_ids]
    segs = pn.clip_segments(records, roi_ids)
    stage = SignalStage.from_config(apply_overrides(load_config(R0_CFG), ["roi.ids=['full_skin']"]))
    est = stage.estimator
    grid = bpm_grid(est.band)
    ups = []
    for rec in records:
        u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, [("full_skin", ["full_skin"])])))
        if u is None:
            continue
        r = u.results["chrom"]
        q = None
        if r.validity.value == "ok" and r.value is not None:
            win = stage.buffer.window().window
            c = extract_waveform(win, "chrom", win.roi_ids[0], band=est.band, max_gap_s=est.max_gap_s,
                                 max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                                 detrend_cutoff_hz=est.detrend_cutoff_hz, bandpass_order=est.bandpass_order)
            q = grid_spectrum(c.values, c.metadata["fs_hz"], est.band, grid) if c.valid.all() else None
        ups.append((u.output_timestamp_s, r.value if r.validity.value == "ok" else None, q))
    parity = np.nan
    if Path(d54_file).is_file():
        d54, _ = load_records(Path(d54_file))
        if len(d54) == len(records):
            k_a = roi_ids.index("full_skin")
            k_b = [getattr(r, "value", str(r)) for r in next(r for r in d54 if r.obs is not None).obs.roi_ids].index(
                "full_skin")
            diffs = [float(np.max(np.abs(a.obs.mean_rgb[k_a] - b.obs.mean_rgb[k_b])))
                     for a, b in zip(records, d54) if a.obs is not None and b.obs is not None
                     and a.obs.valid[k_a] and b.obs.valid[k_b]]
            parity = max(diffs) if diffs else 0.0
    return {"clip": clip, "segs": segs, "ups": ups, "parity": parity}


def _inputs_at(segs, times):
    """Model inputs for the 10 s ending at each time (None if no full window in one segment)."""
    out = []
    for t in times:
        x = None
        for g in segs:
            end = int(np.floor((t - g.t0) * pn.FS + 1e-6)) + 1
            if 0 < end <= g.x.shape[0] and end >= pn.WIN:
                xx, mk = pn.crop(g, end - pn.WIN, pn.WIN)
                x = pn.window_input(xx, mk)
                break
        out.append(x)
    return out


def score_clip(model, item, est, grid) -> dict:
    lo, hi = est.output_range
    clip = item["clip"]
    times = [t for t, v, _ in item["ups"] if v is not None]
    xs = _inputs_at(item["segs"], times)
    valid = [i for i, x in enumerate(xs) if x is not None]
    waves = pn.predict(model, np.stack([xs[i] for i in valid])) if valid else np.zeros((0, pn.WIN))
    l1, fused = [None] * len(times), [None] * len(times)
    qs = [q for _, v, q in item["ups"] if v is not None]
    for j, i in enumerate(valid):
        w = bandpass(detrend_signal(waves[j], pn.FS, est.detrend, est.detrend_cutoff_hz), pn.FS, est.band,
                     order=est.bandpass_order)
        b = _bpm(est, w, pn.FS)
        l1[i] = b if np.isfinite(b) and lo <= b <= hi else None
        ql = grid_spectrum(w, pn.FS, est.band, grid)
        if ql is not None and qs[i] is not None:
            fz = float(grid[np.argmax(geo_fuse([ql, qs[i]], (0.5, 0.5)))])
            fused[i] = fz if lo <= fz <= hi else None
    f1 = [v for _, v, _ in item["ups"]]
    return {"clip_id": clip["clip_id"], "group_id": clip.get("group_id", clip["clip_id"]), "ref": float(clip["hr_bpm"]),
            "F1|hr": clip_estimate(f1), "L1|hr": clip_estimate(l1), "L1+F1|hr": clip_estimate(fused),
            "F1|valid": len(times), "L1|valid": sum(v is not None for v in l1), "f1_parity_vs_d54": item["parity"]}


def folds_of(groups: list[str], seed: int) -> dict[str, int]:
    g = sorted(set(groups))
    perm = np.random.default_rng(seed).permutation(len(g))
    return {g[p]: i % N_FOLDS for i, p in enumerate(perm)}


def evaluate(per, const, n_boot, seed):
    rows, bands = [], []
    y = per.ref.to_numpy(float)
    common = np.isfinite(per["L1|hr"].to_numpy(float)) & np.isfinite(per["F1|hr"].to_numpy(float))
    for c in ["L1", "F1", "L1+F1"]:
        p = per[f"{c}|hr"].to_numpy(float)
        ok = np.isfinite(p)
        s = common & ok
        m = paired_metrics(p[s], y[s])
        rows.append({"candidate": c, "own_clips": int(ok.sum()), "clip_coverage_pct": 100 * ok.mean(),
                     "scored_clips": int(s.sum()), "mae": m["mae"], "rmse": m["rmse"], "pearson_r": m["pearson_r"],
                     "within5_pct": m["acc_5bpm_pct"], "within10_pct": paired_metrics(p[s], y[s], 10.0)["acc_10bpm_pct"],
                     "bias": m["bias"], "const_mae_common": float(np.mean(np.abs(const - y[s])))})
        for blo, bhi in BANDS:
            sb = s & (y > blo) & (y <= bhi)
            e = p[sb] - y[sb]
            bands.append({"candidate": c, "ref_band": f"{blo}-{bhi}", "clips": int(sb.sum()), "bias": float(e.mean()),
                          "mae": float(np.abs(e).mean())})
    comps, dec = [], {}
    for a_ in ["L1", "L1+F1"]:
        r = _cmp(per, a_, "F1", "hr", "hr", n_boot, seed)
        comps.append({"comparison": f"{a_} - F1", **r})
        c = comps[-1]
        drows = [{"method": "hr", "value": "F1", "scoring": "common_all", "mae": c["mae_b"], "pearson_r": c["r_b"]},
                 {"method": "hr", "value": a_, "scoring": "common_all", "mae": c["mae_a"], "pearson_r": c["r_a"],
                  "diff_mae_ci_low": c["d_mae_lo"], "diff_mae_ci_high": c["d_mae_hi"],
                  "diff_pearson_r_ci_low": c["d_r_lo"], "diff_pearson_r_ci_high": c["d_r_hi"]}]
        dec[f"{a_} vs F1"] = decide(drows, ["F1", a_], ["hr"])["hr"]
    return pd.DataFrame(rows), pd.DataFrame(comps), dec, pd.DataFrame(bands)


def _state_hash(model) -> str:
    import torch

    buf = io.BytesIO()
    torch.save(model.state_dict(), buf)
    return hashlib.sha256(buf.getvalue()).hexdigest()


def cpu_ms_per_window(model, n: int = 50) -> float:
    import torch

    torch.set_num_threads(1)
    x = np.random.default_rng(0).normal(size=(1, pn.IN_CH, pn.WIN)).astype(np.float32)
    pn.predict(model, x)
    t = time.perf_counter()
    for _ in range(n):
        pn.predict(model, x)
    return 1000 * (time.perf_counter() - t) / n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P5-1 PatchNet vs F1-CHROM (D82), SRMC only.")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--workers", type=int, default=13)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    t0 = time.time()
    key54, _ = frontend_key(apply_overrides(load_config(R0_CFG), [f"roi.ids={IDS}"]))
    ns = SimpleNamespace(splits=a.splits, manifest=a.manifest, clips=None, limit=None)
    train_clips = _clips(SimpleNamespace(**vars(ns), split="train"))
    const = float(np.median([float(c["hr_bpm"]) for c in train_clips]))
    eval_clips = train_clips if a.split == "train" else _clips(SimpleNamespace(**vars(ns), split="val"))
    need = {c["clip_id"]: c for c in train_clips + eval_clips}.values()
    jobs = [(c, str(cache_path(CACHE_ROOT, key54, c["clip_id"]))) for c in need if (ALL_CACHE / f"{c['clip_id']}.npz").is_file()]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        items = {it["clip"]["clip_id"]: it for it in ex.map(prepare, jobs, chunksize=2)}
    print(f"prepared {len(items)} clips in {time.time() - t0:.0f} s", file=sys.stderr)
    est = SignalStage.from_config(apply_overrides(load_config(R0_CFG), ["roi.ids=['full_skin']"])).estimator
    grid = bpm_grid(est.band)
    tr = [items[c["clip_id"]] for c in train_clips if c["clip_id"] in items]
    data = lambda its: [(it["segs"], float(it["clip"]["hr_bpm"])) for it in its]
    meta = {"experiment": "P5-1 (D82)", "split": a.split, "cache": str(ALL_CACHE), "constant_bpm": const,
            "train_clips": len(tr), "config": dataclasses.asdict(pn.TrainConfig()), "criteria": __doc__}
    rows = []
    if a.split == "train":
        fold = folds_of([it["clip"]["group_id"] for it in tr], a.seed)
        meta["fold_sizes"] = [sum(fold[it["clip"]["group_id"]] == k for it in tr) for k in range(N_FOLDS)]
        hashes, fold1 = [], None
        for k in range(N_FOLDS):
            fit = [it for it in tr if fold[it["clip"]["group_id"]] != k]
            held = [it for it in tr if fold[it["clip"]["group_id"]] == k]
            assert not {it["clip"]["group_id"] for it in fit} & {it["clip"]["group_id"] for it in held}
            tk = time.time()
            model = pn.train(data(fit))
            hashes.append(_state_hash(model))
            res = [score_clip(model, it, est, grid) | {"fold": k} for it in held]
            rows += res
            if k == 0:
                fold1 = (model, res)
            print(f"fold {k}: fit {len(fit)} held {len(held)} in {time.time() - tk:.0f} s", file=sys.stderr)
        rerun = pn.train(data([it for it in tr if fold[it["clip"]["group_id"]] != 0]))
        r2 = pd.DataFrame([score_clip(rerun, it, est, grid) for it in tr if fold[it["clip"]["group_id"]] == 0])
        r1 = pd.DataFrame(fold1[1])
        m1 = np.nanmean(np.abs(r1["L1|hr"] - r1.ref))
        m2 = np.nanmean(np.abs(r2["L1|hr"] - r2.ref))
        meta |= {"model_sha256_per_fold": hashes, "rerun_fold0_mae": [float(m1), float(m2)],
                 "rerun_ok": bool(abs(m1 - m2) <= 0.2)}
        model = fold1[0]
    else:
        model = pn.train(data(tr))
        meta["model_sha256"] = _state_hash(model)
        ev = [items[c["clip_id"]] for c in eval_clips if c["clip_id"] in items]
        rows = [score_clip(model, it, est, grid) for it in ev]
    meta["cpu_single_thread_ms_per_window_mac"] = cpu_ms_per_window(model)
    meta["parameters"] = int(sum(x.numel() for x in model.parameters()))
    per = pd.DataFrame(rows)
    meta["f1_parity_vs_d54_max"] = float(per.f1_parity_vs_d54.max())
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-srmc-{a.split}")
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    if a.split == "val":
        import torch

        torch.save(model.state_dict(), out / "patchnet_final.pt")
    metrics, comps, dec, bands = evaluate(per, const, a.n_boot, a.seed)
    cov = metrics.set_index("candidate").clip_coverage_pct
    c = comps.set_index("comparison").loc["L1 - F1"]
    if a.split == "train":
        verdict = {"d27_chooses_L1": dec["L1 vs F1"].get("chosen") == "L1", "gain_ge_0p5": bool(c["d_mae"] <= -0.5),
                   "coverage_ok": bool(cov["L1"] >= cov["F1"] - 1)}
        verdict["train_pass"] = all(verdict.values())
    else:
        verdict = {"same_direction": bool(c["d_mae"] < 0), "r_not_significantly_lower": bool(not c["d_r_hi"] < 0),
                   "coverage_ok": bool(cov["L1"] >= cov["F1"] - 1)}
        verdict["val_pass"] = all(verdict.values())
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    bands.to_csv(out / "by_ref_band.csv", index=False)
    (out / "decision.json").write_text(json.dumps({"d27": dec, "d82": verdict}, indent=2, default=str))
    (out / "run_meta.json").write_text(json.dumps(meta | {"elapsed_s": round(time.time() - t0, 1)}, indent=2,
                                                  default=str))
    pd.set_option("display.width", 250)
    print(metrics.round(2).to_string(index=False), file=sys.stderr)
    print(comps[["comparison", "clips", "mae_a", "mae_b", "d_mae", "d_mae_lo", "d_mae_hi", "d_r", "d_r_lo", "d_r_hi",
                 "status"]].round(2).to_string(index=False), file=sys.stderr)
    print(bands.pivot(index="candidate", columns="ref_band", values=["bias", "mae"]).round(1).to_string(),
          file=sys.stderr)
    print(json.dumps(verdict, indent=1), json.dumps({k: meta[k] for k in meta if k.startswith(("rerun", "f1_par",
          "cpu", "param", "fold_sizes"))}), f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
