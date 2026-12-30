"""Spatial extraction ablations (Experiment 2 of ROUND1_HR_WHOLE_VIDEO_EXPERIMENT_PROTOCOL).

    python -m facevitals.benchmarks.round1.hr_spatial --split train          # SRMC (runs the frontend once)
    python -m facevitals.benchmarks.round1.hr_spatial --split val
    python -m facevitals.benchmarks.round1.hr_spatial --dataset ubfc [--ubfc-level x264_bpp0.15_gop30]

The frontend runs once per clip with **all** candidate regions (forehead, cheeks, glabella,
nasal dorsum, 21 patches; cache key differs from the 3-ROI cache). Each variant is a replay of
that cache with regions selected or pooled; everything after the ROI means is the current
pipeline (config r1-classical-0.8: 10 s window, smoothness priors, order-2 band-pass,
periodogram, median of ROI HRs, D30 POS gate, median of 1 s outputs per clip):
- ``R0``: forehead + both cheeks (reference; reproduces the current baseline);
- ``V1_skin_pooled``: forehead + cheeks pooled into one RGB mean (pixel-weighted);
- ``V2_five_rois``: forehead, cheeks, glabella, nasal dorsum; median of 5 ROI HRs;
- ``V3_patch_median``: 21 patches; median of 21 patch HRs;
- ``V4_patch_pooled``: the 21 patches pooled into one RGB mean (same area as V3);
- OMIT (4th method) is computed in every variant; on R0 it is the ``V5`` estimator test.
Pooled ROIs are valid only when every component is valid in that frame (no switching
composition); mean and spatial SD are the exact pixel-weighted pool of the components.

Decision (D27, fixed): per method, variants vs R0 on common clips, paired subject-bootstrap
CIs (resampling unit: ``group_id``, the conservative identity group); validation must show the same MAE direction and no significantly lower r; UBFC raw and
H.264 stress as a degradation check. Constant baseline (training median) on the same clips.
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

from facevitals.benchmarks.round1.hr_baseline import _clips, run_frontend
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.contracts import RoiId, RoiObservation
from facevitals.datasets.records import read_manifest
from facevitals.evaluation import bootstrap_diff_ci, clip_estimate, paired_metrics
from facevitals.roi.extract import pool_stats
from facevitals.runtime import SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records, write_key_description

BASE = ["forehead", "left_cheek", "right_cheek"]
PATCHES = [f"patch_{i:02d}" for i in range(21)]
ALL_IDS = [*BASE, "glabella", "nasal_dorsum", *PATCHES]
METHODS = ["green", "pos", "chrom", "omit"]
VARIANTS = {  # name -> list of (output id, component ids)
    "R0": [(r, [r]) for r in BASE],
    "V1_skin_pooled": [("skin_pooled", BASE)],
    "V2_five_rois": [(r, [r]) for r in [*BASE, "glabella", "nasal_dorsum"]],
    "V3_patch_median": [(p, [p]) for p in PATCHES],
    "V4_patch_pooled": [("patch_pooled", PATCHES)],
}
DATA_ROOTS = {"srmc": Path("datasets/raw/FaceVitals"), "ubfc": Path("datasets/raw/UBFC"),
              "ubfc_level": Path("datasets/processed/ubfc_compressed")}


def project(obs: RoiObservation | None, spec: list[tuple[str, list[str]]]) -> RoiObservation | None:
    """Select / pool cached regions into a variant's ROI layout."""
    if obs is None:
        return None
    idx = {r.value: i for i, r in enumerate(obs.roi_ids)}
    k = len(spec)
    mean, std = np.full((k, 3), np.nan), np.full((k, 3), np.nan)
    count, vis, valid = np.zeros(k, np.int64), np.zeros(k), np.zeros(k, bool)
    for j, (_, comps) in enumerate(spec):
        ii = [idx[c] for c in comps]
        mean[j], std[j], count[j], vis[j], valid[j] = pool_stats(
            obs.mean_rgb[ii], obs.spatial_std_rgb[ii], obs.valid_pixel_count[ii], obs.visibility[ii], obs.valid[ii])
    return RoiObservation(obs.target_id, obs.timestamp_s, obs.sequence_id, tuple(RoiId(o) for o, _ in spec),
                          mean, std, count, vis, valid, obs.motion_px)


def replay_clip(job: tuple) -> dict | None:
    cache_file, cfg, clip = job
    if not Path(cache_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    out = {"clip_id": clip["clip_id"], "subject_id": clip["subject_id"], "group_id": clip.get("group_id", ""),
           "task": clip.get("task", ""),
           "ref": float(clip["hr_bpm"])}
    # region sanity: median over frames of each region's mean RGB and pixel count
    region = {}
    first = next((rec.obs for rec in records if rec.obs is not None), None)
    for i, r in enumerate(first.roi_ids if first is not None else []):
        m = np.array([rec.obs.mean_rgb[i] for rec in records if rec.obs is not None and rec.obs.valid[i]])
        c = np.array([rec.obs.valid_pixel_count[i] for rec in records if rec.obs is not None])
        region[r.value] = {"rgb": m.mean(0).tolist() if len(m) else [np.nan] * 3,
                           "valid_pct": 100 * len(m) / max(len(c), 1), "px": float(np.median(c)) if len(c) else 0}
    for name, spec in VARIANTS.items():
        vcfg = apply_overrides(cfg, [f"roi.ids={[o for o, _ in spec]}", f"rppg.methods={METHODS}"])
        stage = SignalStage.from_config(vcfg)
        vals = {m: [] for m in METHODS}
        for rec in records:
            u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, spec)))
            if u is not None:
                for m in METHODS:
                    vals[m].append(u.results[m].value)
        for m in METHODS:
            out[f"{name}|{m}"] = clip_estimate(vals[m])
            out[f"{name}|{m}|n_ok"] = sum(v is not None for v in vals[m])
    return {"clip": out, "region": region}


def evaluate(per: pd.DataFrame, const: float, n_boot: int, seed: int) -> tuple[pd.DataFrame, dict]:
    rows, dec = [], {}
    ref, subj = per.ref.to_numpy(float), per.group_id.to_numpy()  # bootstrap unit: identity group
    names = list(VARIANTS)
    for m in METHODS:
        P = {v: per[f"{v}|{m}"].to_numpy(float) for v in names}
        common = np.all([np.isfinite(P[v]) for v in names], axis=0)
        drows = []
        for v in names:
            met = paired_metrics(P[v][common], ref[common])
            cm = paired_metrics(np.full(common.sum(), const), ref[common])
            d = {}
            for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r")):
                dv, lo, hi = bootstrap_diff_ci(subj[common], P[v][common], P["R0"][common], ref[common], metric,
                                               n_boot, seed)
                d |= {key: dv, f"{key}_lo": lo, f"{key}_hi": hi}
            rows.append({"method": m, "variant": v, "common_clips": int(common.sum()),
                         "own_clips": int(np.isfinite(P[v]).sum()), "eligible": len(per),
                         "mae": met["mae"], "pearson_r": met["pearson_r"], "rmse": met["rmse"], "bias": met["bias"],
                         "within5_pct": met["acc_5bpm_pct"], "const_mae_same_clips": cm["mae"], **d})
            drows.append({"method": m, "value": v, "scoring": "common_all", "mae": met["mae"],
                          "pearson_r": met["pearson_r"], "diff_mae_ci_low": d["d_mae_lo"],
                          "diff_mae_ci_high": d["d_mae_hi"], "diff_pearson_r_ci_low": d["d_r_lo"],
                          "diff_pearson_r_ci_high": d["d_r_hi"]})
        dec[m] = decide(drows, names, [m])[m]
    # OMIT vs the existing methods on R0 (independent estimator evaluation)
    for other in ("chrom", "pos", "green"):
        a, b = per["R0|omit"].to_numpy(float), per[f"R0|{other}"].to_numpy(float)
        ok = np.isfinite(a) & np.isfinite(b)
        for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r")):
            dv, lo, hi = bootstrap_diff_ci(subj[ok], a[ok], b[ok], ref[ok], metric, n_boot, seed)
            dec.setdefault("omit_vs", {})[f"{other}_{key}"] = [dv, lo, hi]
    return pd.DataFrame(rows), dec


def rescore(a) -> int:
    """Group-bootstrap rescoring of a finished run (point estimates unchanged); writes *_grouped files."""
    per = pd.read_csv(a.rescore / "per_clip.csv")
    groups = {r["clip_id"]: r["group_id"] for r in read_manifest(a.manifest)}
    if "group_id" in per:
        per = per.drop(columns="group_id")
    base = per.clip_id.str.split("@").str[0]
    per.insert(2, "group_id", base.map(groups))
    if per.group_id.isna().any():
        raise SystemExit("clips without group_id in the manifest")
    const = json.loads((a.rescore / "run_meta.json").read_text())["constant_bpm"]
    metrics, dec = evaluate(per, const, a.n_boot, a.seed)
    metrics.to_csv(a.rescore / "metrics_grouped.csv", index=False)
    (a.rescore / "decision_grouped.json").write_text(json.dumps(dec, indent=2, default=float))
    print(f"{a.rescore.name}: {per.subject_id.nunique()} subject ids, {per.group_id.nunique()} groups", file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Spatial extraction ablations (Experiment 2).")
    p.add_argument("--dataset", choices=["srmc", "ubfc"], default="srmc")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--ubfc-level", default="")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/hr_spatial"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--rescore", type=Path, default=None,
                   help="re-evaluate an existing run's per_clip.csv with group_id bootstrap (no replay)")
    a = p.parse_args(argv)
    if a.rescore is not None:
        return rescore(a)
    t0 = time.time()
    cfg = apply_overrides(load_config(a.config), [f"roi.ids={ALL_IDS}"])
    key, desc = frontend_key(cfg)
    write_key_description(a.cache_root, key, desc)
    train = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train", clips=None, limit=None))
    const = float(np.median([float(c["hr_bpm"]) for c in train]))
    if a.dataset == "srmc":
        clips, root = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split=a.split, clips=None,
                                             limit=None)), DATA_ROOTS["srmc"]
        tag = f"srmc-{a.split}"
    else:
        clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                       key=lambda r: r["clip_id"])
        root = DATA_ROOTS["ubfc"]
        if a.ubfc_level:
            clips = [dict(c, clip_id=f"{c['clip_id']}@{a.ubfc_level}", video_path=f"{a.ubfc_level}/{c['clip_id']}.mp4")
                     for c in clips]
            root = DATA_ROOTS["ubfc_level"]
        const = float(np.median([float(c["hr_bpm"]) for c in clips]))  # descriptive only
        tag = f"ubfc-{a.ubfc_level or 'raw'}"
    fe = run_frontend(SimpleNamespace(data_root=root, cache_root=a.cache_root, workers=a.workers), cfg, clips, key)
    errors = [(r["clip_id"], r["error"]) for r in fe if r["error"]]
    jobs = [(str(cache_path(a.cache_root, key, c["clip_id"])), cfg, c) for c in clips]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        res = [r for r in ex.map(replay_clip, jobs, chunksize=2) if r is not None]
    per = pd.DataFrame([r["clip"] for r in res])
    metrics, dec = evaluate(per, const, a.n_boot, a.seed)
    regions = []
    for r in res:
        for name, d in r["region"].items():
            regions.append({"clip_id": r["clip"]["clip_id"], "region": name, "r": d["rgb"][0], "g": d["rgb"][1],
                            "b": d["rgb"][2], "valid_pct": d["valid_pct"], "px": d["px"]})
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{tag}")
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    pd.DataFrame(regions).to_csv(out / "regions.csv", index=False)
    pd.DataFrame(fe).to_csv(out / "frontend.csv", index=False)
    (out / "decision.json").write_text(json.dumps(dec, indent=2, default=float))
    (out / "run_meta.json").write_text(json.dumps(
        {"experiment": "whole-video protocol, Experiment 2", "dataset": a.dataset, "split": a.split,
         "ubfc_level": a.ubfc_level, "frontend_key": key, "config_version": cfg.get("config_version"),
         "constant_bpm": const, "n_clips": len(per), "frontend_errors": errors, "criteria": __doc__,
         "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 250)
    print(metrics[["method", "variant", "common_clips", "mae", "d_mae", "d_mae_lo", "d_mae_hi", "pearson_r", "d_r",
                   "d_r_lo", "d_r_hi", "within5_pct", "bias", "const_mae_same_clips"]].round(3).to_string(index=False),
          file=sys.stderr)
    print("\n" + json.dumps({m: (d["chosen"], d["why"]) for m, d in dec.items() if m in METHODS}), file=sys.stderr)
    print("OMIT vs others (diff, lo, hi): " + json.dumps(dec["omit_vs"], default=lambda x: round(float(x), 3)),
          file=sys.stderr)
    print(f"frontend errors: {len(errors)}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
