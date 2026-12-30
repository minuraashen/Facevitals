"""Experiment 2B: does pooling skin RGB before pulse extraction give more reliable SRMC pulse information?

    python -m facevitals.benchmarks.round1.hr_pooling                                   # SRMC train
    python -m facevitals.benchmarks.round1.hr_pooling --dataset ubfc [--ubfc-level x264_bpp0.15_gop30]

Frozen candidates (no new layouts; median readout, 10 s window, filters and extraction as
r1-classical-0.8), replayed from the Experiment 2 all-region caches:
- ``R0``: forehead + both cheeks, median of the 3 ROI HRs (current default);
- ``V1``: the same 3 ROIs pooled into one RGB mean (simple pooling control);
- ``V4``: the 21 face-frame patches pooled into one RGB mean (primary candidate).
Primary contrast V4 vs R0; V1 vs R0 is the control. Methods: CHROM and **ungated** POS (the D30
gate is switched off during replay so pooling is not confounded with which windows the gate
accepts); the frozen D30 gate (|CHROM-POS| <= 6.5918 bpm, computed within each variant) is
reported as a separate contrast ``pos_gated``.

Scoring: paired metrics on (a) clips where all of R0, V1, V4 give an estimate and (b) clips
where R0 and V4 both do; constant baseline (training median) on each exact population;
group-bootstrap CIs (unit ``group_id``, 2000 resamples, seed 2027) and the D27 rule. SRMC
breakdowns: Resting vs task, reference HR range, recording format (codec, resolution,
rotation), identity group (paired |error| changes, leave-one-group-out r changes).

Candidate structure (input to the Experiment 3 tracking decision): every 5th ready window, the
rank of the reference frequency among in-band spectral peaks of each extracted trace (R0: each
ROI; V1/V4: the pooled trace), against 20 repeated decoys (other identity groups' clip
references, fixed seed). SRMC uses the clip label for every window (an average, not a
window truth; decoys calibrate what chance looks like); UBFC uses the synchronized PPG HR of
the window. Reference values are used for scoring and this diagnostic only.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import subprocess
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
from facevitals.benchmarks.round1.hr_diagnostic import _ppg_hr, _ubfc_window_ref, spectrum_stats
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS, DATA_ROOTS, VARIANTS, project
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.datasets.records import read_manifest
from facevitals.datasets.ubfc import load_ubfc_reference
from facevitals.evaluation import bootstrap_diff_ci, clip_estimate, paired_metrics
from facevitals.rppg.classical import extract_waveform
from facevitals.runtime import SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records
from facevitals.signal.spectrum import band_spectrum
from facevitals.vitals import QualityGate

CANDS = {"R0": VARIANTS["R0"], "V1": VARIANTS["V1_skin_pooled"], "V4": VARIANTS["V4_patch_pooled"],
         # D33 follow-up: V4 without the top forehead row (patch_00-02 cross the mesh face oval in 35-52 %
         # of frames); dropped from the pool, polygons unchanged (no new extraction)
         "V4m": [("patch_pooled", [p for p in VARIANTS["V4_patch_pooled"][0][1]
                                   if p not in ("patch_00", "patch_01", "patch_02")])]}
# D44 (pre-registered): forehead-mark exclusion and its equal-area control, same polygons and rules
_V4P = VARIANTS["V4_patch_pooled"][0][1]
CANDS["V4x18"] = [("patch_pooled", [p for p in _V4P if p != "patch_18"])]
CANDS["V4xctrl"] = [("patch_pooled", [p for p in _V4P if p not in ("patch_06", "patch_13", "patch_16")])]
DEFAULT_CANDS = ["R0", "V1", "V4"]
METHODS = ["chrom", "pos"]
COLS = ["chrom", "pos", "pos_gated"]
N_DECOYS, SPEC_EVERY = 20, 5


def replay(job: tuple) -> dict | None:
    cache_file, cfg, clip, decoys, dataset, cands = job
    if not Path(cache_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    gate = QualityGate(cfg.get("quality") or {})
    ref_series = None
    if dataset == "ubfc":
        ref_series = _ubfc_window_ref(load_ubfc_reference(DATA_ROOTS["ubfc"], clip),
                                      np.array([r.timestamp_s for r in records]))
    out = {k: clip.get(k, "") for k in ("clip_id", "subject_id", "group_id", "task")} | {"ref": float(clip["hr_bpm"])}
    spec_rows = []
    for name in cands:
        spec = CANDS[name]
        vcfg = apply_overrides(cfg, [f"roi.ids={[o for o, _ in spec]}", f"rppg.methods={METHODS}"]
                               + [f"quality.{k}=null" for k in (cfg.get("quality") or {})])
        stage = SignalStage.from_config(vcfg)
        est = stage.estimator
        vals = {c: [] for c in COLS}
        k_ready = 0
        for rec in records:
            u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, spec)))
            if u is None:
                continue
            for m in METHODS:
                vals[m].append(u.results[m].value)
            v = u.results["pos"].value
            vals["pos_gated"].append(v if v is not None and not gate.failures("pos", u.quality.get("pos", {})) else None)
            win = stage.buffer.window().window
            if win is None or u.buffer_state != "ready":
                continue
            k_ready += 1
            if k_ready % SPEC_EVERY:
                continue
            t0, t1 = float(win.timestamps_s[0]), float(win.timestamps_s[-1])
            ref_bpm = float(clip["hr_bpm"]) if ref_series is None else _ppg_hr(*ref_series, t0, t1)
            if not np.isfinite(ref_bpm):
                continue
            for m in METHODS:
                for roi_hr in u.per_roi[m]:
                    if not roi_hr.usable:
                        continue
                    roi = next(x for x in win.roi_ids if x.value == roi_hr.roi)
                    wave = extract_waveform(win, m, roi, band=est.band, max_gap_s=est.max_gap_s,
                                            max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                                            detrend_cutoff_hz=est.detrend_cutoff_hz,
                                            bandpass_order=est.bandpass_order, **est.method_kwargs.get(m, {}))
                    sp = band_spectrum(wave.values, wave.metadata["fs_hz"], est.band)
                    if sp is None:
                        continue
                    f, p = sp
                    st = spectrum_stats(f, p, ref_bpm / 60)
                    dr = [spectrum_stats(f, p, d / 60)["ref_rank"] for d in decoys]
                    spec_rows.append({"clip_id": clip["clip_id"], "group_id": clip.get("group_id", ""),
                                      "variant": name, "method": m, "roi": roi_hr.roi, "t_s": t1,
                                      "ref_bpm": ref_bpm, "est_bpm": roi_hr.bpm, "ref_rank": st["ref_rank"],
                                      "decoy_top1": float(np.mean([r == 1 for r in dr])),
                                      "decoy_top3": float(np.mean([1 <= r <= 3 for r in dr]))})
        for c in COLS:
            out[f"{name}|{c}"] = clip_estimate(vals[c])
            out[f"{name}|{c}|n_ok"] = sum(v is not None for v in vals[c])
    return {"clip": out, "spec": spec_rows}


def _ci(groups, a, b, ref, metric, n_boot, seed):
    return bootstrap_diff_ci(groups, a, b, ref, metric, n_boot, seed)


def evaluate(per: pd.DataFrame, const: float, n_boot: int, seed: int,
             cands: list[str] = DEFAULT_CANDS) -> tuple[pd.DataFrame, dict]:
    ref, grp = per.ref.to_numpy(float), per.group_id.to_numpy()
    rows, dec = [], {}
    for c in COLS:
        P = {v: per[f"{v}|{c}"].to_numpy(float) for v in cands}
        pops = {"all": np.all([np.isfinite(P[v]) for v in cands], axis=0)} | {
            f"r0_{v.lower()}": np.isfinite(P["R0"]) & np.isfinite(P[v]) for v in cands[1:]}
        for pop, sel in pops.items():
            variants = list(cands) if pop == "all" else ["R0", next(v for v in cands if v.lower() == pop[3:])]
            drows = []
            cm = paired_metrics(np.full(sel.sum(), const), ref[sel])
            for v in variants:
                met = paired_metrics(P[v][sel], ref[sel])
                d = {}
                for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r"), ("acc_5bpm_pct", "d_within5")):
                    dv, lo, hi = _ci(grp[sel], P[v][sel], P["R0"][sel], ref[sel], metric, n_boot, seed)
                    d |= {key: dv, f"{key}_lo": lo, f"{key}_hi": hi}
                rows.append({"method": c, "population": pop, "variant": v, "clips": int(sel.sum()),
                             "groups": len(set(grp[sel])), "eligible": len(per),
                             "own_clips": int(np.isfinite(P[v]).sum()), "mae": met["mae"],
                             "pearson_r": met["pearson_r"], "rmse": met["rmse"], "bias": met["bias"],
                             "within5_pct": met["acc_5bpm_pct"], "const_mae_same_clips": cm["mae"],
                             "const_within5_same_clips": cm["acc_5bpm_pct"], **d})
                drows.append({"method": c, "value": v, "scoring": "common_all", "mae": met["mae"],
                              "pearson_r": met["pearson_r"], "diff_mae_ci_low": d["d_mae_lo"],
                              "diff_mae_ci_high": d["d_mae_hi"], "diff_pearson_r_ci_low": d["d_r_lo"],
                              "diff_pearson_r_ci_high": d["d_r_hi"]})
            if pop != "all":
                dec[f"{c}|{pop}"] = decide(drows, variants, [c])[c]
    return pd.DataFrame(rows), dec


def breakdowns(per: pd.DataFrame, n_boot: int, seed: int,
               cands: list[str] = DEFAULT_CANDS) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    per = per.copy()
    per["task_group"] = np.where(per.task.eq("Resting"), "Resting", "Task1-3")
    per["hr_range"] = pd.cut(per.ref, [0, 70, 90, 400], right=False, labels=["<70", "70-90", ">=90"]).astype(str)
    rows, grows, loo = [], [], []
    for c in ("chrom", "pos"):
        for v in cands[1:]:
            a, b = per[f"{v}|{c}"].to_numpy(float), per[f"R0|{c}"].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            d = per[ok]
            av, bv, ref, grp = a[ok], b[ok], d.ref.to_numpy(float), d.group_id.to_numpy()
            for col in ("task_group", "hr_range", "format"):
                for lvl, idx in d.groupby(col).indices.items():
                    if len(idx) < 3:
                        continue
                    mv, mr = paired_metrics(av[idx], ref[idx]), paired_metrics(bv[idx], ref[idx])
                    dm = _ci(grp[idx], av[idx], bv[idx], ref[idx], "mae", n_boot, seed)
                    rows.append({"method": c, "variant": v, "by": col, "level": lvl, "clips": len(idx),
                                 "groups": len(set(grp[idx])), "mae_r0": mr["mae"], "mae_v": mv["mae"],
                                 "d_mae": dm[0], "d_mae_lo": dm[1], "d_mae_hi": dm[2], "r_r0": mr["pearson_r"],
                                 "r_v": mv["pearson_r"], "bias_r0": mr["bias"], "bias_v": mv["bias"]})
            # identity groups: paired change in mean |error|
            g = pd.DataFrame({"group_id": grp, "d_abs": np.abs(av - ref) - np.abs(bv - ref)}).groupby("group_id").d_abs
            gm = g.mean()
            grows.append({"method": c, "variant": v, "groups": len(gm), "pct_groups_better": 100 * (gm < 0).mean(),
                          "pct_groups_worse": 100 * (gm > 0).mean(), "median_group_d_abs": gm.median(),
                          "worst5_sum": gm.nlargest(5).sum(), "best5_sum": gm.nsmallest(5).sum(),
                          "total_sum": gm.sum()})
            # leave-one-group-out change in the r gain
            full = paired_metrics(av, ref)["pearson_r"] - paired_metrics(bv, ref)["pearson_r"]
            infl = []
            for gid in sorted(set(grp)):
                k = grp != gid
                infl.append((gid, paired_metrics(av[k], ref[k])["pearson_r"] - paired_metrics(bv[k], ref[k])["pearson_r"]))
            vals = np.array([x for _, x in infl])
            top = [gid for gid, x in sorted(infl, key=lambda t: t[1])[:5]]  # removal lowers the gain most
            k = ~np.isin(grp, top)
            drop5 = paired_metrics(av[k], ref[k])["pearson_r"] - paired_metrics(bv[k], ref[k])["pearson_r"]
            loo.append({"method": c, "variant": v, "d_r_full": full, "d_r_loo_min": vals.min(),
                        "d_r_loo_max": vals.max(), "d_r_without_5_most_influential_groups": drop5,
                        "clips_in_those_groups": int((~k).sum())})
    return pd.DataFrame(rows), pd.DataFrame(grows), pd.DataFrame(loo)


def candidate_structure(spec: pd.DataFrame) -> pd.DataFrame:
    if spec.empty:
        return spec
    s = spec.assign(top1=spec.ref_rank.eq(1), top3=spec.ref_rank.between(1, 3),
                    second_third=spec.ref_rank.between(2, 3))
    g = s.groupby(["variant", "method"]).agg(windows=("top1", "size"), ref_top1=("top1", "mean"),
                                             decoy_top1=("decoy_top1", "mean"), ref_top3=("top3", "mean"),
                                             decoy_top3=("decoy_top3", "mean"),
                                             ref_rank2_3=("second_third", "mean")).reset_index()
    g["top1_excess"] = g.ref_top1 - g.decoy_top1
    g["top3_excess"] = g.ref_top3 - g.decoy_top3
    g["rank2_3_excess"] = g.ref_rank2_3 - (g.decoy_top3 - g.decoy_top1)
    return g


def _format(path: Path, rotation: str) -> str:
    try:
        o = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                       "stream=codec_name,width,height", "-of", "json", str(path)],
                                      capture_output=True, text=True, check=True).stdout)["streams"][0]
        return f"{o['codec_name']} {max(o['width'], o['height'])}p rot{rotation or 0}"
    except Exception:  # noqa: BLE001
        return "unknown"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Experiment 2B: pooled RGB (R0 vs V1 vs V4).")
    p.add_argument("--dataset", choices=["srmc", "ubfc"], default="srmc")
    p.add_argument("--ubfc-level", default="")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/hr_pooling"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--candidates", nargs="+", default=DEFAULT_CANDS, choices=list(CANDS),
                   help="first must be R0 (reference)")
    p.add_argument("--tag", default="")
    a = p.parse_args(argv)
    t0 = time.time()
    cfg = apply_overrides(load_config(a.config), [f"roi.ids={ALL_IDS}"])
    key, _ = frontend_key(cfg)
    train = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train", clips=None, limit=None))
    const = float(np.median([float(c["hr_bpm"]) for c in train]))
    if a.dataset == "srmc":
        clips, tag = train, "srmc-train"  # validation is not revisited (development evidence only)
    else:
        clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                       key=lambda r: r["clip_id"])
        if a.ubfc_level:
            clips = [dict(c, clip_id=f"{c['clip_id']}@{a.ubfc_level}", video_path=f"{a.ubfc_level}/{c['clip_id']}.mp4")
                     for c in clips]
        const = float(np.median([float(c["hr_bpm"]) for c in clips]))  # descriptive only
        tag = f"ubfc-{a.ubfc_level or 'raw'}"
    missing = [c["clip_id"] for c in clips if not cache_path(a.cache_root, key, c["clip_id"]).is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} clips lack the Experiment 2 all-region cache (run hr_spatial first)")
    rng = np.random.default_rng(a.seed)
    jobs = []
    for c in clips:
        pool = [float(o["hr_bpm"]) for o in clips if o["group_id"] != c["group_id"]]
        jobs.append((str(cache_path(a.cache_root, key, c["clip_id"])), cfg, c,
                     list(rng.choice(pool, N_DECOYS, replace=len(pool) < N_DECOYS)), a.dataset, a.candidates))
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        res = [r for r in ex.map(replay, jobs, chunksize=2) if r is not None]
    per = pd.DataFrame([r["clip"] for r in res])
    root = DATA_ROOTS["srmc"] if a.dataset == "srmc" else (DATA_ROOTS["ubfc_level"] if a.ubfc_level else DATA_ROOTS["ubfc"])
    fmt = {c["clip_id"]: _format(root / c["video_path"], c.get("rotation_deg", "0")) for c in clips}
    per["format"] = per.clip_id.map(fmt)
    spec = pd.DataFrame([x for r in res for x in r["spec"]])
    metrics, dec = evaluate(per, const, a.n_boot, a.seed, a.candidates)
    cs = candidate_structure(spec)
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{tag}" + (f"-{a.tag}" if a.tag else ""))
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    spec.to_csv(out / "spectra.csv.gz", index=False)
    cs.to_csv(out / "candidate_structure.csv", index=False)
    (out / "decision.json").write_text(json.dumps(dec, indent=2, default=float))
    pd.set_option("display.width", 250)
    if a.dataset == "srmc":
        br, gr, loo = breakdowns(per, a.n_boot, a.seed, a.candidates)
        br.to_csv(out / "breakdowns.csv", index=False)
        gr.to_csv(out / "identity_groups.csv", index=False)
        loo.to_csv(out / "leave_one_group_out.csv", index=False)
        print(br.round(2).to_string(index=False), "\n", gr.round(2).to_string(index=False), "\n",
              loo.round(3).to_string(index=False), file=sys.stderr)
    (out / "run_meta.json").write_text(json.dumps(
        {"experiment": "whole-video protocol, Experiment 2B (pooled RGB)", "dataset": a.dataset,
         "ubfc_level": a.ubfc_level, "frontend_key": key, "config_version": cfg.get("config_version"),
         "constant_bpm": const, "n_clips": len(per), "criteria": __doc__, "elapsed_s": round(time.time() - t0, 1)},
        indent=2))
    print(metrics[["method", "population", "variant", "clips", "groups", "mae", "d_mae", "d_mae_lo", "d_mae_hi",
                   "pearson_r", "d_r", "d_r_lo", "d_r_hi", "within5_pct", "const_mae_same_clips"]]
          .round(3).to_string(index=False), file=sys.stderr)
    print("\n" + json.dumps({k: (v["chosen"], v["why"]) for k, v in dec.items()}, indent=1), file=sys.stderr)
    print("\n" + cs.round(3).to_string(index=False), file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
