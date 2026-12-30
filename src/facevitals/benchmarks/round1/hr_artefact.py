"""Experiment P4-1 (D76): artefact reference regression (background + motion, ridge 0.05) on F1-CHROM.

    python -m facevitals.benchmarks.round1.hr_artefact --dataset ubfc               # U gate
    python -m facevitals.benchmarks.round1.hr_artefact --dataset srmc --split train
    python -m facevitals.benchmarks.round1.hr_artefact --dataset srmc --split val

Stage 1 (original video only). Frontend pass per clip re-runs the frozen frontend (D54 cache key) and
stores a small reference sidecar: per frame the timestamp, the F1 (``full_skin``) mean RGB and the 13
``artefact.reference_features`` values. Parity (P): sidecar timestamps and F1 means must equal the D54
cache exactly. Replay: the D54 cache through the real ``SignalStage``; per update the harness rebuilds
F1 CHROM on the window by the ``extract_waveform`` path (must equal the pipeline's CHROM) and the same
waveform after ``regress_out`` of the window's references (resampled on the same grid, filtered like
the pulse). Candidates: ``F1+AR`` (primary), ``F1``, ``R0``; descriptive ``F1+AR-bg``, ``F1+AR-motion``,
``R0+AR``. Rules: D76 (fixed). Labels for scoring only; the spent SRMC test split is never used.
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

from facevitals.benchmarks.round1.hr_2sr import _OK, CACHE_ROOT, IDS, R0_CFG, _bpm, _cmp, _combine
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import DATA_ROOTS, project
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.datasets.records import read_manifest
from facevitals.evaluation import clip_estimate, paired_metrics
from facevitals.rppg.classical._common import MIN_STD
from facevitals.rppg.classical.artefact import (
    N_FEATURES,
    RIDGE,
    reference_features,
    reference_matrix,
    regress_out,
)
from facevitals.rppg.classical.chrom import chrom
from facevitals.rppg.classical.extract import extract_waveform
from facevitals.runtime import (
    FrontendStage,
    SignalStage,
    apply_overrides,
    frontend_key,
    load_config,
)
from facevitals.runtime.roi_cache import cache_path, load_records
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import bandpass
from facevitals.signal.gaps import check_gaps
from facevitals.signal.resample import resample_uniform

REF_ROOT = Path("outputs/artefact_refs")
OUT_ROOT = Path("outputs/benchmarks/hr_artefact")
CANDS = ["F1+AR", "F1", "R0"]
DESCRIPTIVE = ["F1+AR-bg", "F1+AR-motion", "R0+AR"]
VARIANTS = {"F1+AR": ("bg", "motion"), "F1+AR-bg": ("bg",), "F1+AR-motion": ("motion",)}
F1_COL = IDS.index("full_skin")


def ref_path(key: str, clip_id: str) -> Path:
    return REF_ROOT / key / f"{clip_id}.refs.npz"


# ---------------------------------------------------------------------------- frontend (sidecar)

def frontend_refs(job: tuple) -> dict:
    """Frontend on one original clip: per-frame timestamps, F1 means, references; parity vs the D54 cache."""
    clip_id, video, cfg, out_file, cache_file = job
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.roi.full_skin import SCHEME

    cv2.setNumThreads(1)
    out_file = Path(out_file)
    tmp = out_file.with_name(out_file.stem + ".tmp.npz")
    stage = None
    try:
        stage = FrontendStage.from_config(cfg)
        ts, f1, refs = [], [], []
        with VideoFileSource(video) as src:
            for f in src:
                r, rec = stage.process(f)
                ts.append(rec.timestamp_s)
                f1.append(rec.obs.mean_rgb[F1_COL] if rec.obs is not None and rec.obs.valid[F1_COL]
                          else np.full(3, np.nan))
                tg = r.target
                ok = tg is not None and tg.landmarks_xy is not None and tg.landmark_scheme == SCHEME
                refs.append(reference_features(np.asarray(f.rgb), tg.landmarks_xy) if ok
                            else np.full(N_FEATURES, np.nan))
        ts, f1, refs = np.array(ts), np.array(f1), np.array(refs)
        cached, _ = load_records(Path(cache_file))
        ct = np.array([c.timestamp_s for c in cached])
        cf = np.array([c.obs.mean_rgb[F1_COL] if c.obs is not None and c.obs.valid[F1_COL] else np.full(3, np.nan)
                       for c in cached])
        same_len = len(ct) == len(ts)
        t_diff = float(np.max(np.abs(ct - ts))) if same_len else np.inf
        valid_mismatch = int(np.sum(np.isfinite(cf[:, 0]) != np.isfinite(f1[:, 0]))) if same_len else -1
        both = np.isfinite(cf[:, 0]) & np.isfinite(f1[:, 0]) if same_len else np.zeros(0, bool)
        m_diff = float(np.max(np.abs(cf[both] - f1[both]))) if both.any() else 0.0
        out_file.parent.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(tmp, t=ts, f1=f1, refs=refs, t_diff=t_diff, mean_diff=m_diff,
                            valid_mismatch=valid_mismatch)
        tmp.replace(out_file)
        return {"clip_id": clip_id, "frames": len(ts), "error": "", "t_diff": t_diff, "mean_diff": m_diff,
                "valid_mismatch": valid_mismatch,
                "bg_l_frac": float(np.isfinite(refs[:, 0]).mean()), "bg_r_frac": float(np.isfinite(refs[:, 3]).mean()),
                "frame_frac": float(np.isfinite(refs[:, 6]).mean()), "motion_frac": float(np.isfinite(refs[:, 9]).mean())}
    except Exception as e:  # noqa: BLE001 - report and continue; no partial files left
        for pth in (out_file, tmp):
            pth.unlink(missing_ok=True)
        return {"clip_id": clip_id, "frames": 0, "error": f"{type(e).__name__}: {e}"}
    finally:
        if stage is not None:
            stage.close()


# ---------------------------------------------------------------------------- replay

def _wave(win, k: int, est, refs_t, refs, groups):
    """F1 CHROM by the extract_waveform steps; with ``groups``, references regressed out on the same grid."""
    v = win.valid[:, k]
    if not check_gaps(win.timestamps_s, v, est.max_gap_s, est.max_fill_frac).usable:
        return None, 0.0
    t = win.timestamps_s[v]
    _, rgb, fs = resample_uniform(t, win.mean_rgb[v, k, :], win.effective_fps)
    wave = bandpass(detrend_signal(chrom(rgb, fs), fs, est.detrend, est.detrend_cutoff_hz), fs, est.band,
                    order=est.bandpass_order)
    if groups:
        idx = np.searchsorted(refs_t, t)
        idx = np.clip(idx, 0, len(refs_t) - 1)
        if np.max(np.abs(refs_t[idx] - t)) > 1e-6:
            raise ValueError("reference timestamps do not match the window")
        X = refs[idx]
        full = np.all(np.isfinite(X), axis=0)  # D76: a column with any missing sample in the window is dropped
        R = np.full((len(wave), X.shape[1]), np.nan)
        if full.any():
            R[:, full] = resample_uniform(t, X[:, full], win.effective_fps)[1][:len(wave)]
        M = reference_matrix(R, fs, groups=groups, detrend=est.detrend,
                             detrend_cutoff_hz=est.detrend_cutoff_hz, band=est.band, order=est.bandpass_order)
        wave = regress_out(wave, M, RIDGE)
    return (None if not float(np.std(wave)) > MIN_STD else wave), fs


def _replay(records, spec, overrides, refs_t, refs, variants: dict) -> dict:
    cfg = apply_overrides(load_config(R0_CFG), overrides)
    stage = SignalStage.from_config(cfg)
    est = stage.estimator
    out = {"chrom": [], "h_chrom": [], "ready": 0} | {v: [] for v in variants}
    for rec in records:
        u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, spec)))
        if u is None:
            continue
        out["ready"] += u.buffer_state == "ready"
        out["chrom"].append(u.results["chrom"].value)
        vals = {"h": None} | {v: None for v in variants}
        if u.results["chrom"].validity.value in _OK:
            bw = stage.buffer.window()
            win = bw.window
            acc = {"h": []} | {v: [] for v in variants}
            for k, roi in enumerate(win.roi_ids):
                if not bw.roi_ready[k]:
                    continue
                cand = extract_waveform(win, "chrom", roi, band=est.band, max_gap_s=est.max_gap_s,
                                        max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                                        detrend_cutoff_hz=est.detrend_cutoff_hz, bandpass_order=est.bandpass_order)
                if cand.valid.all() and not cand.metadata.get("flat"):
                    acc["h"].append(_bpm(est, cand.values, cand.metadata["fs_hz"]))
                for name, groups in variants.items():
                    w, fs = _wave(win, k, est, refs_t, refs, groups)
                    if w is not None:
                        acc[name].append(_bpm(est, w, fs))
            vals = {n: _combine(est, a) for n, a in acc.items()}
        out["h_chrom"].append(vals["h"])
        for name in variants:
            out[name].append(vals[name])
    return out


def _arr(v):
    return np.array([np.nan if x is None else x for x in v], float)


def replay(job: tuple) -> dict | None:
    cache_file, refs_file, clip = job
    if not Path(cache_file).is_file() or not Path(refs_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    z = np.load(refs_file)
    rt, R = z["t"], z["refs"]
    f1 = _replay(records, [("full_skin", ["full_skin"])], ["roi.ids=['full_skin']"], rt, R, VARIANTS)
    r0 = _replay(records, [(r, [r]) for r in IDS[:3]], [], rt, R, {"R0+AR": ("bg", "motion")})
    row = {"clip_id": clip["clip_id"], "group_id": clip.get("group_id", clip["clip_id"]), "ref": float(clip["hr_bpm"]),
           "condition": "baseline", "ready": f1["ready"],
           "sidecar_t_diff": float(z["t_diff"]), "sidecar_mean_diff": float(z["mean_diff"]),
           "sidecar_valid_mismatch": int(z["valid_mismatch"])}
    for name, res in (("F1", f1), ("R0", r0)):
        a, b = _arr(res["chrom"]), _arr(res["h_chrom"])
        row[f"parity_{name}_maxdiff"] = float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0
        row[f"parity_{name}_validity_mismatch"] = int(np.sum(np.isfinite(a) != np.isfinite(b)))
        row[f"{name}|hr"] = clip_estimate(res["chrom"])
        row[f"{name}|valid"] = int(np.isfinite(a).sum())
    for name in VARIANTS:
        row[f"{name}|hr"] = clip_estimate(f1[name])
        row[f"{name}|valid"] = sum(v is not None for v in f1[name])
    row["R0+AR|hr"] = clip_estimate(r0["R0+AR"])
    row["R0+AR|valid"] = sum(v is not None for v in r0["R0+AR"])
    row["updates_changed_gt_0p5"] = int(np.sum(np.abs(_arr(f1["F1+AR"]) - _arr(f1["h_chrom"])) > 0.5))
    return row


# ---------------------------------------------------------------------------- scoring

def evaluate(per, const, n_boot, seed):
    rows, comps, dec = [], [], {}
    d = per
    y = d.ref.to_numpy(float)
    common = np.all([np.isfinite(d[f"{c}|hr"].to_numpy(float)) for c in CANDS], axis=0)
    for c in CANDS + DESCRIPTIVE:
        p = d[f"{c}|hr"].to_numpy(float)
        ok = np.isfinite(p)
        m = paired_metrics(p[common & ok], y[common & ok])
        rows.append({"candidate": c, "role": "primary" if c in CANDS else "descriptive", "eligible": len(d),
                     "own_clips": int(ok.sum()), "clip_coverage_pct": 100 * ok.mean(),
                     "scored_clips": int((common & ok).sum()), "mae": m["mae"], "rmse": m["rmse"],
                     "pearson_r": m["pearson_r"], "within5_pct": m["acc_5bpm_pct"],
                     "within10_pct": paired_metrics(p[common & ok], y[common & ok], 10.0)["acc_10bpm_pct"],
                     "bias": m["bias"],
                     "const_mae_common": float(np.mean(np.abs(const - y[common])))})
    pairs = [("F1+AR", "F1"), ("F1+AR", "R0"), ("F1", "R0"), ("F1+AR-bg", "F1"), ("F1+AR-motion", "F1"),
             ("R0+AR", "R0")]
    for a_, b_ in pairs:
        r = _cmp(d, a_, b_, "hr", "hr", n_boot, seed)
        ok = np.isfinite(d[f"{a_}|hr"].to_numpy(float)) & np.isfinite(d[f"{b_}|hr"].to_numpy(float))
        comps.append({"comparison": f"{a_} - {b_}", "const_mae_same_clips": float(np.mean(np.abs(const - y[ok]))), **r})
        c = comps[-1]
        drows = [{"method": "hr", "value": b_, "scoring": "common_all", "mae": c["mae_b"], "pearson_r": c["r_b"]},
                 {"method": "hr", "value": a_, "scoring": "common_all", "mae": c["mae_a"], "pearson_r": c["r_a"],
                  "diff_mae_ci_low": c["d_mae_lo"], "diff_mae_ci_high": c["d_mae_hi"],
                  "diff_pearson_r_ci_low": c["d_r_lo"], "diff_pearson_r_ci_high": c["d_r_hi"]}]
        dec[f"{a_} vs {b_}"] = decide(drows, [b_, a_], ["hr"])["hr"]
    return pd.DataFrame(rows), pd.DataFrame(comps), dec


def rule(metrics, comps, dec, split: str) -> dict:
    cov = metrics.set_index("candidate").clip_coverage_pct
    c = comps.set_index("comparison").loc["F1+AR - F1"]
    out = {"iii_coverage_ok": bool(cov["F1+AR"] >= cov["F1"] - 1)}
    if split == "train":
        out["i_d27_and_gain_ge_0p5"] = bool(dec["F1+AR vs F1"].get("chosen") == "F1+AR" and c["d_mae"] <= -0.5)
    else:
        out["ii_same_direction"] = bool(c["d_mae"] < 0)
        out["ii_r_not_significantly_lower"] = bool(not c["d_r_hi"] < 0)
    out["split_criteria_pass"] = all(out.values())
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P4-1 artefact regression on F1-CHROM (D76).")
    p.add_argument("--dataset", choices=["srmc", "ubfc"], default="srmc")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--limit", type=int, default=None, help="smoke test: first N clips only (not for scoring)")
    a = p.parse_args(argv)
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
    clips = clips[:a.limit] if a.limit else clips
    jobs = [(c["clip_id"], str(root / c["video_path"]), cfg, str(ref_path(key, c["clip_id"])),
             str(cache_path(CACHE_ROOT, key, c["clip_id"])))
            for c in clips if not ref_path(key, c["clip_id"]).is_file()]
    print(f"frontend: {len(jobs)} clips to run", file=sys.stderr)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        fe = pd.DataFrame(list(ex.map(frontend_refs, jobs))) if jobs else pd.DataFrame()
    rjobs = [(str(cache_path(CACHE_ROOT, key, c["clip_id"])), str(ref_path(key, c["clip_id"])), c) for c in clips]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        per = pd.DataFrame([r for r in ex.map(replay, rjobs, chunksize=2) if r is not None])
    parity = {k: float(per[k].max()) for k in per.columns if k.startswith(("parity_", "sidecar_"))}
    parity_ok = (parity["parity_F1_maxdiff"] < 1e-9 and parity["parity_R0_maxdiff"] < 1e-9
                 and parity["parity_F1_validity_mismatch"] == 0 and parity["parity_R0_validity_mismatch"] == 0
                 and parity["sidecar_t_diff"] < 1e-9 and parity["sidecar_mean_diff"] < 1e-9
                 and parity["sidecar_valid_mismatch"] == 0)
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{tag}" + ("-SMOKE" if a.limit else ""))
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    if len(fe):
        fe.to_csv(out / "frontend.csv", index=False)
    errors = [] if fe.empty else fe[fe.error != ""][["clip_id", "error"]].to_dict("records")
    meta = {"experiment": "P4-1 (D76)", "dataset": a.dataset, "split": a.split if a.dataset == "srmc" else "",
            "frontend_key": key, "cache": str(CACHE_ROOT), "refs": str(REF_ROOT / key), "constant_bpm": const,
            "eligible_clips": len(clips), "scored_rows": len(per), "harness_parity": parity,
            "harness_parity_ok": bool(parity_ok), "frontend_errors": errors, "ridge": RIDGE,
            "updates_changed_gt_0p5_total": int(per.updates_changed_gt_0p5.sum()),
            "valid_updates_total": int(per["F1|valid"].sum()), "limit": a.limit, "criteria": __doc__}
    if not parity_ok:
        (out / "run_meta.json").write_text(json.dumps(meta | {"scored": False}, indent=2, default=str))
        print(f"PARITY FAILED {parity}: not scored; wrote {out}", file=sys.stderr)
        return 1
    metrics, comps, dec = evaluate(per, const, a.n_boot, a.seed)
    if a.dataset == "ubfc":
        b = metrics.set_index("candidate")
        verdict = {"U_mae_ok": bool(b.loc["F1+AR", "mae"] <= b.loc["F1", "mae"] + 0.5),
                   "U_coverage_ok": bool(b.loc["F1+AR", "clip_coverage_pct"] >= b.loc["F1", "clip_coverage_pct"])}
        verdict["U_pass"] = all(verdict.values())
    else:
        verdict = rule(metrics, comps, dec, a.split)
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    (out / "decision.json").write_text(json.dumps({"d27": dec, "d76": verdict}, indent=2, default=str))
    (out / "run_meta.json").write_text(json.dumps(meta | {"scored": True, "elapsed_s": round(time.time() - t0, 1)},
                                                  indent=2, default=str))
    pd.set_option("display.width", 250)
    print(metrics[["candidate", "own_clips", "clip_coverage_pct", "scored_clips", "mae", "rmse", "pearson_r",
                   "within5_pct", "within10_pct", "bias", "const_mae_common"]].round(2).to_string(index=False),
          file=sys.stderr)
    print(comps[["comparison", "clips", "mae_a", "mae_b", "d_mae", "d_mae_lo", "d_mae_hi", "d_r", "d_r_lo", "d_r_hi",
                 "status"]].round(2).to_string(index=False), file=sys.stderr)
    print(json.dumps(verdict, indent=1), f"changed updates {meta['updates_changed_gt_0p5_total']} of "
          f"{meta['valid_updates_total']}; frontend errors {len(errors)}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
