"""Experiment P2-4 (D54): 2SR on the full-face region vs CHROM-F1 and R0-CHROM.

    python -m facevitals.benchmarks.round1.hr_2sr --dataset srmc --split train
    python -m facevitals.benchmarks.round1.hr_2sr --dataset srmc --split val
    python -m facevitals.benchmarks.round1.hr_2sr --dataset ubfc

Frontend pass per clip and condition (baseline / C4 VGA / C4 QVGA / C5, the D40 recipes and
encodes) that stores the usual RoiObservation cache (forehead, cheeks, ``full_skin``) plus, per
region and frame, pixel count, mean and the RGB correlation C = V^T V / N over the same pixels
(``roi.extract.mask_moments``; parity of the means with the observation is recorded). Replay
harness: the real ``SignalStage`` produces windows, validity and the pipeline's CHROM / gated POS;
2SR is computed on the same windows from the matching C frames through ``twosr_waveform`` (the
``extract_waveform`` path) and the estimator's frequency / range rules. CHROM recomputed in the
harness must equal the pipeline's CHROM (parity), before anything is scored.
Candidates: ``2SR-F1`` (primary), ``CHROM-F1``, ``R0`` (R0-CHROM), ``2SR-R0`` (descriptive).
Rules: D54 (fixed). Labels are used for scoring only; the spent SRMC test split is never used.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import sys
import time
import zlib
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1.constraints import C5_ROOT, CONDITIONS, c5_encode
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import DATA_ROOTS, project
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.contracts import RoiId
from facevitals.datasets.records import read_manifest
from facevitals.evaluation import bootstrap_diff_ci, clip_estimate, paired_metrics
from facevitals.rppg.classical.extract import extract_waveform
from facevitals.rppg.classical.twosr import twosr_waveform
from facevitals.runtime import (
    FrontendStage,
    SignalStage,
    apply_overrides,
    frontend_key,
    load_config,
)
from facevitals.runtime.roi_cache import (
    cache_path,
    load_records,
    save_records,
    write_key_description,
)
from facevitals.signal.spectrum import estimate_frequency

R0_CFG = Path("configs/deployment/round1_classical.yaml")
IDS = ["forehead", "left_cheek", "right_cheek", "full_skin"]
CACHE_ROOT = Path("outputs/roi_cache_2sr")
UBFC_C5_ROOT = Path("datasets/processed/ubfc_c5")
CANDS = ["2SR-F1", "CHROM-F1", "R0", "2SR-R0"]
OUT_ROOT = Path("outputs/benchmarks/hr_2sr")
_OK = {"ok", "out_of_range", "insufficient_samples", "low_quality"}  # window was assessed


def _moments_file(cache_file: Path) -> Path:
    return cache_file.with_name(cache_file.stem + ".moments.npz")


def frontend_clip(job: tuple) -> dict:
    """Frontend + per-region moments on one clip under a condition."""
    clip_id, video, cfg, cache_file, condition = job[:5]
    opts = job[5] if len(job) > 5 else {}  # D74: {"gpu_noise": bool, "moments": bool}
    want_moments = opts.get("moments", True)
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.degradation.simulate import (
        LowLightLinearGPU,
        low_light,
        low_light_linear,
        resize_c4,
    )
    from facevitals.roi.extract import mask_moments, polygon_mask
    from facevitals.roi.full_skin import SCHEME, full_skin_mask
    from facevitals.vision.landmarks import roi_polygons

    cv2.setNumThreads(1)
    cache_file, mfile = Path(cache_file), _moments_file(Path(cache_file))
    stage = None
    try:
        stage = FrontendStage.from_config(cfg)
        dark, bright = cfg["roi"].get("dark_max", 5), cfg["roi"].get("bright_min", 250)
        records, cnt, mean, corr, parity = [], [], [], [], 0.0
        seed = zlib.crc32(clip_id.encode())
        rng = np.random.default_rng(seed) if condition in ("c1", "c1lin") else None
        gpu_sim = LowLightLinearGPU(seed) if condition == "c1lin" and opts.get("gpu_noise") else None
        with VideoFileSource(video) as src:
            for f in src:
                if condition.startswith("c4_"):
                    small, _ = resize_c4(np.asarray(f.rgb), condition[3:])
                    f = dataclasses.replace(f, rgb=np.ascontiguousarray(small))
                elif condition == "c1":  # official recipe on stored values (D70)
                    f = dataclasses.replace(f, rgb=low_light(np.asarray(f.rgb), rng=rng))
                elif condition == "c1lin":  # linear-light sensor model (D73)
                    x = gpu_sim(np.asarray(f.rgb)) if gpu_sim is not None else low_light_linear(np.asarray(f.rgb), rng)
                    f = dataclasses.replace(f, rgb=x)
                r, rec = stage.process(f)
                records.append(rec)
                c_i, m_i, k_i = np.zeros(4, np.int64), np.full((4, 3), np.nan), np.full((4, 3, 3), np.nan)
                tg = r.target
                if want_moments and rec.obs is not None and tg is not None and tg.landmarks_xy is not None:
                    polys = roi_polygons(tg.landmarks_xy, tg.landmark_scheme) or {}
                    masks = [polygon_mask(polys[n], f.rgb.shape[:2]) if n in polys else None for n in IDS[:3]]
                    if tg.landmark_scheme == SCHEME:
                        fm = full_skin_mask(tg.landmarks_xy, f.rgb.shape[:2], cfg["roi"].get("min_valid_pixels", 50))
                        masks.append(None if fm is None else (fm[0].astype(np.uint8) * 255, fm[1], fm[2]))
                    else:
                        masks.append(None)
                    for j, mk in enumerate(masks):
                        if mk is None:
                            continue
                        dk = -1 if stage.gate is not None and stage.gate.active else dark  # D71
                        c_i[j], m_i[j], k_i[j] = mask_moments(f.rgb, *mk, dk, bright)
                        if rec.obs.valid[j]:
                            parity = max(parity, float(np.max(np.abs(m_i[j] - rec.obs.mean_rgb[j]))))
                cnt.append(c_i)
                mean.append(m_i)
                corr.append(k_i)
        save_records(cache_file, records, tuple(RoiId(x) for x in cfg["roi"]["ids"]),
                     {"clip_id": clip_id, "condition": condition})
        if want_moments:
            tmp = mfile.with_name(mfile.stem + ".tmp.npz")
            np.savez_compressed(tmp, count=np.array(cnt), mean=np.array(mean), corr=np.array(corr),
                                mean_parity_max_abs=parity)
            tmp.replace(mfile)
        return {"clip_id": clip_id, "condition": condition, "frames": len(records), "mean_parity": parity, "error": "",
                "low_light_frames": stage.low_light_frames, "low_light_switches": stage.low_light_switches,
                "target_frames": sum(r.target_id is not None for r in records)}
    except Exception as e:  # noqa: BLE001 - report and continue; no partial files left
        for pth in (cache_file, mfile, mfile.with_name(mfile.stem + ".tmp.npz")):
            pth.unlink(missing_ok=True)
        return {"clip_id": clip_id, "condition": condition, "frames": 0, "mean_parity": np.nan,
                "error": f"{type(e).__name__}: {e}"}
    finally:
        if stage is not None:
            stage.close()


def _bpm(est, wave, fs) -> float:
    """Per-ROI frequency in bpm (NaN if no peak), as the estimator computes it before combining."""
    f = estimate_frequency(wave, fs, est.spectral_method, est.band, est.welch_segment_s, est.welch_overlap)
    return f * 60.0 if np.isfinite(f) else float("nan")


def _combine(est, bpms: list[float]) -> float | None:
    """Median of usable ROI values, then the output-range rule (as ``HrEstimator.estimate``)."""
    v = [x for x in bpms if np.isfinite(x)]
    if not v:
        return None
    b = float(np.median(v))
    return b if est.output_range[0] <= b <= est.output_range[1] else None


def _replay(records, corr, tindex, spec, overrides, roi_cols, with_2sr):
    """Pipeline CHROM / gated POS for a geometry, plus harness CHROM (parity) and 2SR per update."""
    cfg = apply_overrides(load_config(R0_CFG), overrides)
    stage = SignalStage.from_config(cfg)
    est = stage.estimator
    out = {"chrom": [], "pos": [], "h_chrom": [], "2sr": [], "ready": 0}
    for rec in records:
        u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, spec)))
        if u is None:
            continue
        out["ready"] += u.buffer_state == "ready"
        out["chrom"].append(u.results["chrom"].value)
        out["pos"].append(u.results["pos"].value)
        h, s = None, None
        if u.results["chrom"].validity.value in _OK:
            bw = stage.buffer.window()
            win = bw.window
            idx = np.array([tindex[float(x)] for x in win.timestamps_s])
            hb, sb = [], []
            for k, roi in enumerate(win.roi_ids):
                if not bw.roi_ready[k]:
                    continue
                cand = extract_waveform(win, "chrom", roi, band=est.band, max_gap_s=est.max_gap_s,
                                        max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                                        detrend_cutoff_hz=est.detrend_cutoff_hz, bandpass_order=est.bandpass_order)
                if cand.valid.all() and not cand.metadata.get("flat"):
                    hb.append(_bpm(est, cand.values, cand.metadata["fs_hz"]))
                if with_2sr:
                    wave, fs, _ = twosr_waveform(win.timestamps_s, win.valid[:, k], corr[idx, roi_cols[k]],
                                                 win.effective_fps, band=est.band, max_gap_s=est.max_gap_s,
                                                 max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                                                 detrend_cutoff_hz=est.detrend_cutoff_hz,
                                                 bandpass_order=est.bandpass_order)
                    if wave is not None:
                        sb.append(_bpm(est, wave, fs))
            h, s = _combine(est, hb), _combine(est, sb)
        out["h_chrom"].append(h)
        out["2sr"].append(s)
    return out


def replay(job: tuple) -> dict | None:
    cache_file, clip, condition = job
    cache_file = Path(cache_file)
    if not cache_file.is_file() or not _moments_file(cache_file).is_file():
        return None
    records, _ = load_records(cache_file)
    corr = np.load(_moments_file(cache_file))["corr"]
    tindex = {float(r.timestamp_s): i for i, r in enumerate(records)}
    row = {"clip_id": clip["clip_id"], "group_id": clip["group_id"], "ref": float(clip["hr_bpm"]),
           "condition": condition}
    f1 = _replay(records, corr, tindex, [("full_skin", ["full_skin"])], ["roi.ids=['full_skin']"], [3], True)
    r0 = _replay(records, corr, tindex, [(r, [r]) for r in IDS[:3]], [], [0, 1, 2], True)
    par = []
    for o in (f1, r0):
        a = np.array([np.nan if v is None else v for v in o["chrom"]])
        b = np.array([np.nan if v is None else v for v in o["h_chrom"]])
        par.append(float(np.nanmax(np.abs(a - b))) if np.isfinite(a).any() else 0.0)
        par.append(int(np.sum(np.isfinite(a) != np.isfinite(b))))
    row |= {"parity_f1_maxdiff": par[0], "parity_f1_validity_mismatch": par[1],
            "parity_r0_maxdiff": par[2], "parity_r0_validity_mismatch": par[3]}
    for name, o, key in (("2SR-F1", f1, "2sr"), ("CHROM-F1", f1, "chrom"), ("R0", r0, "chrom"), ("2SR-R0", r0, "2sr")):
        row[f"{name}|chrom"] = clip_estimate(o[key])  # the CHROM-path output slot of each candidate
        row[f"{name}|valid_updates"] = sum(v is not None for v in o[key])
        row[f"{name}|ready_updates"] = o["ready"]
    row["CHROM-F1|pos_gated"] = clip_estimate(f1["pos"])
    row["R0|pos_gated"] = clip_estimate(r0["pos"])
    return row


def _cmp(d, a, b, out_a, out_b, n_boot, seed):
    y, g = d.ref.to_numpy(float), d.group_id.to_numpy()
    pa, pb = d[f"{a}|{out_a}"].to_numpy(float), d[f"{b}|{out_b}"].to_numpy(float)
    ok = np.isfinite(pa) & np.isfinite(pb)
    ma, mb = paired_metrics(pa[ok], y[ok]), paired_metrics(pb[ok], y[ok])
    r = {"clips": int(ok.sum()), "groups": len(set(g[ok])), "mae_a": ma["mae"], "mae_b": mb["mae"],
         "r_a": ma["pearson_r"], "r_b": mb["pearson_r"]}
    for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r"), ("acc_5bpm_pct", "d_within5")):
        v, lo, hi = bootstrap_diff_ci(g[ok], pa[ok], pb[ok], y[ok], metric, n_boot, seed)
        r |= {key: v, f"{key}_lo": lo, f"{key}_hi": hi}
    r["status"] = ("a significantly better (MAE)" if r["d_mae_hi"] < 0 else
                   "a significantly worse" if (r["d_mae_lo"] > 0 or r["d_r_hi"] < 0) else "inconclusive")
    return r


def evaluate(per: pd.DataFrame, const: float, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, comps, dec = [], [], {}
    for cond in CONDITIONS:
        d = per[per.condition == cond]
        if d.empty:
            continue
        y = d.ref.to_numpy(float)
        common = np.all([np.isfinite(d[f"{c}|chrom"].to_numpy(float)) for c in CANDS], axis=0)
        for c in CANDS:
            p = d[f"{c}|chrom"].to_numpy(float)
            ok = np.isfinite(p)
            own, com = paired_metrics(p[ok], y[ok]), paired_metrics(p[common], y[common])
            vu, ru = d[f"{c}|valid_updates"].sum(), d[f"{c}|ready_updates"].sum()
            rows.append({"condition": cond, "candidate": c, "eligible": len(d), "own_clips": int(ok.sum()),
                         "clip_coverage_pct": 100 * ok.mean(), "valid_update_pct": 100 * vu / ru if ru else np.nan,
                         "own_mae": own["mae"], "own_r": own["pearson_r"], "common_clips": int(common.sum()),
                         "mae": com["mae"], "rmse": com["rmse"], "pearson_r": com["pearson_r"],
                         "within5_pct": com["acc_5bpm_pct"], "bias": com["bias"],
                         "const_mae_common": float(np.mean(np.abs(const - y[common]))),
                         "const_mae_own": float(np.mean(np.abs(const - y[ok])))})
        for a, b, oa, ob in (("2SR-F1", "CHROM-F1", "chrom", "chrom"), ("2SR-F1", "R0", "chrom", "chrom"),
                             ("CHROM-F1", "R0", "chrom", "chrom"), ("2SR-R0", "R0", "chrom", "chrom"),
                             ("CHROM-F1", "R0", "pos_gated", "pos_gated")):
            r = _cmp(d, a, b, oa, ob, n_boot, seed)
            yy = d.ref.to_numpy(float)
            ok = np.isfinite(d[f"{a}|{oa}"].to_numpy(float)) & np.isfinite(d[f"{b}|{ob}"].to_numpy(float))
            comps.append({"condition": cond, "comparison": f"{a} - {b}", "output": oa,
                          "const_mae_same_clips": float(np.mean(np.abs(const - yy[ok]))), **r})
        for ref, cand in (("CHROM-F1", "2SR-F1"), ("R0", "2SR-F1")):
            c = next(x for x in comps if x["condition"] == cond and x["comparison"] == f"{cand} - {ref}")
            drows = [{"method": "chrom", "value": ref, "scoring": "common_all", "mae": c["mae_b"],
                      "pearson_r": c["r_b"]},
                     {"method": "chrom", "value": cand, "scoring": "common_all", "mae": c["mae_a"],
                      "pearson_r": c["r_a"], "diff_mae_ci_low": c["d_mae_lo"], "diff_mae_ci_high": c["d_mae_hi"],
                      "diff_pearson_r_ci_low": c["d_r_lo"], "diff_pearson_r_ci_high": c["d_r_hi"]}]
            dec[f"{cand} vs {ref} @ {cond}"] = decide(drows, [ref, cand], ["chrom"])["chrom"]
    return pd.DataFrame(rows), pd.DataFrame(comps), dec


def rule(metrics: pd.DataFrame, comps: pd.DataFrame, dec: dict) -> dict:
    """D54 split-level criteria for 2SR-F1 over R0 ((b) is read across train / val)."""
    cov = metrics.set_index(["condition", "candidate"]).clip_coverage_pct
    c = comps.set_index(["comparison", "condition", "output"])
    worse = [bool(c.loc[("2SR-F1 - R0", k, "chrom"), "status"] == "a significantly worse")
             for k in ("c4_vga", "c4_qvga", "c5") if ("2SR-F1 - R0", k, "chrom") in c.index]
    out = {"method_d27_2SR-F1_over_CHROM-F1": dec.get("2SR-F1 vs CHROM-F1 @ baseline", {}).get("chosen") == "2SR-F1",
           "a_d27_2SR-F1_over_R0": dec.get("2SR-F1 vs R0 @ baseline", {}).get("chosen") == "2SR-F1",
           "c_coverage_ok": bool(all(cov.get((k, "2SR-F1"), np.nan) >= cov.get((k, "R0"), np.nan) - 1
                                     for k in ("baseline", "c4_vga"))),
           "d_not_worse_under_constraints": not any(worse),
           "e_pos_gated_not_worse": c.loc[("CHROM-F1 - R0", "baseline", "pos_gated"), "status"]
           != "a significantly worse"}
    out["all_split_criteria"] = bool(out["a_d27_2SR-F1_over_R0"] and out["c_coverage_ok"]
                                     and out["d_not_worse_under_constraints"] and out["e_pos_gated_not_worse"])
    return out


def cost_ms(n: int = 30) -> dict:
    """Mac single-thread ms: moments of a 300k-pixel region, and 2SR on a 10 s window at 30 fps (not Pi)."""
    import cv2

    from facevitals.roi.extract import mask_moments
    from facevitals.rppg.classical.twosr import twosr

    cv2.setNumThreads(1)
    rng = np.random.default_rng(0)
    img = rng.integers(20, 230, (1080, 1920, 3), dtype=np.uint8)
    mask = np.zeros((700, 520), np.uint8)
    mask[:, :] = 255
    mask[:120, :] = 0
    t0 = time.perf_counter()
    for _ in range(n):
        mask_moments(img, mask, 700, 200)
    m = 1e3 * (time.perf_counter() - t0) / n
    c = np.array([np.cov(rng.normal(size=(3, 50))) + np.eye(3) * 3 for _ in range(300)])
    t0 = time.perf_counter()
    for _ in range(n):
        twosr(c, 30.0)
    return {"moments_ms_per_frame_300k_px": round(m, 2), "twosr_ms_per_10s_window_30fps": round(
        1e3 * (time.perf_counter() - t0) / n, 2)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P2-4 2SR (D54).")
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
    key, desc = frontend_key(cfg)
    write_key_description(CACHE_ROOT, key, desc | {"moments": "count, mean, corr per region (D54)"})
    ns = SimpleNamespace(splits=a.splits, manifest=a.manifest, clips=None, limit=None)
    const = float(np.median([float(c["hr_bpm"]) for c in _clips(SimpleNamespace(**vars(ns), split="train"))]))
    if a.dataset == "srmc":
        clips, root, c5_root, tag = _clips(SimpleNamespace(**vars(ns), split=a.split)), DATA_ROOTS["srmc"], C5_ROOT, \
            f"srmc-{a.split}"
    else:
        clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                       key=lambda r: r["clip_id"])
        root, c5_root, tag = DATA_ROOTS["ubfc"], UBFC_C5_ROOT, "ubfc"
    clips = clips[:a.limit] if a.limit else clips
    enc_jobs = [(str(root / c["video_path"]), str(c5_root / f"{c['clip_id']}.mp4"), float(c["measured_fps"]))
                for c in clips]
    with ProcessPoolExecutor(max(1, a.workers // 2)) as ex:
        enc = pd.DataFrame(list(ex.map(c5_encode, enc_jobs)))
    jobs = []
    for cond in CONDITIONS:
        for c in clips:
            cid = c["clip_id"] if cond == "baseline" else f"{c['clip_id']}@{cond}"
            cf = cache_path(CACHE_ROOT, key, cid)
            if cf.is_file() and _moments_file(cf).is_file():
                continue
            video = c5_root / f"{c['clip_id']}.mp4" if cond == "c5" else root / c["video_path"]
            jobs.append((cid, str(video), cfg, str(cf), cond))
    print(f"frontend: {len(jobs)} clip-conditions to run", file=sys.stderr)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        fe = pd.DataFrame(list(ex.map(frontend_clip, jobs))) if jobs else pd.DataFrame()
    rjobs = [(str(cache_path(CACHE_ROOT, key, c["clip_id"] if cond == "baseline" else f"{c['clip_id']}@{cond}")),
              c, cond) for cond in CONDITIONS for c in clips]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        per = pd.DataFrame([r for r in ex.map(replay, rjobs, chunksize=2) if r is not None])
    parity = {k: float(per[k].max()) for k in per.columns if k.startswith("parity_")}
    parity_ok = parity["parity_f1_maxdiff"] < 1e-9 and parity["parity_r0_maxdiff"] < 1e-9 and \
        parity["parity_f1_validity_mismatch"] == 0 and parity["parity_r0_validity_mismatch"] == 0
    out = OUT_ROOT / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{tag}" + ("-SMOKE" if a.limit else ""))
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    enc.to_csv(out / "c5_encodes.csv", index=False)
    if len(fe):
        fe.to_csv(out / "frontend.csv", index=False)
    errors = [] if fe.empty else fe[fe.error != ""][["clip_id", "condition", "error"]].to_dict("records")
    meta = {"experiment": "P2-4 (D54)", "dataset": a.dataset, "split": a.split if a.dataset == "srmc" else "",
            "frontend_key": key, "constant_bpm": const, "conditions": CONDITIONS, "harness_parity": parity,
            "harness_parity_ok": bool(parity_ok),
            "mean_parity_max_abs": float(fe.mean_parity.max()) if len(fe) else None,
            "cost_mac": cost_ms(), "frontend_errors": errors, "c5_encode_errors": int((enc.error != "").sum()), "limit": a.limit, "criteria": __doc__}
    if not parity_ok:
        (out / "run_meta.json").write_text(json.dumps(meta | {"scored": False}, indent=2, default=str))
        print(f"HARNESS PARITY FAILED {parity}: not scored; wrote {out}", file=sys.stderr)
        return 1
    metrics, comps, dec = evaluate(per, const, a.n_boot, a.seed)
    verdict = rule(metrics, comps, dec)
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    (out / "decision.json").write_text(json.dumps({"d27": dec, "d54_split_criteria": verdict}, indent=2, default=str))
    (out / "run_meta.json").write_text(json.dumps(meta | {"scored": True, "elapsed_s": round(time.time() - t0, 1)},
                                                  indent=2, default=str))
    pd.set_option("display.width", 250)
    print(metrics[["condition", "candidate", "own_clips", "clip_coverage_pct", "common_clips", "mae", "pearson_r",
                   "within5_pct", "bias", "const_mae_common"]].round(2).to_string(index=False), file=sys.stderr)
    print(comps[["condition", "comparison", "output", "clips", "mae_a", "mae_b", "d_mae", "d_mae_lo", "d_mae_hi", "d_r",
                 "d_r_lo", "d_r_hi", "status"]].round(2).to_string(index=False), file=sys.stderr)
    print(json.dumps(verdict, indent=2), file=sys.stderr)
    print(f"parity {parity}; frontend errors: {len(errors)}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
