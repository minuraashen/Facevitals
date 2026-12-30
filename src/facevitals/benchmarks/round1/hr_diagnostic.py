"""Why do HR estimates not follow the reference? Diagnostic only (no pipeline change).

    python -m facevitals.benchmarks.round1.hr_diagnostic --dataset srmc            # SRMC train split
    python -m facevitals.benchmarks.round1.hr_diagnostic --dataset ubfc            # UBFC-rPPG sanity check
    python -m facevitals.benchmarks.round1.hr_diagnostic --noise                   # pure-noise simulation

Replays the cached frontend records with the current config. At every update and for every
method and usable ROI, the band periodogram of the waveform is compared with the reference
frequency (used here for analysis only, never fed back):
- ``ref_rank``: rank of the largest spectral peak within +-0.1 Hz of the reference among all
  in-band peaks (1 = the estimator's choice; 0 = no peak there);
- ``ref_pct``: percentile of the power in a +-0.1 Hz window at the reference among the same
  window at every in-band frequency (pure noise: about 0.5 on average);
- ``oracle_bpm``: of the three largest peaks, the one closest to the reference (an upper bound
  for a better peak selector; never a method);
- the mean normalised spectrum excluding +-0.15 Hz around the reference (noise shape);
- the same statistics against a **decoy** reference (another clip's reference HR: the clip
  half-way round the sorted clip list), the null baseline: what rank / percentile / oracle
  look like when the "reference" has nothing to do with the video.
SRMC reference: the clip's PR reading. UBFC: per window, the dominant frequency of the contact
PPG over the same seconds (DATASET_2: one sample per frame; DATASET_1: own clock, aligned at the
first sample), plus the clip median of the HR series for clip-level scores.
Outputs: ``outputs/diagnostics/hr/<run>/`` (numbers only, no images).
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
from scipy.signal import find_peaks

from facevitals.benchmarks.round1.hr_baseline import _clips, run_frontend
from facevitals.contracts import ROI_ORDER, RoiObservation
from facevitals.datasets.records import read_manifest
from facevitals.datasets.ubfc import load_ubfc_reference
from facevitals.evaluation import clip_estimate, paired_metrics
from facevitals.rppg.classical import extract_waveform
from facevitals.runtime import SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records, write_key_description
from facevitals.signal.filters import bandpass
from facevitals.signal.spectrum import band_spectrum, dominant_frequency

GRID = np.round(np.arange(0.70, 3.0001, 0.01), 2)
REF_HW, NOISE_EXCL = 0.1, 0.15
DATA_ROOTS = {"srmc": Path("datasets/raw/FaceVitals"), "ubfc": Path("datasets/raw/UBFC")}


def spectrum_stats(f: np.ndarray, p: np.ndarray, f_ref: float) -> dict:
    """Rank / percentile of the reference frequency in one band spectrum, and the oracle peak."""
    idx, _ = find_peaks(p)
    if idx.size == 0:
        idx = np.array([int(np.argmax(p))])
    order = idx[np.argsort(p[idx])[::-1]]
    near = order[np.abs(f[order] - f_ref) <= REF_HW]
    rank = int(np.where(order == near[0])[0][0] + 1) if near.size else 0
    df = f[1] - f[0]
    w = max(1, round(float(REF_HW / df)))
    win = np.convolve(p, np.ones(2 * w + 1), mode="same")
    k = int(np.argmin(np.abs(f - f_ref)))
    pct = float((win < win[k]).mean())
    top = f[order[:3]]
    oracle = float(top[np.argmin(np.abs(top - f_ref))] * 60)
    return {"ref_rank": rank, "ref_pct": pct, "oracle_bpm": oracle, "n_peaks": int(idx.size)}


def _ubfc_window_ref(ref, frame_t: np.ndarray):
    """(timestamps on the video clock, PPG) for a UBFC reference."""
    if ref.per_frame:
        n = min(frame_t.size, ref.ppg.size)
        return frame_t[:n], ref.ppg[:n]
    return ref.t_s - ref.t_s[0] + frame_t[0], ref.ppg


def _ppg_hr(t: np.ndarray, ppg: np.ndarray, t0: float, t1: float) -> float:
    sel = (t >= t0) & (t <= t1) & np.isfinite(ppg)
    if sel.sum() < 20:
        return float("nan")
    ts, x = t[sel], ppg[sel]
    fs = (ts.size - 1) / (ts[-1] - ts[0])
    grid = np.linspace(ts[0], ts[-1], ts.size)
    x = np.interp(grid, ts, x)
    return dominant_frequency(bandpass(x - x.mean(), fs), fs) * 60


def analyse_clip(job: tuple) -> dict | None:
    cache_file, cfg, clip, dataset, decoy_bpm = job
    if not Path(cache_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    stage = SignalStage.from_config(cfg)
    est = stage.estimator
    frame_t = np.array([r.timestamp_s for r in records])
    ref_series = None
    if dataset == "ubfc":
        ref = load_ubfc_reference(DATA_ROOTS["ubfc"], clip)
        ref_series = _ubfc_window_ref(ref, frame_t)
    rows, noise_sum, noise_n = [], {}, {}
    upd = []
    for rec in records:
        u = stage.push(rec)
        if u is None:
            continue
        win = stage.buffer.window().window
        ready = win is not None and u.buffer_state == "ready"
        ref_bpm = float("nan")
        if ready:
            t0, t1 = float(win.timestamps_s[0]), float(win.timestamps_s[-1])
            ref_bpm = float(clip["hr_bpm"]) if ref_series is None else _ppg_hr(*ref_series, t0, t1)
        for m in est.methods:
            upd.append({"t_s": u.output_timestamp_s, "method": m, "value": u.results[m].value, "ref_bpm": ref_bpm})
        if not (ready and np.isfinite(ref_bpm)):
            continue
        for m in est.methods:
            for roi_hr in u.per_roi[m]:
                if not roi_hr.usable:
                    continue
                roi = next(x for x in win.roi_ids if x.value == roi_hr.roi)
                wave = extract_waveform(win, m, roi, band=est.band, max_gap_s=est.max_gap_s,
                                        max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                                        detrend_cutoff_hz=est.detrend_cutoff_hz, bandpass_order=est.bandpass_order,
                                        **est.method_kwargs.get(m, {}))
                fs = wave.metadata["fs_hz"]
                sp = band_spectrum(wave.values, fs, est.band)
                if sp is None:
                    continue
                f, p = sp
                st = spectrum_stats(f, p, ref_bpm / 60)
                dec = {f"decoy_{k}": v for k, v in spectrum_stats(f, p, decoy_bpm / 60).items()}
                rows.append({"clip_id": clip["clip_id"], "t_s": round(u.output_timestamp_s, 2), "method": m,
                             "roi": roi_hr.roi, "est_bpm": roi_hr.bpm, "ref_bpm": ref_bpm, **st,
                             "decoy_bpm": decoy_bpm, **dec})
                pn = np.interp(GRID, f, p / p.sum())
                keep = np.abs(GRID - ref_bpm / 60) > NOISE_EXCL
                noise_sum[m] = noise_sum.get(m, 0) + np.where(keep, pn, 0)
                noise_n[m] = noise_n.get(m, 0) + keep
    counts = np.array([r.obs.valid_pixel_count for r in records if r.obs is not None], float)
    motion = np.array([r.obs.motion_px for r in records if r.obs is not None and r.obs.motion_px is not None], float)
    meta = {"clip_id": clip["clip_id"], "subject_id": clip["subject_id"], "ref_clip_bpm": float(clip["hr_bpm"]),
            "roi_px_median": float(np.median(counts)) if counts.size else np.nan,
            "motion_px_median": float(np.median(motion)) if motion.size else np.nan}
    return {"rows": rows, "updates": upd, "meta": meta, "noise_sum": noise_sum, "noise_n": noise_n}


def noise_simulation(cfg: dict, n: int = 300, seed: int = 2027) -> pd.DataFrame:
    """HR 'estimates' from pure noise RGB traces through the full chain (no pulse at all)."""
    rng = np.random.default_rng(seed)
    fs, seconds = 30.0, cfg["buffer"]["observation_window_s"] + 1
    out = []
    for kind in ("white", "pink", "brown"):
        for i in range(n):
            T = int(seconds * fs)
            z = rng.normal(size=(T, 3, 3))
            if kind != "white":
                spec = np.fft.rfft(z, axis=0)
                fr = np.fft.rfftfreq(T, 1 / fs)
                fr[0] = fr[1]
                spec /= (fr ** (0.5 if kind == "pink" else 1.0))[:, None, None]
                z = np.fft.irfft(spec, n=T, axis=0)
                z /= z.std()
            dc = np.array([150.0, 100.0, 80.0])
            stage = SignalStage.from_config(cfg)
            u = None
            for k in range(T):
                mean = dc[None, :] + 0.5 * z[k]
                obs = RoiObservation(1, k / fs, k, ROI_ORDER, mean, np.ones((3, 3)), np.full(3, 500),
                                     np.ones(3), np.ones(3, bool), 0.0)
                stage.buffer.push(obs, 0)
            u = stage.estimator.estimate(stage.buffer.window(), (T - 1) / fs)
            for m, r in u.results.items():
                out.append({"noise": kind, "i": i, "method": m, "bpm": r.value})
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="HR diagnostic (analysis only).")
    p.add_argument("--dataset", choices=["srmc", "ubfc"])
    p.add_argument("--noise", action="store_true", help="run the pure-noise simulation")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/diagnostics/hr"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    a = p.parse_args(argv)
    if not a.dataset and not a.noise:
        p.error("give --dataset and/or --noise")
    cfg = apply_overrides(load_config(a.config), a.overrides)
    t0 = time.time()
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{a.dataset or 'noise'}")
    out.mkdir(parents=True)
    meta = {"config_version": cfg.get("config_version"), "args": {k: str(v) for k, v in vars(a).items()}}

    if a.noise:
        sim = noise_simulation(cfg)
        sim.to_csv(out / "noise_sim.csv", index=False)
    if a.dataset:
        key, desc = frontend_key(cfg)
        write_key_description(a.cache_root, key, desc)
        if a.dataset == "srmc":
            clips = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train", clips=None, limit=None))
        else:
            clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                           key=lambda r: r["clip_id"])
        fe = run_frontend(SimpleNamespace(data_root=DATA_ROOTS[a.dataset], cache_root=a.cache_root, workers=a.workers),
                          cfg, clips, key)
        if any(r["error"] for r in fe):
            print("frontend errors:", [(r["clip_id"], r["error"]) for r in fe if r["error"]], file=sys.stderr)
        refs = [float(c["hr_bpm"]) for c in clips]
        jobs = [(str(cache_path(a.cache_root, key, c["clip_id"])), cfg, c, a.dataset, refs[(i + len(clips) // 2) % len(clips)])
                for i, c in enumerate(clips)]
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
            res = [r for r in ex.map(analyse_clip, jobs, chunksize=2) if r is not None]
        rows = pd.DataFrame([x for r in res for x in r["rows"]])
        rows.to_csv(out / "windows.csv", index=False)
        pd.DataFrame([r["meta"] for r in res]).to_csv(out / "clips.csv", index=False)
        upd = pd.DataFrame([dict(x, clip_id=r["meta"]["clip_id"]) for r in res for x in r["updates"]])
        upd.to_csv(out / "updates.csv", index=False)
        noise = {}
        for m in cfg["rppg"]["methods"]:
            s = sum(r["noise_sum"].get(m, 0) for r in res)
            n = sum(r["noise_n"].get(m, 0) for r in res)
            noise[m] = (np.asarray(s, float) / np.maximum(np.asarray(n, float), 1)).tolist()
        pd.DataFrame({"f_hz": GRID, **noise}).to_csv(out / "noise_spectrum.csv", index=False)
        clipres = []
        for r in res:
            u = pd.DataFrame(r["updates"])
            for m in cfg["rppg"]["methods"]:
                v = u[u.method == m]["value"].tolist()
                clipres.append({"clip_id": r["meta"]["clip_id"], "method": m, "hr": clip_estimate(v),
                                "ref": r["meta"]["ref_clip_bpm"]})
        cr = pd.DataFrame(clipres)
        cr.to_csv(out / "clip_hr.csv", index=False)
        summ = {}
        for m in cfg["rppg"]["methods"]:
            c = cr[(cr.method == m) & cr.hr.notna()]
            summ[m] = paired_metrics(c.hr.to_numpy(float), c.ref.to_numpy(float))
        meta["clip_metrics"] = summ
        meta["frontend_key"] = key
        meta["n_clips"] = len(clips)
    meta["elapsed_s"] = round(time.time() - t0, 1)
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=float))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
