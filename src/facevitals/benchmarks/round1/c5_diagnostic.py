"""Bounded C5 diagnostic (D41): where does the ~150 bpm (fs/4 at 10 fps) failure come from?

    python -m facevitals.benchmarks.round1.c5_diagnostic

Fixed development clips: the 8 SRMC training clips of the runtime-parity run (D40) and the
first six UBFC DATASET_2 clips in clip-id order (independent subjects, synchronised PPG).
Conditions on identical source clips (k = ceil(fps / 10), same retained indices n % k == 0):

- ``orig``     original video (reference);
- ``skip``     frame skipping only: every k-th *decoded* frame kept in-process, no re-encode
               (isolates reduced sampling; original timestamps, original resolution);
- ``enc_full`` 500 kbps H.264 at the original frame rate (isolates compression);
- ``c5``       the recorded C5 recipe re-encoded to a separate path (reproduces the failure);
- ``c5_nobf``  same as ``c5`` with B-frames disabled (``-bf 0``): supplementary diagnostic of
               the encoder-pattern hypothesis; it never replaces the C5 result.

Every encode has its own path and an argument sidecar; every condition its own cache id. All
frontend runs use the all-region layout (R0 and V4 projected exactly as in the runtime, D40).
Per clip and condition:
- pipeline estimates (GREEN, POS, CHROM; quality gate off, diagnostic) for R0 and V4: clip HR,
  error vs reference, share of 1 s updates at 145-155 bpm; UBFC also window-level error vs PPG;
- stage spectra on V4 (10 s windows at the pipeline's update times, the pipeline's resampling,
  detrend and band-pass): R, G, B normalised; whole-window Xs / Ys; CHROM's overlap-added
  band-passed X and alpha*Y parts and S (instrumented copy, checked equal to ``chrom``); final
  GREEN / POS / CHROM waveforms; pooled pixel count; box motion. Metric: share of 0.7-3 Hz
  power in 2.4-2.6 Hz (white noise ~ 0.09) and share of windows whose peak lies there;
- phase test: frame-level residuals (x / 1 s moving mean - 1) averaged by stream index mod 4
  and by encoded frame type; amplitude relative to the residual SD.
Labels are used for scoring only. Reference-free signals decide nothing here; this run informs
whether a correction is needed (D27 / revalidation rules apply to any change).
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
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
from scipy.signal.windows import hann

from facevitals.benchmarks.round1.constraints import C5_MAX_FPS, c5_encode
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_diagnostic import _ppg_hr, _ubfc_window_ref
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS, DATA_ROOTS, VARIANTS, project
from facevitals.contracts import RoiId
from facevitals.datasets.records import read_manifest
from facevitals.datasets.ubfc import load_ubfc_reference
from facevitals.evaluation import clip_estimate
from facevitals.rppg.classical._common import MIN_MEAN, MIN_STD, check_rgb, window_length
from facevitals.rppg.classical.chrom import chrom
from facevitals.rppg.classical.extract import METHODS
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
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import HR_BAND_HZ, bandpass
from facevitals.signal.resample import resample_uniform

SRMC_CLIPS = ["S_AB10_Resting", "S_AB49_Resting", "S_AB56_Resting", "S_AB74_Resting", "S_AB81_Resting",
              "S_N52_Med_Task1", "S_N74_Resting", "S_N77_Dim_Task1"]  # runtime-parity clips (D40)
UBFC_CLIPS = ["D2_subject1", "D2_subject10", "D2_subject11", "D2_subject12", "D2_subject13", "D2_subject14"]
CONDS = ["orig", "skip", "enc_full", "c5", "c5_nobf"]
ENC_ROOT = Path("datasets/processed/c5_diag")
CFGS = {"R0": Path("configs/deployment/round1_classical.yaml"), "V4": Path("configs/deployment/round1_classical_v4.yaml")}
SPECS = {"R0": VARIANTS["R0"], "V4": VARIANTS["V4_patch_pooled"]}
METH = ("green", "pos", "chrom")
ART = (2.4, 2.6)  # Hz: fs/4 at 10 fps


def _k(fps: float) -> int:
    return max(1, math.ceil(fps / C5_MAX_FPS - 1e-6))


def _cid(ds: str, clip: str, cond: str) -> str:
    return f"diag_{cond}__{ds}__{clip}"


def _frame_types(path: Path) -> list[str]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=pict_type",
                          "-of", "csv=p=0", str(path)], capture_output=True, text=True, check=True).stdout
    return [x.strip().strip(",") for x in out.splitlines() if x.strip()]


def frontend(job: tuple) -> dict:
    cid, video, cfg, cache_file, k_skip = job
    import cv2

    from facevitals.acquisition import VideoFileSource

    cv2.setNumThreads(1)
    stage = None
    try:
        stage = FrontendStage.from_config(cfg)
        recs = []
        with VideoFileSource(video) as src:
            for i, f in enumerate(src):
                if i % k_skip:
                    continue
                recs.append(stage.process(f)[1])
        save_records(Path(cache_file), recs, tuple(RoiId(r) for r in cfg["roi"]["ids"]), {"clip_id": cid})
        return {"cid": cid, "frames": len(recs), "error": ""}
    except Exception as e:  # noqa: BLE001 - report and continue
        Path(cache_file).unlink(missing_ok=True)
        return {"cid": cid, "frames": 0, "error": f"{type(e).__name__}: {e}"}
    finally:
        if stage is not None:
            stage.close()


def chrom_parts(rgb: np.ndarray, fs: float, window_s: float = 1.6, band=HR_BAND_HZ, order: int = 2):
    """Instrumented copy of ``chrom``: overlap-added X_f, alpha*Y_f and S."""
    c = check_rgb(rgb)
    n = c.shape[0]
    length = window_length(window_s, fs)
    length += length % 2
    xo, yo, so = np.zeros(n), np.zeros(n), np.zeros(n)
    if n < length:
        return xo, yo, so
    taper = hann(length, sym=False)
    for start in range(0, n - length + 1, length // 2):
        seg = c[start : start + length]
        mean = seg.mean(axis=0)
        if not np.all(mean > MIN_MEAN):
            continue
        rn, gn, bn = (seg / mean).T
        xf = bandpass(3.0 * rn - 2.0 * gn, fs, band, order)
        yf = bandpass(1.5 * rn + gn - 1.5 * bn, fs, band, order)
        sd = yf.std()
        a = xf.std() / sd if sd > MIN_STD else 0.0
        s = xf - a * yf
        xo[start : start + length] += taper * (xf - xf.mean())
        yo[start : start + length] += taper * (a * yf - a * yf.mean())
        so[start : start + length] += taper * (s - s.mean())
    return xo, yo, so


def _shares(x: np.ndarray, fs: float) -> tuple[float, float]:
    x = x - x.mean()
    f = np.fft.rfftfreq(x.size, 1 / fs)
    p = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    band = (f >= HR_BAND_HZ[0]) & (f <= HR_BAND_HZ[1])
    if p[band].sum() <= 0:
        return np.nan, np.nan
    art = band & (f >= ART[0]) & (f <= ART[1])
    peak = f[band][np.argmax(p[band])]
    return float(p[art].sum() / p[band].sum()), float(ART[0] <= peak <= ART[1])


def _post(x: np.ndarray, fs: float, cfg: dict) -> np.ndarray:
    hr = cfg["hr"]
    return bandpass(detrend_signal(x, fs, hr.get("detrend", "none"), hr.get("detrend_cutoff_hz", 0.5)), fs,
                    HR_BAND_HZ, order=hr.get("bandpass_order", 2))


def stage_spectra(t: np.ndarray, rgb: np.ndarray, valid: np.ndarray, cnt: np.ndarray, mot: np.ndarray,
                  ends: list[float], cfg: dict) -> dict:
    """Mean artefact share / peak-at-artefact share per signal over 10 s windows ending at ``ends``."""
    win = float(cfg["buffer"]["observation_window_s"])
    acc: dict[str, list] = {}
    for te in ends:
        sel = (t > te - win) & (t <= te) & valid
        if sel.sum() < 0.9 * win * 6 or np.max(np.diff(t[sel]), initial=0) > 0.5:
            continue
        ts = t[sel]
        _, x, fs = resample_uniform(ts, np.column_stack([rgb[sel], cnt[sel], np.nan_to_num(mot[sel])]))
        c3 = x[:, :3]
        n3 = c3 / c3.mean(0) - 1
        sig = {"R_n": n3[:, 0], "G_n": n3[:, 1], "B_n": n3[:, 2], "Xs": 3 * n3[:, 0] - 2 * n3[:, 1],
               "Ys": 1.5 * n3[:, 0] + n3[:, 1] - 1.5 * n3[:, 2]}
        sig = {k: _post(v, fs, cfg) for k, v in sig.items()}
        xo, yo, so = chrom_parts(c3, fs)
        assert np.allclose(so, chrom(c3, fs)), "instrumented CHROM differs from chrom()"
        sig |= {"chrom_Xf": xo, "chrom_aYf": yo, "chrom_S": so}
        for m in METH:
            sig[f"final_{m}"] = _post(METHODS[m](c3, fs), fs, cfg)
        sig["pixel_count"] = _post(x[:, 3] / max(x[:, 3].mean(), 1) - 1, fs, cfg)
        sig["motion_px"] = _post(x[:, 4], fs, cfg)
        for k, v in sig.items():
            a, pk = _shares(v, fs)
            acc.setdefault(k, []).append((a, pk))
    return {f"{k}|{s}": float(np.nanmean([x[i] for x in v])) for k, v in acc.items()
            for i, s in enumerate(("art_power_share", "peak_at_art"))} | {"windows": len(next(iter(acc.values()), []))}


def phase_test(rgb: np.ndarray, valid: np.ndarray, cnt: np.ndarray, fs: float, types: list[str] | None) -> dict:
    out = {}
    w = max(3, round(fs))
    ker = np.ones(w) / w
    series = {"R": rgb[:, 0], "G": rgb[:, 1], "B": rgb[:, 2], "count": cnt.astype(float)}
    idx = np.arange(len(valid))
    for k, x in series.items():
        if valid.sum() < 4 * w:
            continue
        xi = np.interp(idx, idx[valid], x[valid])
        res = xi / np.convolve(xi, ker, "same") - 1
        res[: w // 2 + 1], res[-(w // 2 + 1):] = np.nan, np.nan
        ok = valid & np.isfinite(res)
        sd = np.nanstd(res[ok])
        ph = [np.nanmean(res[ok & (idx % 4 == j)]) for j in range(4)]
        out[f"{k}|phase4_amp_rel"] = float((max(ph) - min(ph)) / sd) if sd > 0 else np.nan
        if types is not None and len(types) == len(valid):
            ty = np.array(types)
            for tp in ("I", "P", "B"):
                m = ok & (ty == tp)
                out[f"{k}|mean_res_{tp}_rel"] = float(np.nanmean(res[m]) / sd) if m.sum() > 5 and sd > 0 else np.nan
    return out


def analyse(job: tuple) -> dict | None:
    ds, clip, cond, cache_file, types, ref_series = job
    if not Path(cache_file).is_file():
        return None
    recs, _ = load_records(Path(cache_file))
    out = {"dataset": ds, "clip_id": clip["clip_id"], "condition": cond, "ref": float(clip["hr_bpm"]),
           "frames": len(recs)}
    t = np.array([r.timestamp_s for r in recs])
    out["fs"] = float(1 / np.median(np.diff(t)))
    ends = []
    for name in ("R0", "V4"):
        cfg = load_config(CFGS[name])
        cfg = apply_overrides(cfg, [f"quality.{k}=null" for k in (cfg.get("quality") or {})])
        stage = SignalStage.from_config(cfg)
        vals = {m: [] for m in METH}
        wins = {m: [] for m in METH}
        for rec in recs:
            u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, SPECS[name])))
            if u is None:
                continue
            if name == "V4" and u.buffer_state == "ready":
                ends.append(u.output_timestamp_s)
            for m in METH:
                v = u.results[m].value
                vals[m].append(v)
                if ref_series is not None and v is not None:
                    r = _ppg_hr(*ref_series, u.output_timestamp_s - 10, u.output_timestamp_s)
                    wins[m].append(abs(v - r) if np.isfinite(r) else np.nan)
        for m in METH:
            vv = np.array([v for v in vals[m] if v is not None], float)
            est = clip_estimate(vals[m])
            out |= {f"{name}|{m}|clip": est, f"{name}|{m}|abs_err": abs(est - out["ref"]) if np.isfinite(est) else np.nan,
                    f"{name}|{m}|upd_valid": len(vv), f"{name}|{m}|upd_145_155": float(np.mean((vv >= 145) & (vv <= 155)))
                    if len(vv) else np.nan}
            if ref_series is not None:
                out[f"{name}|{m}|win_mae"] = float(np.nanmean(wins[m])) if wins[m] else np.nan
    obs = [project(r.obs, SPECS["V4"]) if r.obs is not None else None for r in recs]
    valid = np.array([o is not None and bool(o.valid[0]) for o in obs])
    rgb = np.array([o.mean_rgb[0] if o is not None else np.full(3, np.nan) for o in obs])
    cnt = np.array([o.valid_pixel_count[0] if o is not None else 0 for o in obs])
    mot = np.array([np.nan if r.obs is None or r.obs.motion_px is None else r.obs.motion_px for r in recs])
    out["v4_valid_frac"] = float(valid.mean())
    out |= stage_spectra(t, rgb, valid, cnt, mot, ends[::2], load_config(CFGS["V4"]))
    out |= phase_test(rgb, valid, cnt, out["fs"], types)
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Bounded C5 diagnostic (D41).")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/diagnostics/c5_diagnostic"))
    p.add_argument("--workers", type=int, default=12)
    a = p.parse_args(argv)
    t0 = time.time()
    cfg = apply_overrides(load_config(CFGS["R0"]), [f"roi.ids={ALL_IDS}"])
    key, desc = frontend_key(cfg)
    write_key_description(a.cache_root, key, desc)
    srmc = {c["clip_id"]: c for c in _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train",
                                                              clips=None, limit=None))}
    ubfc = {r["clip_id"]: r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc"}
    clips = [("srmc", srmc[c], DATA_ROOTS["srmc"]) for c in SRMC_CLIPS] + \
            [("ubfc", ubfc[c], DATA_ROOTS["ubfc"]) for c in UBFC_CLIPS]
    # encodes: separate path per condition, argument sidecar (no stale reuse)
    enc_jobs, enc_meta = [], []
    for ds, c, root in clips:
        fps, src = float(c["measured_fps"]), str(root / c["video_path"])
        k = _k(fps)
        for cond, kk, bf in (("enc_full", 1, None), ("c5", k, None), ("c5_nobf", k, 0)):
            dst = ENC_ROOT / cond / ds / f"{c['clip_id']}.mp4"
            enc_jobs.append((src, str(dst), fps, kk, 500, bf))
            enc_meta.append({"dataset": ds, "clip_id": c["clip_id"], "condition": cond, "src_fps": fps})
    with ProcessPoolExecutor(max(1, a.workers // 2)) as ex:
        enc = pd.concat([pd.DataFrame(enc_meta), pd.DataFrame(list(ex.map(c5_encode, enc_jobs)))], axis=1)
    types: dict[tuple, list[str]] = {}
    pattern = []
    for r in enc.itertuples():
        ty = _frame_types(Path(r.dst)) if not r.error else []
        types[(r.dataset, r.clip_id, r.condition)] = ty
        pattern.append("".join(ty[:17]))
    enc["frame_types_first17"] = pattern
    enc["n_I"] = [sum(x == "I" for x in types[(r.dataset, r.clip_id, r.condition)]) for r in enc.itertuples()]
    enc["n_P"] = [sum(x == "P" for x in types[(r.dataset, r.clip_id, r.condition)]) for r in enc.itertuples()]
    enc["n_B"] = [sum(x == "B" for x in types[(r.dataset, r.clip_id, r.condition)]) for r in enc.itertuples()]
    # frontend: every condition its own cache id
    jobs = []
    for ds, c, root in clips:
        for cond in CONDS:
            cf = cache_path(a.cache_root, key, _cid(ds, c["clip_id"], cond))
            if cf.is_file():
                continue
            video = root / c["video_path"] if cond in ("orig", "skip") else ENC_ROOT / cond / ds / f"{c['clip_id']}.mp4"
            jobs.append((_cid(ds, c["clip_id"], cond), str(video), cfg, str(cf),
                         _k(float(c["measured_fps"])) if cond == "skip" else 1))
    print(f"frontend: {len(jobs)} runs", file=sys.stderr)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        fe = pd.DataFrame(list(ex.map(frontend, jobs))) if jobs else pd.DataFrame(columns=["cid", "frames", "error"])
    ajobs = []
    for ds, c, _root in clips:
        ref_series = None
        if ds == "ubfc":
            orig, _ = load_records(cache_path(a.cache_root, key, _cid(ds, c["clip_id"], "orig")))
            ref_series = _ubfc_window_ref(load_ubfc_reference(DATA_ROOTS["ubfc"], c),
                                          np.array([r.timestamp_s for r in orig]))
        for cond in CONDS:
            ty = types.get((ds, c["clip_id"], cond))
            ajobs.append((ds, c, cond, str(cache_path(a.cache_root, key, _cid(ds, c["clip_id"], cond))), ty, ref_series))
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        per = pd.DataFrame([r for r in ex.map(analyse, ajobs) if r is not None])
    out = a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    enc.to_csv(out / "encodes.csv", index=False)
    per.to_csv(out / "per_clip.csv", index=False)
    fe.to_csv(out / "frontend.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(
        {"frontend_key": key, "srmc_clips": SRMC_CLIPS, "ubfc_clips": UBFC_CLIPS, "conditions": CONDS,
         "frontend_errors": fe[fe.error != ""].to_dict("records"), "encode_errors": int((enc.error != "").sum()),
         "criteria": __doc__, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
