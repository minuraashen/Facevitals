"""Capture-processing check: phone camera effects in the raw ROI means (diagnostic only).

    python -m facevitals.benchmarks.round1.capture_check --workers 8

Sets: SRMC train (192 clips), UBFC raw (19), UBFC re-encoded HEVC 0.15 bits/pixel (19; from
``compression_test``), so effects of compression and of phone processing can be told apart.
Per clip, from the cached per-frame ROI means (frames with all ROIs valid):
- ``dup_pct``: consecutive frames whose 9 ROI channel means all equal the previous frame's
  within 1e-6 (duplicated frames); ``near_dup_pct`` within 0.01 grey levels (frozen / skipped);
  ``eff_fps``: frames per second after removing duplicates;
- ``ts_jitter_cv``: coefficient of variation of frame intervals; ``gaps``: intervals > 1.5x median;
- ``ae_jumps_pm`` / ``wb_jumps_pm``: common-mode jumps per minute: in every ROI the frame step
  of log brightness (exposure) or of log R/G or B/G (white balance) exceeds 6 robust SDs with
  the same sign, while face motion is <= 1 px;
- ``drift_pct``: 5-95 % range of the 2 s moving average of common-mode log brightness (x100);
- ``cm_inband_pct``: RMS of common-mode log brightness band-passed 0.7-3 Hz (x100; the pulse
  changes brightness by roughly 0.1 %, a larger value means brightness oscillation in band);
- ``hf_noise_pct``: per-frame noise of log brightness (robust SD of steps / sqrt 2, x100);
- ``kf_interval``, ``kf_bpm``: median keyframe interval (frames, from ffprobe frame types) and
  its frequency in bpm; ``kf_step_ratio``: median common-mode brightness step at keyframes over
  that at other frames; ``est_at_kf_pct``: CHROM ROI estimates within +-2 bpm of the keyframe
  frequency (or its x2 / x0.5 in 42-180 bpm), with ``est_at_kf_chance_pct`` from other clips'
  estimates at the same targets.
Pulse evidence per clip = mean reference-power percentile minus decoy percentile (CHROM), from
the HR diagnostic runs.

Fixed before results: an effect is a **likely contributor** if (1) SRMC clearly differs from
both UBFC sets (medians; share of SRMC clips beyond the UBFC maximum) and (2) within SRMC
|Spearman(effect, pulse evidence)| >= 0.3, or the worst quarter of clips on the effect has
clearly lower evidence than the rest. (1) alone: present but not shown to matter.
Numbers only; no frames are shown or saved.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.datasets.records import read_manifest
from facevitals.runtime import frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records
from facevitals.signal.filters import bandpass

DUP_TOL, NEAR_DUP_TOL, JUMP_K, LOW_MOTION_PX = 1e-6, 0.01, 6.0, 1.0
DIAG = {"srmc": ("outputs/diagnostics/hr/20261201-202919-srmc/windows.csv", "datasets/raw/FaceVitals"),
        "ubfc_raw": ("outputs/diagnostics/hr/20261201-203008-ubfc/windows.csv", "datasets/raw/UBFC"),
        "ubfc_hevc0.15": ("outputs/diagnostics/compression/20261201-204808/windows_x265_bpp0.15.csv",
                          "datasets/processed/ubfc_compressed")}
# effect -> True when a higher value is worse
EFFECTS = {"dup_pct": True, "near_dup_pct": True, "eff_fps": False, "ts_jitter_cv": True, "ae_jumps_pm": True,
           "wb_jumps_pm": True, "drift_pct": True, "cm_inband_pct": True, "hf_noise_pct": True,
           "kf_step_ratio": True, "est_at_kf_excess_pct": True}


def keyframes(video: str) -> np.ndarray | None:
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "frame=key_frame",
                              "-of", "csv=p=0", video], capture_output=True, text=True, check=True, timeout=600).stdout
    except (subprocess.SubprocessError, OSError):
        return None
    return np.array([ln.split(",")[0] == "1" for ln in out.splitlines() if ln.strip()], bool)


def _robust_sd(x: np.ndarray) -> np.ndarray:
    return 1.4826 * np.median(np.abs(x - np.median(x, axis=0)), axis=0)


def _common_jumps(d: np.ndarray, low_motion: np.ndarray) -> np.ndarray:
    """Frames where every ROI steps beyond JUMP_K robust SDs with the same sign, at low motion."""
    s = _robust_sd(d)
    s = np.where(s > 0, s, np.inf)
    big = np.abs(d) > JUMP_K * s
    same = np.all(np.sign(d) == np.sign(d[:, :1]), axis=1)
    return big.all(axis=1) & same & low_motion


def clip_measures(job: tuple) -> dict:
    cache_file, clip_id, video, with_kf = job
    out = {"clip_id": clip_id}
    if not Path(cache_file).is_file():
        return out | {"error": "no cache"}
    recs, _ = load_records(Path(cache_file))
    n = len(recs)
    ok = np.array([r.obs is not None and bool(np.all(r.obs.valid)) for r in recs])
    t = np.array([r.timestamp_s for r in recs], float)
    rgb = np.full((n, 3, 3), np.nan)
    mot = np.full(n, np.nan)
    for i, r in enumerate(recs):
        if ok[i]:
            rgb[i] = r.obs.mean_rgb
            mot[i] = np.nan if r.obs.motion_px is None else r.obs.motion_px
    pair = ok[1:] & ok[:-1]
    dur = float(t[-1] - t[0]) if n > 1 else np.nan
    diff9 = np.abs(np.diff(rgb.reshape(n, 9), axis=0)).max(axis=1)
    dup = pair & (diff9 <= DUP_TOL)
    near = pair & (diff9 <= NEAR_DUP_TOL)
    dt = np.diff(t)
    out |= {"frames": n, "valid_pct": 100 * ok.mean(), "duration_s": dur,
            "dup_pct": 100 * dup.sum() / max(pair.sum(), 1), "near_dup_pct": 100 * near.sum() / max(pair.sum(), 1),
            "eff_fps": (ok.sum() - dup.sum()) / dur if dur > 0 else np.nan,
            "ts_jitter_cv": float(np.std(dt) / np.mean(dt)) if dt.size else np.nan,
            "gaps": int((dt > 1.5 * np.median(dt)).sum()) if dt.size else 0}
    lum = np.log(np.clip(rgb.mean(axis=2), 1e-3, None))                       # n x 3 ROIs
    rg = np.log(np.clip(rgb[:, :, 0], 1e-3, None) / np.clip(rgb[:, :, 1], 1e-3, None))
    bg = np.log(np.clip(rgb[:, :, 2], 1e-3, None) / np.clip(rgb[:, :, 1], 1e-3, None))
    use = pair & ~dup
    if use.sum() < 30:
        return out | {"error": "too few valid frame pairs"}
    low = use & (np.nan_to_num(np.fmax(mot[1:], mot[:-1]), nan=np.inf) <= LOW_MOTION_PX)
    dl, drg, dbg = np.diff(lum, axis=0), np.diff(rg, axis=0), np.diff(bg, axis=0)
    ae = _common_jumps(dl[use], low[use])
    wb = _common_jumps(drg[use], low[use]) | _common_jumps(dbg[use], low[use])
    minutes = dur / 60
    out |= {"ae_jumps_pm": ae.sum() / minutes, "wb_jumps_pm": wb.sum() / minutes,
            "hf_noise_pct": 100 * float(np.median(_robust_sd(dl[use]))) / np.sqrt(2)}
    cm = lum.mean(axis=1)
    v = ok & np.isfinite(cm)
    fs = (v.sum() - 1) / (t[v][-1] - t[v][0])
    grid = np.arange(t[v][0], t[v][-1], 1 / fs)
    cmu = np.interp(grid, t[v], cm[v])
    k = max(1, round(2 * fs))
    ma = np.convolve(cmu, np.ones(k) / k, mode="valid")
    out |= {"drift_pct": 100 * float(np.percentile(ma, 95) - np.percentile(ma, 5)) if ma.size else np.nan,
            "cm_inband_pct": 100 * float(np.std(bandpass(cmu - cmu.mean(), fs)))}
    if with_kf:
        kf = keyframes(video)
        if kf is None or kf.size != n:
            out |= {"kf_note": "frame count mismatch" if kf is not None else "ffprobe failed"}
        else:
            idx = np.flatnonzero(kf)
            interval = float(np.median(np.diff(idx))) if idx.size > 1 else np.nan
            fps_nom = (n - 1) / dur
            dcm = np.abs(np.diff(cm))
            at_kf = np.zeros(n - 1, bool)
            at_kf[idx[idx > 0] - 1] = True
            a, b = dcm[use & at_kf], dcm[use & ~at_kf]
            out |= {"kf_interval": interval, "kf_bpm": 60 * fps_nom / interval if interval > 0 else np.nan,
                    "kf_count": int(idx.size),
                    "kf_step_ratio": float(np.median(a) / np.median(b)) if a.size and np.median(b) > 0 else np.nan}
    return out


def _hit_share(est: np.ndarray, targets: list[float], tol: float = 2.0) -> float:
    e = np.asarray(est, float)
    return float(np.mean(np.any(np.abs(e[:, None] - np.array(targets)[None]) <= tol, axis=1)))


def kf_targets(kf_bpm: float) -> list[float]:
    return [x for x in (kf_bpm / 2, kf_bpm, 2 * kf_bpm) if np.isfinite(x) and 42 <= x <= 180]


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Capture-processing check (diagnostic).")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/diagnostics/capture"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    t0 = time.time()
    cfg = load_config(a.config)
    key, _ = frontend_key(cfg)
    srmc = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train", clips=None, limit=None))
    ubfc = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                  key=lambda r: r["clip_id"])
    jobs, sets = [], []
    for c in srmc:
        jobs.append((str(cache_path(a.cache_root, key, c["clip_id"])), c["clip_id"],
                     str(Path(DIAG["srmc"][1]) / c["video_path"]), True))
        sets.append("srmc")
    for c in ubfc:
        jobs.append((str(cache_path(a.cache_root, key, c["clip_id"])), c["clip_id"], "", False))
        sets.append("ubfc_raw")
        cid = f"{c['clip_id']}@x265_bpp0.15"
        jobs.append((str(cache_path(a.cache_root, key, cid)), cid,
                     str(Path(DIAG["ubfc_hevc0.15"][1]) / f"x265_bpp0.15/{c['clip_id']}.mp4"), True))
        sets.append("ubfc_hevc0.15")
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(clip_measures, jobs, chunksize=2))
    df = pd.DataFrame(res)
    df.insert(1, "set", sets)

    # pulse evidence and keyframe pile-up from the diagnostic windows (CHROM)
    ev, ests = [], {}
    for s, (wpath, _) in DIAG.items():
        w = pd.read_csv(wpath)
        w = w[w.method == "chrom"]
        g = w.groupby("clip_id").agg(r=("ref_pct", "mean"), d=("decoy_ref_pct", "mean")).reset_index()
        g["pulse_evidence"] = g.r - g.d
        ev.append(g[["clip_id", "pulse_evidence"]])
        ests[s] = w.groupby("clip_id").est_bpm.apply(np.asarray).to_dict()
    df = df.merge(pd.concat(ev), on="clip_id", how="left")
    at, chance = [], []
    for _, r in df.iterrows():
        tg = kf_targets(r.get("kf_bpm", np.nan))
        mine = ests.get(r.set, {}).get(r.clip_id)
        if not tg or mine is None:
            at.append(np.nan)
            chance.append(np.nan)
            continue
        others = np.concatenate([v for k, v in ests[r.set].items() if k != r.clip_id])
        at.append(100 * _hit_share(mine, tg))
        chance.append(100 * _hit_share(others, tg))
    df["est_at_kf_pct"], df["est_at_kf_chance_pct"] = at, chance
    df["est_at_kf_excess_pct"] = df.est_at_kf_pct - df.est_at_kf_chance_pct
    cr = pd.read_csv("outputs/diagnostics/hr/20261201-202919-srmc/clip_hr.csv")
    cr = cr[cr.method == "chrom"].assign(chrom_abs_err=lambda x: (x.hr - x.ref).abs())[["clip_id", "chrom_abs_err"]]
    df = df.merge(cr, on="clip_id", how="left")

    out = a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    df.to_csv(out / "per_clip.csv", index=False)
    summary = []
    s = df[df.set == "srmc"]
    for e, worse_high in EFFECTS.items():
        if e not in df or df[e].notna().sum() == 0:
            continue
        row = {"effect": e}
        for name in ("srmc", "ubfc_raw", "ubfc_hevc0.15"):
            row[f"median_{name}"] = df[df.set == name][e].median()
        ub = df[df.set != "srmc"][e]
        lim = ub.max() if worse_high else ub.min()
        x = s[e]
        row["srmc_beyond_ubfc_pct"] = 100 * float(((x > lim) if worse_high else (x < lim)).mean()) if ub.notna().any() else np.nan
        both = s[[e, "pulse_evidence", "chrom_abs_err"]].dropna()
        if len(both) > 10:
            row["spearman_evidence"] = spearmanr(both[e], both.pulse_evidence).statistic
            row["spearman_abs_err"] = spearmanr(both[e], both.chrom_abs_err).statistic
            q = both[e].quantile(0.75 if worse_high else 0.25)
            worst = both[e] >= q if worse_high else both[e] <= q
            row["evidence_worst_q"] = both.pulse_evidence[worst].mean()
            row["evidence_rest"] = both.pulse_evidence[~worst].mean()
        summary.append(row)
    sm = pd.DataFrame(summary)
    sm.to_csv(out / "summary.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({"criteria": __doc__, "frontend_key": key,
                                                   "elapsed_s": round(time.time() - t0, 1),
                                                   "errors": df.get("error", pd.Series(dtype=str)).dropna().tolist()},
                                                  indent=2))
    pd.set_option("display.width", 220)
    print(sm.round(3).to_string(index=False), file=sys.stderr)
    print(f"\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
