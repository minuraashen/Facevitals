"""Constraint evaluation of the frozen candidates (D38): C4 resolution and C5 low bandwidth / frame rate.

    python -m facevitals.benchmarks.round1.constraints --split train
    python -m facevitals.benchmarks.round1.constraints --split val

Official recipes (2027 SP Cup document, section 2.2; ``degradation/simulate.py``, D7):
- ``c4_vga`` / ``c4_qvga``: every decoded frame downscaled bicubic (antialiased, as MATLAB
  ``imresize``) to fit inside 640x480 / 320x240, then the whole pipeline re-run on the
  downsampled stream (no re-encode; the recipe resizes frame by frame);
- ``c5``: plain frame-skip decimation to <= 10 fps (keep every k-th frame, k = ceil(fps / 10)),
  then re-encode as MPEG-4 / H.264 (what MATLAB's 'MPEG-4' VideoWriter profile writes) at a
  500 kbps target with a 500 kbps cap; measured bitrate and fps are recorded per clip. Encodes
  go to ``datasets/processed/srmc_c5/`` (not in Git), atomically.
Candidates: R0-CHROM (round1_classical.yaml) and V4-CHROM (round1_classical_v4.yaml), plus
gated POS for each, from one all-region frontend run per condition (pooling as in the runtime,
``roi.extract.pool_stats``). Nothing is tuned here. Reported per candidate and condition: MAE,
RMSE, Pearson r, within +-5 bpm, bias, clip coverage, valid-update coverage (valid CHROM
updates / ready updates), constant baseline (training median) on each exact population, and
paired group-bootstrap CIs: condition vs baseline (same candidate) and V4 vs R0 (same
condition). Labels are used for scoring only.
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

from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS, DATA_ROOTS, VARIANTS, project
from facevitals.contracts import RoiId
from facevitals.evaluation import bootstrap_diff_ci, clip_estimate, paired_metrics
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

CONDITIONS = ["baseline", "c4_vga", "c4_qvga", "c5"]
CANDIDATES = {"R0": (Path("configs/deployment/round1_classical.yaml"), VARIANTS["R0"]),
              "V4": (Path("configs/deployment/round1_classical_v4.yaml"), VARIANTS["V4_patch_pooled"])}
C5_ROOT = Path("datasets/processed/srmc_c5")
C5_KBPS, C5_MAX_FPS = 500, 10.0


def encoder_args(fps: float, k: int, kbps: float = C5_KBPS, bframes: int | None = None) -> list[str]:
    """ffmpeg arguments: keep every k-th decoded frame, then H.264 at ``kbps`` (target = cap)."""
    out_fps = fps / k
    vf = f"select='not(mod(n\\,{k}))',setpts=N/({out_fps:.6f}*TB)"
    args = ["-an", "-vf", vf, "-r", f"{out_fps:.6f}", "-c:v", "libx264", "-preset", "medium"]
    args += ["-b:v", f"{kbps}k", "-maxrate", f"{kbps}k", "-bufsize", f"{kbps}k"]
    if bframes is not None:
        args += ["-bf", str(bframes)]
    return args + ["-pix_fmt", "yuv420p", "-threads", "2"]


def c5_encode(job: tuple) -> dict:
    """Encode ``src`` -> ``dst`` (atomic). An existing ``dst`` is reused only when its sidecar
    ``<dst>.args.json`` records the same source and encoder arguments; otherwise it is re-encoded
    (never silently reuse a file made with different settings). ``job`` = (src, dst, fps) or
    (src, dst, fps, k, kbps, bframes)."""
    src, dst, fps, *rest = job
    k = rest[0] if rest else max(1, math.ceil(fps / C5_MAX_FPS - 1e-6))
    kbps, bframes = (rest[1], rest[2]) if rest else (C5_KBPS, None)
    dst = Path(dst)
    args = encoder_args(fps, k, kbps, bframes)
    side = dst.with_name(dst.name + ".args.json")
    sig = {"src": str(src), "args": args}
    row = {"dst": str(dst), "k": k, "error": ""}
    if not (dst.is_file() and side.is_file() and json.loads(side.read_text()) == sig):
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp = dst.with_name(dst.stem + ".tmp.mp4")
        side.unlink(missing_ok=True)
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), *args, str(tmp)],
                           check=True, capture_output=True, text=True)
            tmp.replace(dst)
            side.write_text(json.dumps(sig))
        except subprocess.CalledProcessError as e:
            tmp.unlink(missing_ok=True)
            dst.unlink(missing_ok=True)
            return row | {"error": e.stderr[-300:]}
    o = json.loads(subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                                   "stream=avg_frame_rate,nb_frames,codec_name:format=bit_rate,duration", "-of",
                                   "json", str(dst)], capture_output=True, text=True, check=True).stdout)
    s = o["streams"][0]
    num, den = (float(x) for x in s["avg_frame_rate"].split("/"))
    return row | {"codec": s["codec_name"], "fps": num / den if den else np.nan,
                  "kbps": float(o["format"].get("bit_rate", "nan")) / 1000}


def frontend_clip(job: tuple) -> dict:
    """All-region frontend on one clip under a condition (C4 resize applied per decoded frame)."""
    clip_id, video, cfg, cache_file, condition = job
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.degradation.simulate import resize_c4

    cv2.setNumThreads(1)
    stage = None
    try:
        stage = FrontendStage.from_config(cfg)
        records, size = [], None
        with VideoFileSource(video) as src:
            for f in src:
                if condition.startswith("c4_"):
                    small, _ = resize_c4(np.asarray(f.rgb), condition[3:])
                    f = dataclasses.replace(f, rgb=np.ascontiguousarray(small))
                size = f.rgb.shape[1::-1]
                records.append(stage.process(f)[1])
        save_records(Path(cache_file), records, tuple(RoiId(r) for r in cfg["roi"]["ids"]), {"clip_id": clip_id, "condition": condition})
        return {"clip_id": clip_id, "condition": condition, "frames": len(records), "w": size[0] if size else 0,
                "h": size[1] if size else 0, "error": ""}
    except Exception as e:  # noqa: BLE001 - report and continue
        Path(cache_file).unlink(missing_ok=True)
        return {"clip_id": clip_id, "condition": condition, "frames": 0, "w": 0, "h": 0,
                "error": f"{type(e).__name__}: {e}"}
    finally:
        if stage is not None:
            stage.close()


def replay(job: tuple) -> dict | None:
    """``job`` = (cache_file, clip, condition[, candidates]); candidates default to R0 / V4."""
    cache_file, clip, condition, *rest = job
    candidates = rest[0] if rest else CANDIDATES
    if not Path(cache_file).is_file():
        return None
    records, _ = load_records(Path(cache_file))
    out = {"clip_id": clip["clip_id"], "group_id": clip["group_id"], "ref": float(clip["hr_bpm"]),
           "condition": condition}
    for name, (path, spec, *overrides) in candidates.items():  # optional 3rd element: config overrides
        stage = SignalStage.from_config(apply_overrides(load_config(path), overrides[0] if overrides else []))
        ch, pg, ready = [], [], 0
        for rec in records:
            u = stage.push(dataclasses.replace(rec, obs=project(rec.obs, spec)))
            if u is None:
                continue
            ready += u.buffer_state == "ready"
            ch.append(u.results["chrom"].value)
            pg.append(u.results["pos"].value)  # the config's D30 gate is active
        out |= {f"{name}|chrom": clip_estimate(ch), f"{name}|pos_gated": clip_estimate(pg),
                f"{name}|valid_updates": sum(v is not None for v in ch), f"{name}|ready_updates": ready}
    return out


def evaluate(per: pd.DataFrame, const: float, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    rows, comps = [], []
    for out in ("chrom", "pos_gated"):
        for cond in CONDITIONS:
            d = per[per.condition == cond].set_index("clip_id")
            if d.empty:
                continue
            for cand in CANDIDATES:
                p = d[f"{cand}|{out}"].to_numpy(float)
                ok = np.isfinite(p)
                y = d.ref.to_numpy(float)
                mt = paired_metrics(p[ok], y[ok])
                vu, ru = d[f"{cand}|valid_updates"].sum(), d[f"{cand}|ready_updates"].sum()
                rows.append({"output": out, "condition": cond, "candidate": cand, "eligible": len(d),
                             "clips": int(ok.sum()), "groups": int(d.group_id[ok].nunique()),
                             "clip_coverage_pct": 100 * ok.mean(), "valid_update_pct": 100 * vu / ru if ru else np.nan,
                             "mae": mt["mae"], "rmse": mt["rmse"], "pearson_r": mt["pearson_r"],
                             "within5_pct": mt["acc_5bpm_pct"], "bias": mt["bias"],
                             "const_mae_same_clips": float(np.mean(np.abs(const - y[ok])))})
        base = per[per.condition == "baseline"].set_index("clip_id")
        pairs = [(f"{c} vs baseline", cand, c, cand, "baseline") for c in CONDITIONS[1:] for cand in CANDIDATES]
        pairs += [(f"V4 vs R0 @ {c}", "V4", c, "R0", c) for c in CONDITIONS]
        for name, ca, cond_a, cb, cond_b in pairs:
            da, db = per[per.condition == cond_a].set_index("clip_id"), per[per.condition == cond_b].set_index("clip_id")
            ids = da.index.intersection(db.index)
            a, b = da.loc[ids, f"{ca}|{out}"].to_numpy(float), db.loc[ids, f"{cb}|{out}"].to_numpy(float)
            y, g = base.loc[ids, "ref"].to_numpy(float), base.loc[ids, "group_id"].to_numpy()
            ok = np.isfinite(a) & np.isfinite(b)
            r = {"output": out, "comparison": name, "clips": int(ok.sum()), "groups": len(set(g[ok])),
                 "const_mae_same_clips": float(np.mean(np.abs(const - y[ok]))) if ok.any() else np.nan,
                 "mae_a": paired_metrics(a[ok], y[ok])["mae"], "mae_b": paired_metrics(b[ok], y[ok])["mae"],
                 "r_a": paired_metrics(a[ok], y[ok])["pearson_r"], "r_b": paired_metrics(b[ok], y[ok])["pearson_r"]}
            for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r"), ("acc_5bpm_pct", "d_within5")):
                v, lo, hi = bootstrap_diff_ci(g[ok], a[ok], b[ok], y[ok], metric, n_boot, seed)
                r |= {key: v, f"{key}_lo": lo, f"{key}_hi": hi}
            comps.append(r)
    return pd.DataFrame(rows), pd.DataFrame(comps)


def collect(clips: list[dict], cfg: dict, key: str, cache_root: Path, workers: int,
            candidates: dict | None = None, root: Path | None = None, c5_root: Path = C5_ROOT
            ) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """C5 encodes, all-region frontend per condition (cached), replay of the candidates (default
    R0 / V4) -> per-clip rows. ``root`` defaults to the SRMC raw data."""
    root = DATA_ROOTS["srmc"] if root is None else root
    candidates = CANDIDATES if candidates is None else candidates
    # C5 encodes
    enc_jobs = [(str(root / c["video_path"]), str(c5_root / f"{c['clip_id']}.mp4"), float(c["measured_fps"]))
                for c in clips]
    with ProcessPoolExecutor(max(1, workers // 2)) as ex:
        enc = pd.DataFrame(list(ex.map(c5_encode, enc_jobs)))
    # frontend per condition (baseline cache = the Experiment 2 all-region cache)
    jobs = []
    for cond in CONDITIONS:
        for c in clips:
            cid = c["clip_id"] if cond == "baseline" else f"{c['clip_id']}@{cond}"
            cf = cache_path(cache_root, key, cid)
            if cf.is_file():
                continue
            video = c5_root / f"{c['clip_id']}.mp4" if cond == "c5" else root / c["video_path"]
            jobs.append((cid, str(video), cfg, str(cf), cond))
    print(f"frontend: {len(jobs)} clip-conditions to run", file=sys.stderr)
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        fe = pd.DataFrame(list(ex.map(frontend_clip, jobs))) if jobs else pd.DataFrame()
    rjobs = [(str(cache_path(cache_root, key, c["clip_id"] if cond == "baseline" else f"{c['clip_id']}@{cond}")),
              c, cond, candidates) for cond in CONDITIONS for c in clips]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
        per = pd.DataFrame([r for r in ex.map(replay, rjobs, chunksize=2) if r is not None])
    return per, enc, fe


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="C4 / C5 constraint evaluation of R0 and V4 (D38).")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/constraints"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    t0 = time.time()
    cfg = apply_overrides(load_config(CANDIDATES["R0"][0]), [f"roi.ids={ALL_IDS}"])
    key, desc = frontend_key(cfg)
    write_key_description(a.cache_root, key, desc)
    ns = SimpleNamespace(splits=a.splits, manifest=a.manifest, clips=None, limit=None)
    const = float(np.median([float(c["hr_bpm"]) for c in _clips(SimpleNamespace(**vars(ns), split="train"))]))
    clips = _clips(SimpleNamespace(**vars(ns), split=a.split))
    per, enc, fe = collect(clips, cfg, key, a.cache_root, a.workers)
    metrics, comps = evaluate(per, const, a.n_boot, a.seed)
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-srmc-{a.split}")
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    enc.to_csv(out / "c5_encodes.csv", index=False)
    if len(fe):
        fe.to_csv(out / "frontend.csv", index=False)
    errors = [] if fe.empty else fe[fe.error != ""][["clip_id", "condition", "error"]].to_dict("records")
    (out / "run_meta.json").write_text(json.dumps(
        {"split": a.split, "frontend_key": key, "constant_bpm": const, "conditions": CONDITIONS,
         "configs": {k: str(v[0]) for k, v in CANDIDATES.items()},
         "versions": {k: load_config(v[0])["config_version"] for k, v in CANDIDATES.items()},
         "c5": {"kbps_target": C5_KBPS, "max_fps": C5_MAX_FPS, "kbps_max_measured": float(enc.kbps.max()),
                "fps_max_measured": float(enc.fps.max()), "encode_errors": int((enc.error != "").sum())},
         "frontend_errors": errors, "criteria": __doc__, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 250)
    print(enc[["k", "fps", "kbps"]].describe().round(2).to_string(), file=sys.stderr)
    print(metrics.round(3).to_string(index=False), file=sys.stderr)
    print(comps[["output", "comparison", "clips", "mae_a", "mae_b", "d_mae", "d_mae_lo", "d_mae_hi", "r_a", "r_b",
                 "d_r", "d_r_lo", "d_r_hi"]].round(3).to_string(index=False), file=sys.stderr)
    print(f"frontend errors: {len(errors)}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
