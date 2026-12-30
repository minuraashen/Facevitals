"""Can SRMC-like compression destroy the pulse? UBFC raw clips re-encoded and re-measured.

    python -m facevitals.benchmarks.round1.compression_test --workers 8

Levels (UBFC raw = 24 bits/pixel RGB is the existing reference run):
- ``x264_lossless420``: H.264 lossless after 4:2:0 chroma subsampling (subsampling only);
- ``x264_bpp<b>``: H.264 at b bits per pixel per frame (target bitrate = b * w * h * fps);
- ``x265_bpp0.15``: HEVC at 0.15 bits/pixel (most SRMC clips are HEVC);
- ``x265_bpp0.15_gop30`` / ``x264_bpp0.15_gop30``: the same bitrate with a fixed keyframe every 30
  frames (no scene-cut keyframes), matching SRMC's ~1 s keyframe cadence (capture check: 150 of
  193 SRMC clips; the default x265 interval is 250 frames). Same interpretation rule as above.
SRMC itself: H.264/HEVC 4:2:0 at 0.12-0.22 bits/pixel.

Interpretation, fixed before the results (CHROM, at the SRMC-like levels 0.12 / 0.19 / HEVC 0.15):
compression explains the SRMC result if MAE >= 8 bpm and the reference is the largest peak in
< 50 % of ROI-windows; it does not if MAE stays < 3 bpm; otherwise partial.

Re-encoded videos are human data: written under ``datasets/processed/ubfc_compressed/`` (not in
Git), atomically (temp file renamed on success; failures leave nothing). No frames are shown.
References are used for scoring only. Analysis reuses ``hr_diagnostic.analyse_clip``.
"""

from __future__ import annotations

import argparse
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

from facevitals.benchmarks.round1.hr_baseline import run_frontend
from facevitals.benchmarks.round1.hr_diagnostic import DATA_ROOTS, analyse_clip
from facevitals.datasets.records import read_manifest
from facevitals.evaluation import clip_estimate, paired_metrics
from facevitals.runtime import apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, write_key_description

LEVELS = {  # name -> ffmpeg video args (bitrate filled per clip)
    "x264_lossless420": ["-c:v", "libx264", "-preset", "medium", "-qp", "0", "-pix_fmt", "yuv420p"],
    "x264_bpp1.0": ("libx264", 1.0), "x264_bpp0.5": ("libx264", 0.5), "x264_bpp0.19": ("libx264", 0.19),
    "x264_bpp0.12": ("libx264", 0.12), "x264_bpp0.05": ("libx264", 0.05), "x265_bpp0.15": ("libx265", 0.15),
    "x265_bpp0.15_gop30": ("libx265", 0.15, 30), "x264_bpp0.15_gop30": ("libx264", 0.15, 30),
}
OUT_ROOT = Path("datasets/processed/ubfc_compressed")


def _probe(path: Path) -> dict:
    o = json.loads(subprocess.run(
        ["ffprobe", "-v", "error", "-count_frames", "-select_streams", "v:0", "-show_entries",
         "stream=nb_read_frames,codec_name,pix_fmt:format=bit_rate", "-of", "json", str(path)],
        capture_output=True, text=True, check=True).stdout)
    s = o["streams"][0]
    return {"frames": int(s["nb_read_frames"]), "codec": s["codec_name"], "pix_fmt": s["pix_fmt"],
            "bit_rate": float(o["format"].get("bit_rate", "nan"))}


def encode(job: tuple) -> dict:
    src, dst, level, w, h, fps = job
    dst = Path(dst)
    out = {"level": level, "dst": str(dst), "error": ""}
    if not dst.is_file():
        spec = LEVELS[level]
        if isinstance(spec, tuple):
            codec, bpp, gop = (*spec, None)[:3]
            kbps = bpp * w * h * fps / 1000
            vargs = ["-c:v", codec, "-preset", "medium", "-b:v", f"{kbps:.0f}k", "-maxrate", f"{1.5 * kbps:.0f}k",
                     "-bufsize", f"{2 * kbps:.0f}k", "-pix_fmt", "yuv420p"]
            if codec == "libx265":
                xp = "log-level=error" + (f":keyint={gop}:min-keyint={gop}:scenecut=0" if gop else "")
                vargs += ["-tag:v", "hvc1", "-x265-params", xp]
            elif gop:
                vargs += ["-g", str(gop), "-keyint_min", str(gop), "-sc_threshold", "0"]
        else:
            vargs = list(spec)
        tmp = dst.with_name(dst.stem + ".tmp.mp4")
        dst.parent.mkdir(parents=True, exist_ok=True)
        try:
            subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(src), "-an", "-fps_mode", "passthrough",
                            "-threads", "2", *vargs, str(tmp)], check=True, capture_output=True, text=True)
            tmp.replace(dst)
        except subprocess.CalledProcessError as e:
            tmp.unlink(missing_ok=True)
            return out | {"error": e.stderr[-300:]}
    p = _probe(dst)
    return out | p | {"bpp": p["bit_rate"] / (w * h * fps)}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="UBFC compression test.")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/diagnostics/compression"))
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--levels", nargs="*", default=list(LEVELS))
    a = p.parse_args(argv)
    t0 = time.time()
    cfg = apply_overrides(load_config(a.config), [])
    key, desc = frontend_key(cfg)
    write_key_description(a.cache_root, key, desc)
    base = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                  key=lambda r: r["clip_id"])
    out = a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)

    jobs, clips = [], {"raw": base}
    for lv in a.levels:
        clips[lv] = []
        for r in base:
            rel = f"{lv}/{r['clip_id']}.mp4"
            jobs.append((str(DATA_ROOTS["ubfc"] / r["video_path"]), str(OUT_ROOT / rel), lv,
                         int(r["width"]), int(r["height"]), float(r["measured_fps"])))
            clips[lv].append(dict(r, clip_id=f"{r['clip_id']}@{lv}", video_path=rel))
    with ProcessPoolExecutor(max(1, a.workers // 2)) as ex:
        enc = list(ex.map(encode, jobs))
    enc = pd.DataFrame(enc)
    enc.to_csv(out / "encodes.csv", index=False)
    if (enc.error != "").any():
        print("encode errors:\n", enc[enc.error != ""][["dst", "error"]].to_string(), file=sys.stderr)
    raw_frames = {r["clip_id"]: _probe(DATA_ROOTS["ubfc"] / r["video_path"])["frames"] for r in base}
    enc["clip_name"] = enc.dst.map(lambda s: Path(s).stem)
    enc["frames_match"] = enc.frames == enc.clip_name.map(raw_frames)
    enc.to_csv(out / "encodes.csv", index=False)

    rows = []
    for lv, cl in clips.items():
        if lv != "raw":
            run_frontend(SimpleNamespace(data_root=OUT_ROOT, cache_root=a.cache_root, workers=a.workers), cfg, cl, key)
        refs = [float(c["hr_bpm"]) for c in cl]
        jobs = [(str(cache_path(a.cache_root, key, c["clip_id"])), cfg, c, "ubfc", refs[(i + len(cl) // 2) % len(cl)])
                for i, c in enumerate(cl)]
        with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
            res = [r for r in ex.map(analyse_clip, jobs, chunksize=2) if r is not None]
        w = pd.DataFrame([x for r in res for x in r["rows"]])
        w.to_csv(out / f"windows_{lv}.csv", index=False)
        bpp = float(enc[enc.level == lv].bpp.median()) if lv != "raw" else 24.0
        for m in cfg["rppg"]["methods"]:
            hr, ref = [], []
            for r in res:
                v = [u["value"] for u in r["updates"] if u["method"] == m]
                hr.append(clip_estimate(v))
                ref.append(r["meta"]["ref_clip_bpm"])
            hr, ref = np.array(hr, float), np.array(ref, float)
            ok = np.isfinite(hr)
            met = paired_metrics(hr[ok], ref[ok]) if ok.sum() >= 3 else {}
            x = w[w.method == m] if len(w) else w
            rows.append({"level": lv, "bpp_median": bpp, "method": m, "clips": f"{int(ok.sum())}/{len(res)}",
                         "mae": met.get("mae"), "pearson_r": met.get("pearson_r"), "within5_pct": met.get("acc_5bpm_pct"),
                         "bias": met.get("bias"),
                         "ref_first": float((x.ref_rank == 1).mean()) if len(x) else np.nan,
                         "decoy_first": float((x.decoy_ref_rank == 1).mean()) if len(x) else np.nan,
                         "ref_pct": float(x.ref_pct.mean()) if len(x) else np.nan})
    res = pd.DataFrame(rows)
    res.to_csv(out / "result.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(
        {"config_version": cfg.get("config_version"), "frontend_key": key, "levels": a.levels,
         "criteria": __doc__, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 200)
    print(enc.groupby("level").agg(bpp=("bpp", "median"), bpp_min=("bpp", "min"), bpp_max=("bpp", "max"),
                                   frames_match=("frames_match", "all")).round(3).to_string(), file=sys.stderr)
    print("\n" + res.round(3).to_string(index=False), file=sys.stderr)
    print(f"\nwrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
