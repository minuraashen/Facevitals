"""Benchmark-to-runtime parity for the frozen candidates (D38).

    python -m facevitals.benchmarks.round1.runtime_parity --n-clips 8

For each selected SRMC training clip and each config (R0 = round1_classical.yaml, V4 =
round1_classical_v4.yaml):
- **runtime**: the deployable ``HrPipeline`` streams the video frame by frame (bounded buffers,
  no look-ahead), with the config's own ROI layout (V4 pools inside ``RoiExtractor``);
- **benchmark**: the Experiment 2 all-region cache replayed through ``hr_spatial.project`` and
  ``SignalStage`` (how D33-D37 numbers were produced).
Compared per frame: ROI validity, pixel count, raw RGB mean; per 1 s update: timestamp, buffer
state, value and validity of every method; per clip: the median-of-valid CHROM HR. Parity means
identical validity / counts / timestamps and value differences at floating-point level.
Clips are chosen to cover the recording formats (codec x resolution x rotation), first in
clip-id order per format. Single-process timing (Mac, not Pi) is reported for information only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from facevitals.acquisition import VideoFileSource
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_pooling import _format
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS, DATA_ROOTS, VARIANTS, project
from facevitals.evaluation import clip_estimate
from facevitals.runtime import HrPipeline, SignalStage, apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import cache_path, load_records

CONFIGS = {"R0": Path("configs/deployment/round1_classical.yaml"),
           "V4": Path("configs/deployment/round1_classical_v4.yaml")}
SPECS = {"R0": VARIANTS["R0"], "V4": VARIANTS["V4_patch_pooled"]}


def _upd_rows(updates, methods) -> list[dict]:
    rows = []
    for u in updates:
        for m in methods:
            r = u.results[m]
            rows.append({"t": u.output_timestamp_s, "state": u.buffer_state, "method": m,
                         "value": np.nan if r.value is None else float(r.value), "validity": str(r.validity)})
    return rows


def run_clip(clip: dict, cache_root: Path, key_all: str) -> dict:
    out = {"clip_id": clip["clip_id"]}
    records_all, _ = load_records(cache_path(cache_root, key_all, clip["clip_id"]))
    for name, path in CONFIGS.items():
        cfg = load_config(path)
        methods = list(cfg["rppg"]["methods"])
        pipe = HrPipeline.from_config(cfg)
        obs_rt, upd_rt, ms = [], [], []
        try:
            with VideoFileSource(DATA_ROOTS["srmc"] / clip["video_path"]) as src:
                for f in src:
                    t0 = time.perf_counter()
                    _, rec, u = pipe.process(f)
                    ms.append((time.perf_counter() - t0) * 1e3)
                    obs_rt.append(rec)
                    if u is not None:
                        upd_rt.append(u)
        finally:
            pipe.close()
        stage = SignalStage.from_config(cfg)
        recs_bm = [r.__class__(r.timestamp_s, r.sequence_id, r.target_id, r.epoch, r.target_state,
                               project(r.obs, SPECS[name])) for r in records_all]
        upd_bm = list(stage.replay(recs_bm))
        # per-frame comparison
        n = min(len(obs_rt), len(recs_bm))
        same_frames = len(obs_rt) == len(recs_bm)
        vmis = cnt_mis = 0
        max_rgb = 0.0
        for a, b in zip(obs_rt[:n], recs_bm[:n], strict=True):
            if (a.obs is None) != (b.obs is None):
                vmis += 1
                continue
            if a.obs is None:
                continue
            vmis += int(np.any(a.obs.valid != b.obs.valid))
            cnt_mis += int(np.any(a.obs.valid_pixel_count != b.obs.valid_pixel_count))
            both = a.obs.valid & b.obs.valid
            if both.any():
                max_rgb = max(max_rgb, float(np.max(np.abs(a.obs.mean_rgb[both] - b.obs.mean_rgb[both]))))
        ra, rb = pd.DataFrame(_upd_rows(upd_rt, methods)), pd.DataFrame(_upd_rows(upd_bm, methods))
        same_updates = len(ra) == len(rb) and np.allclose(ra.t, rb.t) and (ra.state == rb.state).all() \
            and (ra.validity == rb.validity).all()
        dv = float(np.nanmax(np.abs(ra.value - rb.value))) if same_updates and ra.value.notna().any() else np.nan
        ch_rt = clip_estimate([u.results["chrom"].value for u in upd_rt])
        ch_bm = clip_estimate([u.results["chrom"].value for u in upd_bm])
        out |= {f"{name}_frames_rt": len(obs_rt), f"{name}_frames_match": same_frames,
                f"{name}_validity_mismatch_frames": vmis, f"{name}_count_mismatch_frames": cnt_mis,
                f"{name}_max_abs_rgb_diff": max_rgb, f"{name}_updates_match": bool(same_updates),
                f"{name}_max_abs_value_diff": dv, f"{name}_chrom_clip_rt": ch_rt, f"{name}_chrom_clip_bm": ch_bm,
                f"{name}_ms_p50": float(np.median(ms)), f"{name}_ms_p95": float(np.percentile(ms, 95)),
                f"{name}_ok_updates": int(sum(u.results["chrom"].value is not None for u in upd_rt))}
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Runtime parity for R0 / V4 (D38).")
    p.add_argument("--n-clips", type=int, default=8)
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/runtime_parity"))
    a = p.parse_args(argv)
    t0 = time.time()
    base = load_config(CONFIGS["R0"])
    key_all, _ = frontend_key(apply_overrides(base, [f"roi.ids={ALL_IDS}"]))
    clips = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train", clips=None, limit=None))
    by_fmt: dict[str, list] = {}
    for c in clips:
        by_fmt.setdefault(_format(DATA_ROOTS["srmc"] / c["video_path"], c.get("rotation_deg", "0")), []).append(c)
    chosen, i = [], 0
    while len(chosen) < a.n_clips and any(i < len(v) for v in by_fmt.values()):
        chosen += [v[i] for v in by_fmt.values() if i < len(v)][: a.n_clips - len(chosen)]
        i += 1
    rows = []
    for c in chosen:
        r = run_clip(c, a.cache_root, key_all)
        r["format"] = next(k for k, v in by_fmt.items() if c in v)
        rows.append(r)
        print(f"{c['clip_id']}: R0 updates match {r['R0_updates_match']}, V4 {r['V4_updates_match']}", file=sys.stderr)
    df = pd.DataFrame(rows)
    out = a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    df.to_csv(out / "parity.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps({"configs": {k: str(v) for k, v in CONFIGS.items()},
                                                   "versions": {k: load_config(v)["config_version"]
                                                                for k, v in CONFIGS.items()},
                                                   "criteria": __doc__, "elapsed_s": round(time.time() - t0, 1)},
                                                  indent=2))
    pd.set_option("display.width", 250)
    print(df.T.to_string(), file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
