"""Experiment 2B audit: are the pooled regions where they should be, and is the pool exact?

    python -m facevitals.benchmarks.round1.roi_placement_audit --split train --every 10

Re-runs the frontend (MediaPipe 478 landmarks) on each clip and, on every N-th frame with a
target, measures for each region (3 ROIs, glabella, nasal dorsum, 21 patches) **from geometry
and pixel statistics only; no frame or crop is saved or shown**:
- feature overlap: fraction of the region's pixels inside the convex hull of the mesh eyebrows,
  eyes or outer lips, and outside the mesh face oval (hulls over-cover curved brows, so the
  brow figure is an upper bound);
- relative skin fraction: share of region pixels passing a YCrCb skin rule (Cr 133-173,
  Cb 77-127) divided by the same share in the two cheek ROIs of that frame. The absolute rule
  is skin-tone biased; the ratio flags hair, brows, nostril shadow or occluders that differ
  from the subject's own cheek skin;
- pose: yaw proxy (nose tip offset between the face-oval sides, -1..1) and roll;
- pool exactness: pixels covered by more than one patch, and the pixel-weighted pool of the 21
  patch means vs the mean over the union mask (same dark / bright exclusion).
Limits: the mesh oval's top is not the hairline; occlusion by hands or objects is not
detected except through the skin ratio. Labels (GT) are not used.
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

import cv2
import numpy as np
import pandas as pd

from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS, DATA_ROOTS, PATCHES
from facevitals.roi.extract import _rasterise
from facevitals.runtime import FrontendStage, apply_overrides, load_config
from facevitals.vision.landmarks import extra_polygons, roi_polygons

MP_BROWS = ((46, 53, 52, 65, 55, 70, 63, 105, 66, 107), (276, 283, 282, 295, 285, 300, 293, 334, 296, 336))
MP_EYES = ((33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246),
           (362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398))
MP_LIPS = ((61, 146, 91, 181, 84, 17, 314, 405, 321, 375, 291, 409, 270, 269, 267, 0, 37, 39, 40, 185),)
MP_OVAL = (10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148, 176,
           149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109)
DARK, BRIGHT = 5, 250


def _hull(pts: np.ndarray, idx) -> np.ndarray:
    return cv2.convexHull(pts[list(idx)].astype(np.float32)).reshape(-1, 2).astype(float)


def frame_audit(rgb: np.ndarray, pts: np.ndarray, scheme: str) -> list[dict] | None:
    polys = roi_polygons(pts, scheme)
    extra = extra_polygons(pts, scheme)
    if polys is None or extra is None:
        return None
    polys = polys | extra
    feats = {"brow": [_hull(pts, i) for i in MP_BROWS], "eye": [_hull(pts, i) for i in MP_EYES],
             "lips": [_hull(pts, i) for i in MP_LIPS]}
    oval = pts[list(MP_OVAL)]
    allp = np.vstack([*polys.values(), oval])
    h, w = rgb.shape[:2]
    x0, y0 = np.floor(allp.min(0)).astype(int)
    x1, y1 = np.ceil(allp.max(0)).astype(int)
    bw, bh = x1 - x0 + 1, y1 - y0 + 1
    if bw * bh > 4 * h * w:
        return None
    # canvas of the frame pixels under the box (outside the frame = not counted)
    canvas = np.zeros((bh, bw, 3), np.uint8)
    inside = np.zeros((bh, bw), bool)
    fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x1 + 1, w), min(y1 + 1, h)
    canvas[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] = rgb[fy0:fy1, fx0:fx1]
    inside[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0] = True
    ok = inside & (canvas.min(2) > DARK) & (canvas.max(2) < BRIGHT)
    ycc = cv2.cvtColor(canvas, cv2.COLOR_RGB2YCrCb)
    skin = (ycc[..., 1] >= 133) & (ycc[..., 1] <= 173) & (ycc[..., 2] >= 77) & (ycc[..., 2] <= 127)

    def mask(poly):
        return _rasterise(np.asarray(poly, float), x0, y0, bw, bh) > 0

    fm = {k: np.any([mask(p) for p in v], axis=0) for k, v in feats.items()}
    fm["outside_oval"] = ~mask(_hull(pts, MP_OVAL))
    masks = {k: mask(v) & ok for k, v in polys.items()}
    cheek = masks["left_cheek"] | masks["right_cheek"]
    cheek_skin = skin[cheek].mean() if cheek.any() else np.nan
    # pose
    le, re = pts[234], pts[454]
    dl, dr = np.linalg.norm(pts[1] - le), np.linalg.norm(pts[1] - re)
    yaw = float((dl - dr) / (dl + dr)) if dl + dr > 0 else np.nan
    eye_vec = pts[[362, 263]].mean(0) - pts[[33, 133]].mean(0)
    roll = float(np.degrees(np.arctan2(eye_vec[1], eye_vec[0])))
    rows = []
    for k, m in masks.items():
        n = int(m.sum())
        r = {"region": k, "px": n, "yaw": yaw, "roll_deg": roll}
        if n:
            r |= {f"{f}_frac": float(fm[f][m].mean()) for f in fm}
            r["skin_ratio"] = float(skin[m].mean() / cheek_skin) if cheek_skin and cheek_skin > 0 else np.nan
        rows.append(r)
    # pool exactness over the 21 patches
    stack = np.stack([masks[p] for p in PATCHES])
    cover = stack.sum(0)
    union = cover > 0
    means = np.array([canvas[masks[p]].mean(0) if masks[p].any() else np.full(3, np.nan) for p in PATCHES])
    cnt = stack.reshape(len(PATCHES), -1).sum(1).astype(float)
    good = cnt > 0
    pooled = (means[good] * cnt[good, None]).sum(0) / cnt[good].sum() if good.any() else np.full(3, np.nan)
    direct = canvas[union].mean(0) if union.any() else np.full(3, np.nan)
    rows.append({"region": "_pool_check", "px": int(union.sum()), "yaw": yaw, "roll_deg": roll,
                 "multi_cover_px": int((cover > 1).sum()),
                 "pool_vs_union_max_abs": float(np.nanmax(np.abs(pooled - direct)))})
    return rows


def audit_clip(job: tuple) -> dict:
    clip, video, cfg, every = job
    from facevitals.acquisition import VideoFileSource

    cv2.setNumThreads(1)
    stage, rows, n = None, [], 0
    try:
        stage = FrontendStage.from_config(cfg)
        with VideoFileSource(video) as src:
            for f in src:
                r, _ = stage.process(f)
                n += 1
                t = r.target
                if n % every or t is None or t.landmarks_xy is None or t.landmark_scheme != "mediapipe_478":
                    continue
                fr = frame_audit(f.rgb, np.asarray(t.landmarks_xy, float), t.landmark_scheme)
                for x in fr or []:
                    rows.append({"clip_id": clip["clip_id"], "frame": n, **x})
        return {"clip_id": clip["clip_id"], "rows": rows, "error": ""}
    except Exception as e:  # noqa: BLE001 - report and continue
        return {"clip_id": clip["clip_id"], "rows": rows, "error": f"{type(e).__name__}: {e}"}
    finally:
        if stage is not None:
            stage.close()


def summarise(df: pd.DataFrame, clips: pd.DataFrame) -> pd.DataFrame:
    d = df[df.region != "_pool_check"].merge(clips, on="clip_id", how="left")
    d["kind"] = np.where(d.region.str.startswith("patch"), d.region, d.region)
    feats = ["brow_frac", "eye_frac", "lips_frac", "outside_oval_frac"]
    out = []
    for reg, g in d.groupby("region", sort=False):
        row = {"region": reg, "frames": len(g), "px_median": g.px.median(), "px_p5": g.px.quantile(0.05),
               "skin_ratio_median": g.skin_ratio.median(), "skin_ratio_p5": g.skin_ratio.quantile(0.05),
               "pct_frames_skin_ratio_lt_0.8": 100 * (g.skin_ratio < 0.8).mean()}
        for f in feats:
            row |= {f"{f}_mean": g[f].mean(), f"pct_frames_{f}_gt_0.10": 100 * (g[f] > 0.10).mean()}
        out.append(row)
    return pd.DataFrame(out)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="ROI placement and pooling audit (Experiment 2B).")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--every", type=int, default=10)
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/diagnostics/roi_placement"))
    p.add_argument("--workers", type=int, default=8)
    a = p.parse_args(argv)
    t0 = time.time()
    cfg = apply_overrides(load_config(a.config), [f"roi.ids={ALL_IDS}"])
    clips = _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split=a.split, clips=None, limit=None))
    jobs = [(c, str(DATA_ROOTS["srmc"] / c["video_path"]), cfg, a.every) for c in clips]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(audit_clip, jobs))
    df = pd.DataFrame([x for r in res for x in r["rows"]])
    meta = pd.DataFrame([{"clip_id": c["clip_id"], "skin_tone": c["skin_tone"], "task": c["task"]} for c in clips])
    out = a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    df.to_csv(out / "per_frame_region.csv.gz", index=False)
    s = summarise(df, meta)
    s.to_csv(out / "summary.csv", index=False)
    d = df[df.region != "_pool_check"].merge(meta, on="clip_id")
    d["yaw_bin"] = pd.cut(d.yaw.abs(), [0, 0.15, 0.3, 1.0], labels=["<0.15", "0.15-0.3", ">0.3"], include_lowest=True)
    d["group"] = np.where(d.region.str.startswith("patch"), "patches", d.region)
    strata = (d.groupby(["group", "skin_tone"]).agg(skin_ratio=("skin_ratio", "median"),
                                                    brow=("brow_frac", "mean"), oval_out=("outside_oval_frac", "mean"))
              .reset_index())
    pose = (d.groupby(["group", "yaw_bin"], observed=True).agg(frames=("px", "size"), skin_ratio=("skin_ratio", "median"),
                                                              oval_out=("outside_oval_frac", "mean"),
                                                              brow=("brow_frac", "mean")).reset_index())
    strata.to_csv(out / "by_skin_tone.csv", index=False)
    pose.to_csv(out / "by_yaw.csv", index=False)
    pc = df[df.region == "_pool_check"]
    pool = {"frames": len(pc), "frames_with_multi_cover_px": int((pc.multi_cover_px > 0).sum()),
            "multi_cover_px_max": int(pc.multi_cover_px.max()) if len(pc) else 0,
            "pool_vs_union_max_abs_rgb": float(pc.pool_vs_union_max_abs.max()) if len(pc) else np.nan,
            "yaw_abs_p50_p95": [float(pc.yaw.abs().median()), float(pc.yaw.abs().quantile(0.95))] if len(pc) else []}
    errors = [(r["clip_id"], r["error"]) for r in res if r["error"]]
    (out / "run_meta.json").write_text(json.dumps({"split": a.split, "every": a.every, "clips": len(clips),
                                                   "errors": errors, "pool_check": pool, "criteria": __doc__,
                                                   "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 250)
    print(s.round(3).to_string(index=False), file=sys.stderr)
    print("\n" + pose.round(3).to_string(index=False), file=sys.stderr)
    print("\n" + strata.round(3).to_string(index=False), file=sys.stderr)
    print(f"\npool check: {pool}\nerrors: {len(errors)}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
