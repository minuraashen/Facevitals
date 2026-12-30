"""Skin-sampling audit (D42): forehead markings and the clipping rule, by supplied skin tone.

    python -m facevitals.benchmarks.round1.skin_sampling_audit

Training split only. Pre-registered in D42 (stop rules there).
(a) Visual sheets for <= 24 clips (8 per supplied tone, round-robin over recording formats in
    clip-id order, independent of HR error): 3 predefined frames (first valid V4 pool at or after
    25 / 50 / 75 % of the clip) with the 21 V4 patch outlines and clipped pixels in magenta.
    **Identifiable faces: written to the git-ignored output folder only, for a team member to
    annotate blind to errors** (``annotations_template.csv``). Nothing about HR is on the sheets.
(b) All train clips, about one sampled face frame per second: per patch total / retained pixels,
    dark (any channel <= dark_max) and bright (>= bright_min) exclusions per channel, patches
    invalidated by clipping rather than visibility, and an *unvalidated* colour-deviation screen:
    share of a patch's retained pixels whose CIE Lab colour deviates from the subject's own cheek
    ROI pixels in that frame by > 5 robust SDs in L*, a* or b* (floors 3 / 2 / 2). Cheek patches
    are the control; the forehead is naturally brighter and shinier, so this flags candidates for
    the visual audit, it does not detect marks.
    From the existing all-region cache: V4 pooled per-channel DC and normalised band-limited
    variation (SD of detrended, band-passed x / mean - 1 in valid 10 s windows).
(c) Descriptive accuracy by supplied tone and lighting from the D40 baseline run (frozen V4-CHROM,
    R0-CHROM): MAE, r, bias, within +-5, coverage, constant on the same clips, group-bootstrap CIs.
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
from facevitals.benchmarks.round1.hr_pooling import _format
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS, DATA_ROOTS, PATCHES, VARIANTS, project
from facevitals.evaluation import bootstrap_ci, paired_metrics
from facevitals.roi.extract import _rasterise
from facevitals.runtime import FrontendStage, apply_overrides, load_config
from facevitals.runtime.roi_cache import cache_path, load_records
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import HR_BAND_HZ, bandpass
from facevitals.signal.resample import resample_uniform
from facevitals.vision.landmarks import extra_polygons, roi_polygons

V4_CFG = Path("configs/deployment/round1_classical_v4.yaml")
TONES = ["Dark", "Medium Fair", "Fair"]
PER_TONE = 8
FRAC = (0.25, 0.50, 0.75)
FOREHEAD = [f"patch_{i:02d}" for i in range(6)] + ["patch_18"]  # forehead rows + glabella
CH = "RGB"
FLOORS = np.array([3.0, 2.0, 2.0])  # L*, a*, b*
D40_RUN = Path("outputs/benchmarks/constraints/20261202-005419-srmc-train")


def _mask(poly: np.ndarray, h: int, w: int):
    """(y0, x0, boolean mask clipped to the frame, total polygon pixels) or None."""
    x0, y0 = np.floor(poly.min(0)).astype(int)
    x1, y1 = np.ceil(poly.max(0)).astype(int)
    m = _rasterise(poly, x0, y0, x1 - x0 + 1, y1 - y0 + 1) > 0
    total = int(m.sum())
    fx0, fy0, fx1, fy1 = max(x0, 0), max(y0, 0), min(x1 + 1, w), min(y1 + 1, h)
    if total == 0 or fx0 >= fx1 or fy0 >= fy1:
        return None
    return fy0, fx0, m[fy0 - y0:fy1 - y0, fx0 - x0:fx1 - x0], total


def frame_stats(rgb: np.ndarray, polys: dict, dark_max: int, bright_min: int, min_px: int, min_vis: float):
    h, w = rgb.shape[:2]
    lab = None
    cheek = []
    rows, masks = [], {}
    for rid in [*PATCHES, "left_cheek", "right_cheek"]:
        poly = polys.get(rid)
        mm = None if poly is None else _mask(np.asarray(poly, float), h, w)
        if mm is None:
            if rid in PATCHES:
                rows.append({"patch": rid, "total": 0, "inside": 0, "retained": 0, "valid": False, "clip_invalid": False})
            continue
        fy0, fx0, m, total = mm
        px = rgb[fy0:fy0 + m.shape[0], fx0:fx0 + m.shape[1]][m]
        dark = px <= dark_max
        bright = px >= bright_min
        keep = ~(dark.any(1) | bright.any(1))
        masks[rid] = (fy0, fx0, m, keep)
        if rid in ("left_cheek", "right_cheek"):
            cheek.append(px[keep])
            continue
        inside = len(px)
        vis_ok = inside / total >= min_vis
        r = {"patch": rid, "total": total, "inside": inside, "retained": int(keep.sum()),
             "valid": bool(vis_ok and keep.sum() >= min_px),
             "clip_invalid": bool(vis_ok and inside >= min_px and keep.sum() < min_px),
             "dark_any": int(dark.any(1).sum()), "bright_any": int(bright.any(1).sum())}
        for i, c in enumerate(CH):
            r[f"dark_{c}"], r[f"bright_{c}"] = int(dark[:, i].sum()), int(bright[:, i].sum())
        r["dc_R"], r["dc_G"], r["dc_B"] = (px[keep].mean(0) if keep.any() else np.full(3, np.nan))
        rows.append(r | {"_px": px[keep]})
    ref = np.concatenate(cheek) if cheek else np.empty((0, 3))
    if len(ref) >= 100:
        to_lab = lambda a: cv2.cvtColor(a.reshape(-1, 1, 3).astype(np.uint8), cv2.COLOR_RGB2LAB).reshape(-1, 3).astype(float)
        lab = to_lab(ref)
        med = np.median(lab, 0)
        sd = np.maximum(1.4826 * np.median(np.abs(lab - med), 0), FLOORS)
    for r in rows:
        px = r.pop("_px", None)
        if lab is None or px is None or not len(px):
            r["dev_frac"] = np.nan
            continue
        z = np.abs((to_lab(px) - med) / sd)
        r["dev_frac"] = float((z > 5).any(1).mean())
    return rows, masks


def render(rgb: np.ndarray, polys: dict, masks: dict, bbox) -> np.ndarray:
    img = rgb.copy()
    for rid in PATCHES:
        if rid in masks:
            fy0, fx0, m, keep = masks[rid]
            sub = img[fy0:fy0 + m.shape[0], fx0:fx0 + m.shape[1]]
            cl = np.zeros_like(m)
            cl[m] = ~keep
            sub[cl] = (255, 0, 255)
    th = max(1, round(min(rgb.shape[:2]) / 500))
    for rid in PATCHES:
        if polys.get(rid) is None:
            continue
        pts = np.round(np.asarray(polys[rid])).astype(np.int32)
        cv2.polylines(img, [pts], True, (0, 255, 0), th)
        c = pts.mean(0).astype(int)
        cv2.putText(img, rid[-2:], tuple(c), cv2.FONT_HERSHEY_SIMPLEX, 0.25 * th + 0.2, (255, 255, 0), th)
    x, y, w, h = bbox
    pad = 0.25
    x0, y0 = max(0, int(x - pad * w)), max(0, int(y - pad * h))
    x1, y1 = min(img.shape[1], int(x + (1 + pad) * w)), min(img.shape[0], int(y + (1 + pad) * h))
    crop = img[y0:y1, x0:x1]
    s = 520 / crop.shape[0]
    return cv2.resize(crop, (round(crop.shape[1] * s), 520), interpolation=cv2.INTER_AREA)


def audit_clip(job: tuple) -> dict:
    clip, video, cfg, sheet_path, n_frames_est, every = job
    from facevitals.acquisition import VideoFileSource

    cv2.setNumThreads(1)
    rc = cfg["roi"]
    dark_max, bright_min = rc.get("dark_max", 5), rc.get("bright_min", 250)
    min_px, min_vis = rc.get("min_valid_pixels", 50), rc.get("min_visibility", 0.5)
    targets = [int(f * n_frames_est) for f in FRAC] if sheet_path else []
    panels, rows, n, stage = [], [], -1, None
    try:
        stage = FrontendStage.from_config(cfg)
        with VideoFileSource(video) as src:
            for f in src:
                r, rec = stage.process(f)
                n += 1
                want_sheet = len(panels) < len(targets) and n >= targets[len(panels)]
                if n % every and not want_sheet:
                    continue
                t = r.target
                if t is None or t.landmarks_xy is None:
                    continue
                pts = np.asarray(t.landmarks_xy, float)
                polys = (roi_polygons(pts, t.landmark_scheme) or {}) | (extra_polygons(pts, t.landmark_scheme) or {})
                rgb = np.asarray(f.rgb)
                st, masks = frame_stats(rgb, polys, dark_max, bright_min, min_px, min_vis)
                v4_valid = bool(project(rec.obs, VARIANTS["V4_patch_pooled"]).valid[0]) if rec.obs is not None else False
                if n % every == 0:
                    rows += [{"clip_id": clip["clip_id"], "frame": n, "v4_valid": v4_valid, **x} for x in st]
                if want_sheet and v4_valid:
                    panels.append(render(rgb, polys, masks, t.bbox_xywh))
        if sheet_path and panels:
            Path(sheet_path).parent.mkdir(parents=True, exist_ok=True)
            sheet = np.hstack(panels)
            tmp = Path(sheet_path).with_suffix(".tmp.png")
            cv2.imwrite(str(tmp), cv2.cvtColor(sheet, cv2.COLOR_RGB2BGR))
            tmp.replace(sheet_path)
        return {"clip_id": clip["clip_id"], "rows": rows, "panels": len(panels), "error": ""}
    except Exception as e:  # noqa: BLE001 - report and continue
        if sheet_path:
            Path(sheet_path).unlink(missing_ok=True)
        return {"clip_id": clip["clip_id"], "rows": rows, "panels": 0, "error": f"{type(e).__name__}: {e}"}
    finally:
        if stage is not None:
            stage.close()


def signal_stats(job: tuple) -> dict:
    """V4 pooled per-channel DC and normalised band-limited variation from the cache."""
    cache_file, clip_id, cfg = job
    out = {"clip_id": clip_id}
    if not Path(cache_file).is_file():
        return out
    recs, _ = load_records(Path(cache_file))
    obs = [project(r.obs, VARIANTS["V4_patch_pooled"]) if r.obs is not None else None for r in recs]
    t = np.array([r.timestamp_s for r in recs])
    ok = np.array([o is not None and bool(o.valid[0]) for o in obs])
    rgb = np.array([o.mean_rgb[0] if o is not None else np.full(3, np.nan) for o in obs])
    if ok.sum() < 30:
        return out
    for i, c in enumerate(CH):
        out[f"dc_{c}"] = float(np.median(rgb[ok, i]))
    hr = cfg["hr"]
    var = {c: [] for c in CH}
    for te in np.arange(t[0] + 10, t[-1] + 1e-9, 5.0):
        sel = (t > te - 10) & (t <= te) & ok
        if sel.sum() < 60 or np.max(np.diff(t[sel]), initial=0) > 0.5:
            continue
        _, x, fs = resample_uniform(t[sel], rgb[sel])
        for i, c in enumerate(CH):
            y = x[:, i] / x[:, i].mean() - 1
            y = bandpass(detrend_signal(y, fs, hr.get("detrend", "none"), hr.get("detrend_cutoff_hz", 0.5)), fs,
                         HR_BAND_HZ, order=hr.get("bandpass_order", 2))
            var[c].append(float(np.std(y)))
    for c in CH:
        out[f"nvar_{c}_pct"] = 100 * float(np.median(var[c])) if var[c] else np.nan
    return out


def select_sheet_clips(clips: pd.DataFrame) -> pd.DataFrame:
    chosen = []
    for tone in TONES:
        d = clips[clips.skin_tone == tone].sort_values("clip_id")
        fmts = d.format.value_counts().index.tolist()
        queues = {f: d[d.format == f].clip_id.tolist() for f in fmts}
        picked: list[str] = []
        while len(picked) < PER_TONE and any(queues.values()):
            for f in fmts:
                if queues[f] and len(picked) < PER_TONE:
                    picked.append(queues[f].pop(0))
        chosen += picked
    return clips[clips.clip_id.isin(chosen)].sort_values(["skin_tone", "clip_id"])


def accuracy_by(per: pd.DataFrame, by: str, const: float, n_boot: int, seed: int) -> pd.DataFrame:
    rows = []
    for level, d in per.groupby(by):
        for cand in ("V4", "R0"):
            p, y = d[f"{cand}|chrom"].to_numpy(float), d.ref.to_numpy(float)
            ok = np.isfinite(p)
            g = d.group_id.to_numpy()[ok]
            m = paired_metrics(p[ok], y[ok])
            lo, hi = bootstrap_ci(g, p[ok], y[ok], "mae", n_boot, seed)
            rlo, rhi = bootstrap_ci(g, p[ok], y[ok], "pearson_r", n_boot, seed)
            vu, ru = d[f"{cand}|valid_updates"].sum(), d[f"{cand}|ready_updates"].sum()
            rows.append({by: level, "candidate": cand, "eligible": len(d), "clips": int(ok.sum()),
                         "groups": len(set(g)), "clip_coverage_pct": 100 * ok.mean(),
                         "valid_update_pct": 100 * vu / ru if ru else np.nan, "mae": m["mae"], "mae_lo": lo,
                         "mae_hi": hi, "pearson_r": m["pearson_r"], "r_lo": rlo, "r_hi": rhi, "bias": m["bias"],
                         "within5_pct": m["acc_5bpm_pct"], "const_mae_same_clips": float(np.mean(np.abs(const - y[ok]))),
                         "ref_median": float(np.median(y))})
    return pd.DataFrame(rows)


YES = {"yes", "y", "true", "1"}
ANSWERED = YES | {"no", "n", "false", "0", "uncertain", "unsure"}


def score_annotations(form: pd.DataFrame, min_frames: int = 2, min_clips: int = 3) -> dict:
    """D42 marking rule, unchanged: a clip qualifies when ``mark_overlaps_patch_pixels`` is "yes"
    in >= ``min_frames`` of its frames; an exclusion experiment is authorised when >= ``min_clips``
    audited clips qualify. "uncertain" never counts as overlap (it is reported separately). The
    affected patch set is the patches named in qualifying frames, by frequency (annotations
    only, never HR). Raises if any row is unanswered.
    """
    ans = form.mark_overlaps_patch_pixels.fillna("").astype(str).str.strip().str.lower()
    if (~ans.isin(ANSWERED)).any():
        raise ValueError(f"{int((~ans.isin(ANSWERED)).sum())} rows have no valid overlap answer")
    f = form.assign(_yes=ans.isin(YES), _unc=ans.isin({"uncertain", "unsure"}))
    per = f.groupby("clip_id").agg(yes_frames=("_yes", "sum"), uncertain_frames=("_unc", "sum"))
    qual = per[per.yes_frames >= min_frames].index.tolist()
    q = f[f.clip_id.isin(qual) & f._yes]
    patches = pd.Series([x.strip() for v in q.patches_affected.fillna("").astype(str)
                         for x in v.replace(",", ";").split(";") if x.strip()]).value_counts()
    return {"clips_annotated": int(per.shape[0]), "qualifying_clips": qual,
            "experiment_triggered": len(qual) >= min_clips,
            "clips_qualifying_if_uncertain_counted": int(((per.yes_frames + per.uncertain_frames) >= min_frames).sum()),
            "affected_patches_in_qualifying_frames": patches.to_dict(),
            "rule": f"overlap 'yes' in >= {min_frames} of 3 frames in >= {min_clips} clips"}


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Skin-sampling audit (D42).")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/diagnostics/skin_sampling"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--score-annotations", type=Path, default=None,
                   help="filled annotations CSV: apply the D42 rule and write annotation_decision.json next to it")
    a = p.parse_args(argv)
    if a.score_annotations:
        res = score_annotations(pd.read_csv(a.score_annotations, dtype=str))
        (a.score_annotations.parent / "annotation_decision.json").write_text(json.dumps(res, indent=2))
        print(json.dumps(res, indent=2), file=sys.stderr)
        return 0
    t0 = time.time()
    v4 = load_config(V4_CFG)
    cfg = apply_overrides(load_config(Path("configs/deployment/round1_classical.yaml")), [f"roi.ids={ALL_IDS}"])
    clips = pd.DataFrame(_clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train", clips=None,
                                                limit=None)))
    root = DATA_ROOTS["srmc"]
    clips["format"] = [_format(root / v, str(r)) for v, r in zip(clips.video_path, clips.get("rotation_deg", "0"),
                                                                 strict=True)]
    sel = select_sheet_clips(clips)
    out = a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    sheet_dir = out / "visual_LOCAL_ONLY"
    jobs = []
    for c in clips.to_dict("records"):
        fps = float(c["measured_fps"])
        sheet = str(sheet_dir / f"{c['clip_id']}.png") if c["clip_id"] in set(sel.clip_id) else ""
        jobs.append((c, str(root / c["video_path"]), cfg, sheet, int(float(c["duration_s"]) * fps),
                     max(1, round(fps))))
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        res = list(ex.map(audit_clip, jobs))
    frames = pd.DataFrame([r for x in res for r in x["rows"]])
    errors = [{"clip_id": x["clip_id"], "error": x["error"]} for x in res if x["error"]]
    panels = {x["clip_id"]: x["panels"] for x in res}
    # (b) per clip summaries
    meta = clips.set_index("clip_id")[["group_id", "skin_tone", "lighting", "format"]]
    pool = frames.groupby(["clip_id", "frame"]).agg(total=("inside", "sum"), retained=("retained", "sum"),
                                                    dark=("dark_any", "sum"), bright=("bright_any", "sum"),
                                                    clip_inv=("clip_invalid", "any"), v4_valid=("v4_valid", "first"))
    pool["clipped_pct"] = 100 * (1 - pool.retained / pool.total.where(pool.total > 0))
    pool["dark_pct"] = 100 * pool.dark / pool.total.where(pool.total > 0)
    pool["bright_pct"] = 100 * pool.bright / pool.total.where(pool.total > 0)
    clip_sum = pool.groupby("clip_id").agg(sampled_frames=("total", "size"), clipped_pct_median=("clipped_pct", "median"),
                                           dark_pct_median=("dark_pct", "median"), bright_pct_median=("bright_pct", "median"),
                                           clip_invalid_frame_pct=("clip_inv", lambda s: 100 * s.mean()),
                                           v4_valid_frame_pct=("v4_valid", lambda s: 100 * s.mean()))
    ch = frames.groupby("clip_id")[[f"{k}_{c}" for k in ("dark", "bright") for c in CH] + ["inside"]].sum()
    for k in ("dark", "bright"):
        for c in CH:
            clip_sum[f"{k}_{c}_pct"] = 100 * ch[f"{k}_{c}"] / ch["inside"]
    fh = frames[frames.patch.isin(FOREHEAD)].groupby("clip_id").dev_frac.median()
    ck = frames[~frames.patch.isin(FOREHEAD) & frames.patch.str.startswith("patch_")]
    clip_sum["dev_forehead_pct"] = 100 * fh
    clip_sum["dev_other_patches_pct"] = 100 * ck.groupby("clip_id").dev_frac.median()
    sig = pd.DataFrame(list(ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")).map(
        signal_stats, [(str(cache_path(a.cache_root, json.loads((D40_RUN / "run_meta.json").read_text())["frontend_key"],
                                       c)), c, v4) for c in clips.clip_id]))).set_index("clip_id")
    clip_sum = meta.join(clip_sum).join(sig)
    clip_sum["sheet_panels"] = [panels.get(c, 0) if c in set(sel.clip_id) else np.nan for c in clip_sum.index]
    # stop-rule quantities (D42)
    n = len(clip_sum)
    rule = {"clips": n,
            "clips_clipped_ge_5pct": int((clip_sum.clipped_pct_median >= 5).sum()),
            "clips_clip_invalid_ge_2pct_frames": int((clip_sum.clip_invalid_frame_pct >= 2).sum()),
            "threshold_clips_10pct": round(0.1 * n, 1)}
    rule["pixel_rule_test_triggered"] = bool(max(rule["clips_clipped_ge_5pct"],
                                                 rule["clips_clip_invalid_ge_2pct_frames"]) >= 0.1 * n)
    by_patch = frames.groupby("patch").agg(clipped_pct=("retained", lambda s: np.nan), dev_frac_median=("dev_frac", "median"))
    by_patch["clipped_pct"] = 100 * (1 - frames.groupby("patch").retained.sum() / frames.groupby("patch").inside.sum())
    by_patch["clip_invalid_frame_pct"] = 100 * frames.groupby("patch").clip_invalid.mean()
    cols = ["clipped_pct_median", "dark_pct_median", "bright_pct_median", "clip_invalid_frame_pct", "v4_valid_frame_pct",
            *[f"{k}_{c}_pct" for k in ("dark", "bright") for c in CH], "dev_forehead_pct", "dev_other_patches_pct",
            *[f"dc_{c}" for c in CH], *[f"nvar_{c}_pct" for c in CH]]
    by_tone = clip_sum.groupby("skin_tone")[cols].median().T
    by_light = clip_sum.assign(lighting=clip_sum.lighting.fillna("").replace("", "(unrecorded)")).groupby("lighting")[cols].median().T
    tone_groups = clip_sum.groupby("skin_tone").agg(clips=("group_id", "size"), groups=("group_id", "nunique"))
    # (c) descriptive accuracy
    per = pd.read_csv(D40_RUN / "per_clip.csv")
    per = per[per.condition == "baseline"].merge(clips[["clip_id", "skin_tone", "lighting"]], on="clip_id")
    per["lighting"] = per.lighting.fillna("").replace("", "(unrecorded)")
    const = float(json.loads((D40_RUN / "run_meta.json").read_text())["constant_bpm"])
    acc_t = accuracy_by(per, "skin_tone", const, a.n_boot, a.seed)
    acc_l = accuracy_by(per, "lighting", const, a.n_boot, a.seed)
    # annotation form for the visual audit (filled by a team member, blind to errors)
    form = pd.DataFrame([{"clip_id": c, "skin_tone": t, "format": f, "panel": k + 1, "frame_pct": int(100 * FRAC[k]),
                          "mark_visible": "", "mark_type": "", "mark_overlaps_patch_pixels": "", "patches_affected": "",
                          "hair_or_brow_in_patches": "", "exposure_problem": "", "notes": ""}
                         for c, t, f in zip(sel.clip_id, sel.skin_tone, sel.format, strict=True) for k in range(3)])
    frames.to_csv(out / "patch_frames.csv.gz", index=False)
    clip_sum.to_csv(out / "clip_summary.csv")
    by_patch.to_csv(out / "by_patch.csv")
    by_tone.to_csv(out / "by_tone.csv")
    by_light.to_csv(out / "by_lighting.csv")
    acc_t.to_csv(out / "accuracy_by_tone.csv", index=False)
    acc_l.to_csv(out / "accuracy_by_lighting.csv", index=False)
    sel[["clip_id", "skin_tone", "format"]].to_csv(out / "visual_selection.csv", index=False)
    form.to_csv(out / "annotations_template.csv", index=False)
    (out / "run_meta.json").write_text(json.dumps(
        {"stop_rule_pixel": rule, "tone_groups": tone_groups.reset_index().to_dict("records"), "errors": errors,
         "sheets_written": int(sum(1 for c in sel.clip_id if (sheet_dir / f"{c}.png").is_file())),
         "d40_run": str(D40_RUN), "criteria": __doc__, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 250)
    print(json.dumps(rule), file=sys.stderr)
    print(f"errors {len(errors)}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
