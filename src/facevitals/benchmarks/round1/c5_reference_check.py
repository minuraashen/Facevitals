"""D52 feasibility check: can the C5 interference be measured from background pixels,
independently of the facial pulse?

    python -m facevitals.benchmarks.round1.c5_reference_check            # extract (cached) + analyse
    python -m facevitals.benchmarks.round1.c5_reference_check --analyse <run>   # re-analyse saved traces

Diagnostic set and conditions as D41 (orig, skip, c5, c5_nobf). Per decoded frame: facial raw RGB
(F1 ``full_skin``; R0 forehead + cheeks pooled), the actual frame type from ``ffprobe`` matched by
presentation timestamp (<= 5 ms, never by index), and raw RGB of 8 fixed background rectangles,
each rejected for the frame if it intersects any tracked face box expanded by 30 % per side or has
< 500 unclipped pixels (no whole-frame substitute). Per 10 s window (5 s step): window-mean
normalisation, 0.7-3 Hz band-pass (pipeline filter); background = pixel-weighted pool of the
rectangles valid in every frame of the window. Measures: R2 of face ~ background (aligned), R2
with the background of the best frame-type-matched window >= 3 s away (template control), R2 of
face ~ frame-type indicators (descriptive), coefficient stability. Pass rule: D52 (fixed).
Traces hold RGB means only (no images); outputs are local (git-ignored).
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

from facevitals.benchmarks.round1.c5_diagnostic import ENC_ROOT, SRMC_CLIPS, UBFC_CLIPS, _k
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import DATA_ROOTS
from facevitals.datasets.records import read_manifest
from facevitals.roi.extract import mask_stats, pool_stats
from facevitals.runtime import FrontendStage, apply_overrides, load_config
from facevitals.signal.filters import bandpass

CONDS = ["orig", "skip", "c5", "c5_nobf"]
IDS = ["forehead", "left_cheek", "right_cheek", "full_skin"]
BG_FRAC, BG_INSET, FACE_PAD, BG_MIN_PX = 0.15, 0.02, 0.30, 500
WIN_S, STEP_S, MIN_SHIFT_S, TS_TOL_S = 10.0, 5.0, 3.0, 0.005
BAND = (0.7, 3.0)
OUT_ROOT = Path("outputs/diagnostics/c5_reference")


def bg_rects(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """8 rectangles (x0, y0, x1, y1): corners and edge midpoints, inset from the border."""
    rw, rh = round(BG_FRAC * w), round(BG_FRAC * h)
    ix, iy = round(BG_INSET * w), round(BG_INSET * h)
    xs = [ix, (w - rw) // 2, w - ix - rw]
    ys = [iy, (h - rh) // 2, h - iy - rh]
    return [(x, y, x + rw, y + rh) for y in ys for x in xs if not (x == xs[1] and y == ys[1])]


def _overlaps(r: tuple, boxes: list[tuple]) -> bool:
    x0, y0, x1, y1 = r
    for bx, by, bw, bh in boxes:
        px, py = FACE_PAD * bw, FACE_PAD * bh
        if x0 < bx + bw + px and x1 > bx - px and y0 < by + bh + py and y1 > by - py:
            return True
    return False


def frame_types(path: Path) -> tuple[np.ndarray, np.ndarray]:
    out = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                          "frame=pict_type,best_effort_timestamp_time", "-of", "csv=p=0", str(path)],
                         capture_output=True, text=True, check=True).stdout
    t, ty = [], []
    for line in out.splitlines():
        parts = [x.strip() for x in line.split(",") if x.strip()]
        num = [x for x in parts if x not in ("I", "P", "B", "?")]
        typ = [x for x in parts if x in ("I", "P", "B", "?")]
        if num and typ:
            t.append(float(num[0]))
            ty.append(typ[0])
    return np.array(t), np.array(ty)


def extract(job: tuple) -> dict:
    """One clip x condition -> per-frame traces (.npz)."""
    cid, video, cfg, k_skip, out_file = job
    import cv2

    from facevitals.acquisition import VideoFileSource

    cv2.setNumThreads(1)
    stage = None
    try:
        pt, pty = frame_types(Path(video))
        stage = FrontendStage.from_config(cfg)
        ts, face, ftype, bg, bgn, bgv, nface = [], [], [], [], [], [], []
        rects = None
        with VideoFileSource(video) as src:
            for i, f in enumerate(src):
                if i % k_skip:
                    continue
                r, rec = stage.process(f)
                h, w = f.rgb.shape[:2]
                rects = rects or bg_rects(w, h)
                ts.append(f.timestamp_s)
                j = int(np.argmin(np.abs(pt - f.timestamp_s))) if pt.size else -1
                ftype.append(pty[j] if j >= 0 and abs(pt[j] - f.timestamp_s) <= TS_TOL_S else "")
                o = rec.obs
                row = np.full((2, 3), np.nan)
                if o is not None:
                    m, _, _, _, ok = pool_stats(o.mean_rgb[:3], o.spatial_std_rgb[:3], o.valid_pixel_count[:3],
                                                o.visibility[:3], o.valid[:3])
                    if ok:
                        row[0] = m
                    if o.valid[3]:
                        row[1] = o.mean_rgb[3]
                face.append(row)
                boxes = [tuple(t.bbox_xywh) for t in r.tracks]
                nface.append(len(boxes))
                bm, bc, bv = np.full((8, 3), np.nan), np.zeros(8, int), np.zeros(8, bool)
                for q, rc in enumerate(rects):
                    x0, y0, x1, y1 = rc
                    s = mask_stats(f.rgb, np.full((y1 - y0, x1 - x0), 255, np.uint8), x0, y0)
                    bc[q] = s.count
                    if s.count >= BG_MIN_PX and not _overlaps(rc, boxes):
                        bm[q], bv[q] = s.mean, True
                bg.append(bm)
                bgn.append(bc)
                bgv.append(bv)
        Path(out_file).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(out_file).with_suffix(".tmp.npz")
        np.savez_compressed(tmp, t=np.array(ts), face=np.array(face), ftype=np.array(ftype), bg=np.array(bg),
                            bg_count=np.array(bgn), bg_valid=np.array(bgv), n_tracks=np.array(nface))
        tmp.replace(out_file)
        return {"cid": cid, "frames": len(ts), "unmatched_types": int(sum(x == "" for x in ftype)), "error": ""}
    except Exception as e:  # noqa: BLE001 - report and continue; no partial file left
        Path(out_file).unlink(missing_ok=True)
        Path(out_file).with_suffix(".tmp.npz").unlink(missing_ok=True)
        return {"cid": cid, "frames": 0, "unmatched_types": 0, "error": f"{type(e).__name__}: {e}"}
    finally:
        if stage is not None:
            stage.close()


def _norm_bp(x: np.ndarray, fs: float) -> np.ndarray:
    return bandpass(x / x.mean(0) - 1.0, fs, BAND, order=2)


def _r2(y: np.ndarray, X: np.ndarray) -> tuple[float, np.ndarray]:
    if X.shape[1] == 0 or not np.var(y) > 0:
        return np.nan, np.full(X.shape[1], np.nan)
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    return 1.0 - float(np.sum((y - X @ beta) ** 2) / np.sum((y - y.mean()) ** 2)), beta


def _pooled_bg(bg: np.ndarray, cnt: np.ndarray, valid: np.ndarray, sl: slice) -> np.ndarray | None:
    keep = valid[sl].all(0)
    if not keep.any():
        return None
    w = cnt[sl][:, keep].astype(float)
    return (bg[sl][:, keep, :] * w[:, :, None]).sum(1) / w.sum(1)[:, None]


def analyse_trace(npz: Path) -> list[dict]:
    d = np.load(npz)
    t, face, ft, bg, cnt, valid = d["t"], d["face"], d["ftype"], d["bg"], d["bg_count"], d["bg_valid"]
    n = t.size
    if n < 20:
        return []
    fs = (n - 1) / (t[-1] - t[0])
    L, step, min_shift = round(WIN_S * fs), round(STEP_S * fs), round(MIN_SHIFT_S * fs)
    rows = []
    for i0 in range(0, n - L + 1, step):
        sl = slice(i0, i0 + L)
        row = {"start_s": float(t[i0] - t[0]), "fs": fs, "frames": L,
               "types_matched": bool(np.all(ft[sl] != "")),
               "bg_regions": int(valid[sl].all(0).sum())}
        b = _pooled_bg(bg, cnt, valid, sl)
        if b is None:
            rows.append(row | {"bg_usable": False})
            continue
        X = _norm_bp(b, fs)
        # template control: best frame-type-matched window >= MIN_SHIFT away with usable background
        best, best_m = None, -1.0
        for j0 in range(n - L + 1):
            if abs(j0 - i0) < min_shift:
                continue
            m = float(np.mean(ft[j0:j0 + L] == ft[sl]))
            if m > best_m and _pooled_bg(bg, cnt, valid, slice(j0, j0 + L)) is not None:
                best, best_m = j0, m
        Xs = None if best is None else _norm_bp(_pooled_bg(bg, cnt, valid, slice(best, best + L)), fs)
        types = [c for c in ("P", "B") if np.any(ft[sl] == c)]
        D = np.stack([(ft[sl] == c).astype(float) for c in types], 1) if types else np.zeros((L, 0))
        D = _norm_bp(D + 1.0, fs) if types else D  # +1: same normalisation path; indicators band-passed
        row |= {"bg_usable": True, "shift_offset_s": None if best is None else float(t[best] - t[i0]),
                "shift_type_match": best_m if best is not None else np.nan}
        for tr, k in (("R0", 0), ("F1", 1)):
            fsl = face[sl, k, :]
            if not np.all(np.isfinite(fsl)):
                row[f"{tr}_face_ok"] = False
                continue
            row[f"{tr}_face_ok"] = True
            Y = _norm_bp(fsl, fs)
            for c, ch in enumerate("RGB"):
                r2, beta = _r2(Y[:, c], X)
                row[f"{tr}_{ch}_r2"] = r2
                row[f"{tr}_{ch}_beta"] = json.dumps(beta.round(6).tolist())
                row[f"{tr}_{ch}_r2_shift"] = _r2(Y[:, c], Xs)[0] if Xs is not None else np.nan
                row[f"{tr}_{ch}_r2_ftype"] = _r2(Y[:, c], D)[0] if D.shape[1] else np.nan
        rows.append(row)
    return rows


def _stability(betas: list[str]) -> float:
    B = np.array([json.loads(b) for b in betas if isinstance(b, str)])
    if len(B) < 2:
        return np.nan
    med = np.median(B, 0)
    nm = np.linalg.norm(med)
    if not nm > 0:
        return np.nan
    cos = B @ med / (np.linalg.norm(B, axis=1) * nm + 1e-30)
    return float(np.median(cos))


def summarise(win: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    rows = []
    for (cid, cond), g in win.groupby(["clip", "condition"]):
        r = {"clip": cid, "condition": cond, "windows": len(g), "bg_usable_pct": 100 * g.bg_usable.mean(),
             "types_matched_pct": 100 * g.types_matched.mean(),
             "shift_type_match_median": float(g.shift_type_match.median()) if "shift_type_match" in g else np.nan}
        u = g[g.bg_usable]
        for tr in ("R0", "F1"):
            uu = u[u.get(f"{tr}_face_ok", pd.Series(False, index=u.index)).fillna(False).astype(bool)]
            for ch in "RGB":
                col = f"{tr}_{ch}_r2"
                if col not in uu or uu.empty:
                    continue
                r[f"{tr}_{ch}_r2"] = float(uu[col].median())
                r[f"{tr}_{ch}_r2_shift"] = float(uu[f"{col}_shift"].median())
                r[f"{tr}_{ch}_gain"] = float((uu[col] - uu[f"{col}_shift"]).median())
                r[f"{tr}_{ch}_r2_ftype"] = float(uu[f"{col}_ftype"].median())
                r[f"{tr}_{ch}_stability"] = _stability(list(uu[f"{tr}_{ch}_beta"]))
        rows.append(r)
    s = pd.DataFrame(rows)
    c5, orig = s[s.condition == "c5"], s[s.condition == "orig"]
    crit = {"n_clips_c5": len(c5),
            "P0_bg_usable_clips": int((c5.bg_usable_pct >= 90).sum())}
    crit["P0"] = crit["P0_bg_usable_clips"] >= 12
    ok = True
    for ch in "RB":
        r2, gain, st = c5[f"F1_{ch}_r2"], c5[f"F1_{ch}_gain"], c5[f"F1_{ch}_stability"]
        o = orig[f"F1_{ch}_r2"]
        p1 = bool(r2.median() >= 0.30 and (r2 >= 0.20).sum() >= 10)
        p2 = bool(gain.median() >= 0.10 and (gain > 0).sum() >= 10)
        p3 = bool(st.median() >= 0.8)
        p4 = bool(o.median() <= 0.10)
        crit[ch] = {"P1_median_r2": float(r2.median()), "P1_clips_ge_0.20": int((r2 >= 0.20).sum()), "P1": p1,
                    "P2_median_gain": float(gain.median()), "P2_clips_gain_pos": int((gain > 0).sum()), "P2": p2,
                    "P3_median_stability": float(st.median()), "P3": p3,
                    "P4_orig_median_r2": float(o.median()), "P4": p4}
        ok &= p1 and p2 and p3 and p4
    crit["pass"] = bool(crit["P0"] and ok)
    return s, crit


def _analyse_job(p: str) -> list[dict]:
    name = Path(p).stem
    cond, ds, clip = name.split("__")
    return [r | {"condition": cond, "dataset": ds, "clip": clip} for r in analyse_trace(Path(p))]


def analyse(run: Path, workers: int) -> int:
    files = sorted(str(p) for p in (run / "traces").glob("*.npz"))
    with ProcessPoolExecutor(workers) as ex:
        win = pd.DataFrame([r for rows in ex.map(_analyse_job, files) for r in rows])
    win.to_csv(run / "windows.csv", index=False)
    s, crit = summarise(win)
    s.to_csv(run / "clip_summary.csv", index=False)
    (run / "decision.json").write_text(json.dumps(crit | {"criteria": "D52"}, indent=2, default=str))
    pd.set_option("display.width", 250)
    cols = ["clip", "condition", "bg_usable_pct", "types_matched_pct", "shift_type_match_median"] + \
        [f"F1_{ch}_{m}" for ch in "RB" for m in ("r2", "r2_shift", "gain", "r2_ftype", "stability")]
    for cond in CONDS:
        print(f"--- {cond}", file=sys.stderr)
        print(s[s.condition == cond][[c for c in cols if c in s]].round(2).to_string(index=False), file=sys.stderr)
    print(json.dumps(crit, indent=2, default=str), file=sys.stderr)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="D52 background-reference feasibility check.")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--analyse", type=Path, default=None)
    a = p.parse_args(argv)
    if a.analyse is not None:
        return analyse(a.analyse, a.workers)
    t0 = time.time()
    cfg = apply_overrides(load_config(Path("configs/deployment/round1_classical.yaml")), [f"roi.ids={IDS}"])
    srmc = {c["clip_id"]: c for c in _clips(SimpleNamespace(splits=a.splits, manifest=a.manifest, split="train",
                                                              clips=None, limit=None))}
    ubfc = {r["clip_id"]: r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc"}
    clips = [("srmc", srmc[c], DATA_ROOTS["srmc"]) for c in SRMC_CLIPS] + \
            [("ubfc", ubfc[c], DATA_ROOTS["ubfc"]) for c in UBFC_CLIPS]
    run = OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    jobs = []
    for ds, c, root in clips:
        for cond in CONDS:
            video = root / c["video_path"] if cond in ("orig", "skip") else ENC_ROOT / cond / ds / f"{c['clip_id']}.mp4"
            if not Path(video).is_file():
                raise SystemExit(f"missing input {video}")
            k = _k(float(c["measured_fps"])) if cond == "skip" else 1
            jobs.append((f"{cond}__{ds}__{c['clip_id']}", str(video), cfg, k,
                         str(run / "traces" / f"{cond}__{ds}__{c['clip_id']}.npz")))
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        fe = pd.DataFrame(list(ex.map(extract, jobs)))
    run.mkdir(parents=True, exist_ok=True)
    fe.to_csv(run / "extract.csv", index=False)
    (run / "run_meta.json").write_text(json.dumps(
        {"experiment": "P2-3 step 1 (D52)", "clips": {"srmc": SRMC_CLIPS, "ubfc": UBFC_CLIPS}, "conditions": CONDS,
         "background": {"rect_frac": BG_FRAC, "inset": BG_INSET, "face_pad": FACE_PAD, "min_px": BG_MIN_PX},
         "window_s": WIN_S, "step_s": STEP_S, "band_hz": BAND, "errors": fe[fe.error != ""].to_dict("records"),
         "criteria": __doc__, "extract_elapsed_s": round(time.time() - t0, 1)}, indent=2))
    print(fe.to_string(index=False), file=sys.stderr)
    return analyse(run, a.workers)


if __name__ == "__main__":
    raise SystemExit(main())
