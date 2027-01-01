"""MCD-rPPG pilot (D94): is the pulse still measurable in these compressed videos with HR v3, unchanged?

    python -m facevitals.benchmarks.mcd_pilot extract --view FullHDwebcam --workers 4   # front view (main)
    python -m facevitals.benchmarks.mcd_pilot extract --view USBVideo --workers 4       # left side view
    python -m facevitals.benchmarks.mcd_pilot extract-chrom --workers 6                 # face pass of R0 / F1 (D95)
    python -m facevitals.benchmarks.mcd_pilot score

Frame times come from the dataset's ``meta`` files: the frame rate in the video header is wrong for some clips
(24 instead of 30 fps). Reference: HR from the finger PPG over the same seconds. Prints and saves numbers only.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path
from zlib import crc32

import numpy as np

from facevitals.benchmarks.public_compare import (
    LAYOUT,
    chrom_updates,
    constant_logo,
    shuffled_label_test,
    subset,
)
from facevitals.benchmarks.round1.hr_diagnostic import _ppg_hr
from facevitals.evaluation.hr_metrics import bootstrap_ci, bootstrap_diff_ci, paired_metrics
from facevitals.methods.f1_plus.core import estimate_f1_plus
from facevitals.runtime.roi_cache import load_records

ROOT = Path("datasets/raw/MCD_rPPG")
OUT = Path("outputs/benchmarks/mcd_pilot")
VIEWS = {"FullHDwebcam": "front", "USBVideo": "left"}
SEGMENT_S = 30.0  # what the app records (D92)
METHODS = ("v3", "R0", "F1", "F1+")  # HR v3, R0-CHROM (forehead + cheeks), F1-CHROM (full skin), F1+ (D96)
KEYS = ("t", "rgb", "cnt", "motion", "box", "face_ok", "enhanced")


def stamps(path: Path) -> tuple[np.ndarray, np.ndarray]:
    """(first column, seconds since epoch) of a ``value  date time`` file.

    A finger-pulse file (``.PW``) is read only up to its first damaged line: in the one damaged file known, old data follow
    it and time jumps back (D114). In a file of frame times every line must be right.
    """
    values, times = [], []
    for row in (line.split() for line in path.read_text().splitlines() if line.strip()):
        try:
            value, time_s = float(row[0]), datetime.fromisoformat(f"{row[1]} {row[2]}").timestamp()
        except (ValueError, IndexError):
            if path.suffix != ".PW":
                raise
            break
        values.append(value)
        times.append(time_s)
    return np.array(values), np.array(times)


def extract_job(name: str) -> dict:
    import cv2

    from facevitals.methods.hr_v3.extract import _Branch
    from facevitals.methods.hr_v3.pipeline import load_config

    cv2.setNumThreads(1)
    t0 = time.time()
    _, ft = stamps(ROOT / f"meta/{name}.txt")
    cap = cv2.VideoCapture(str(ROOT / f"video/{name}.avi"))
    fps = cap.get(cv2.CAP_PROP_FPS)
    b, n, last = _Branch(name, "base", load_config(), crc32(name.encode())), 0, -1.0
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if n < len(ft):
            t = max(float(ft[n] - ft[0]), last + 1e-3)
            b.push(t, frame)
            last = t
        n += 1
    cap.release()
    a = b.finish({}, 0.0).arrays()
    np.savez_compressed(OUT / f"traces/{name}.npz", epoch=ft[0], **{k: a[k] for k in KEYS})
    return {"clip": name, "frames_video": n, "frames_meta": len(ft), "header_fps": round(fps, 2),
            "face_pct": round(100 * float(np.isfinite(a["rgb"][:, 0]).all(axis=1).mean()), 1),
            "s": round(time.time() - t0, 1)}


def extract_chrom_job(name: str) -> dict:
    """Face pass of R0 / F1, as in the UBFC comparison (D89), but with the recorded frame times."""
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.contracts import RoiId
    from facevitals.runtime import apply_overrides, load_config
    from facevitals.runtime.pipeline import FrontendStage
    from facevitals.runtime.roi_cache import save_records

    cv2.setNumThreads(1)
    t0 = time.time()
    ids = ["forehead", "left_cheek", "right_cheek", "full_skin"]
    stage = FrontendStage.from_config(apply_overrides(load_config(), [f"roi.ids={ids}"]))
    _, ft = stamps(ROOT / f"meta/{name}.txt")
    records, last = [], -1.0
    try:
        with VideoFileSource(ROOT / f"video/{name}.avi") as src:
            for i, f in enumerate(src):
                if i >= len(ft):
                    break
                last = max(float(ft[i] - ft[0]), last + 1e-3)
                records.append(stage.process(replace(f, timestamp_s=last))[1])
    finally:
        stage.close()
    save_records(OUT / f"chrom/{name}.npz", records, tuple(RoiId(x) for x in ids), {"clip_id": name})
    return {"clip": name, "frames": len(records), "face_pct": round(100 * np.mean([r.obs is not None for r in records]), 1),
            "s": round(time.time() - t0, 1)}


def shaken(rgb: np.ndarray, t: float, rng_seed: int) -> np.ndarray:
    """Simulated hand-held phone (D97): the picture shakes at a pulse-like rate, drifts and tilts a little under
    uneven, slightly coloured light that stays fixed to the camera. A simulation, not a real phone recording."""
    import cv2

    r = np.random.default_rng(rng_seed)
    f, a, b, c = r.uniform(1.0, 2.5), *r.uniform(0, 2 * np.pi, 3)
    h, w = rgb.shape[:2]
    k = w / 640
    dx = k * (6 * np.sin(2 * np.pi * f * t + a) + 8 * np.sin(2 * np.pi * 0.25 * t + b))
    dy = k * (4 * np.sin(2 * np.pi * f * t + c) + 6 * np.sin(2 * np.pi * 0.31 * t + a))
    m = cv2.getRotationMatrix2D((w / 2, h / 2), 0.7 * np.sin(2 * np.pi * f * t + b), 1.0)
    m[:, 2] += (dx, dy)
    x = cv2.warpAffine(rgb, m, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE).astype(np.float32)
    gx, gy = np.linspace(-1, 1, w, dtype=np.float32)[None, :, None], np.linspace(-1, 1, h, dtype=np.float32)[:, None, None]
    x *= (1 + gx * np.array([0.05, 0, -0.05], np.float32)) * (1 + 0.1 * gy)
    return np.ascontiguousarray(np.clip(x + 0.5, 0, 255).astype(np.uint8))


def extract_move_job(name: str, shake: bool = False) -> dict:
    """F1 face pass plus the movement measurements; ``shake``: seconds 30-60 of the clip, shaken."""
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.contracts import RoiId
    from facevitals.methods.f1_plus.core import f1_config
    from facevitals.methods.f1_plus.movement import movement_features
    from facevitals.runtime.pipeline import FrontendStage
    from facevitals.runtime.roi_cache import save_records

    cv2.setNumThreads(1)
    t0 = time.time()
    stage = FrontendStage.from_config(f1_config())
    _, ft = stamps(ROOT / f"meta/{name}.txt")
    records, move, last = [], [], -1.0
    try:
        with VideoFileSource(ROOT / f"video/{name}.avi") as src:
            for i, f in enumerate(src):
                if i >= len(ft):
                    break
                last = max(float(ft[i] - ft[0]), last + 1e-3)
                if shake and not 30 <= last < 60:
                    if last >= 60:
                        break
                    continue
                rgb = shaken(np.asarray(f.rgb), last, crc32(name.encode())) if shake else f.rgb
                f = replace(f, timestamp_s=last, rgb=rgb)
                r, rec = stage.process(f)
                records.append(rec)
                move.append(movement_features(np.asarray(f.rgb), None if r.target is None else r.target.landmarks_xy))
    finally:
        stage.close()
    sub = "shake" if shake else "move"
    save_records(OUT / f"{sub}/{name}.npz", records, (RoiId.FULL_SKIN,), {"clip_id": name})
    np.save(OUT / f"{sub}/{name}.move.npy", np.array(move))
    return {"clip": name, "frames": len(records), "face_pct": round(100 * np.mean([r.obs is not None for r in records]), 1),
            "s": round(time.time() - t0, 1)}


def ubfc_clips() -> dict[str, dict]:
    from facevitals.datasets.records import read_manifest

    return {r["clip_id"]: r for r in read_manifest(Path("datasets/manifests/manifest.csv"))
            if r["dataset"] == "ubfc" and r["included"] == "True"}


def extract_ubfc_job(name: str) -> dict:
    """F1 face pass and movement measurements on one UBFC clip (second check of D97)."""
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.benchmarks.round1.hr_diagnostic import DATA_ROOTS
    from facevitals.contracts import RoiId
    from facevitals.methods.f1_plus.core import f1_config
    from facevitals.methods.f1_plus.movement import movement_features
    from facevitals.runtime.pipeline import FrontendStage
    from facevitals.runtime.roi_cache import save_records

    cv2.setNumThreads(1)
    t0, stage, records, move = time.time(), FrontendStage.from_config(f1_config()), [], []
    try:
        with VideoFileSource(DATA_ROOTS["ubfc"] / ubfc_clips()[name]["video_path"]) as src:
            for f in src:
                r, rec = stage.process(f)
                records.append(rec)
                move.append(movement_features(np.asarray(f.rgb), None if r.target is None else r.target.landmarks_xy))
    finally:
        stage.close()
    save_records(OUT / f"ubfc/{name}.npz", records, (RoiId.FULL_SKIN,), {"clip_id": name})
    np.save(OUT / f"ubfc/{name}.move.npy", np.array(move))
    return {"clip": name, "frames": len(records), "s": round(time.time() - t0, 1)}


def score_ubfc_job(name: str) -> dict:
    clip = ubfc_clips()[name]
    records = load_records(OUT / f"ubfc/{name}.npz")[0]
    v0, v1 = estimate_f1_plus(records), estimate_f1_plus(records, move=np.load(OUT / f"ubfc/{name}.move.npy"))
    up = chrom_updates(records, LAYOUT["F1"])
    return {"pid": clip["group_id"], "clip": name, "cond": "ubfc", "ref": float(clip["hr_bpm"]),
            "F1": float(np.median([h for _, h in up])) if up else float("nan"),
            "v1.0": float("nan") if v0.hr is None else v0.hr, "v1.1": float("nan") if v1.hr is None else v1.hr,
            "reason": v1.reason, "cleaned": v1.cleaned, "skipped": v1.skipped, "windows": len(v1.t)}


def extract_shake_job(name: str) -> dict:
    return extract_move_job(name, shake=True)


def chrom_median(records: list, a: float, b: float, method: str) -> float:
    """Median of the method's 1 s updates when it starts fresh at ``a`` and stops at ``b``, as for UBFC."""
    ids = LAYOUT[method]
    up = chrom_updates(subset([r for r in records if a <= r.timestamp_s < b + 1e-6], ids), ids)
    return float(np.median([h for _, h in up])) if up else float("nan")


def f1_plus_hr(records: list, a: float, b: float) -> float:
    hr = estimate_f1_plus(subset([r for r in records if a <= r.timestamp_s < b + 1e-6], LAYOUT["F1"])).hr
    return float("nan") if hr is None else hr


def ppg_ref(t: np.ndarray, x: np.ndarray, a: float, b: float) -> tuple[float, float]:
    """(spectral HR, pulse-count HR) of the finger PPG in [a, b]; their agreement checks the reference itself."""
    from scipy.signal import butter, find_peaks, sosfiltfilt

    spec = float(np.nanmedian([_ppg_hr(t, x, s, s + 10) for s in np.arange(a, b - 10 + 1e-6, 1.0)]))
    k = (t >= a) & (t <= b)
    y = x[k] - x[k].mean()
    fs = (k.sum() - 1) / (t[k][-1] - t[k][0])
    y = sosfiltfilt(butter(2, [0.6, 5], "band", fs=fs, output="sos"), y)
    p, _ = find_peaks(y, distance=int(0.33 * fs), prominence=0.5 * y.std())
    return spec, float(60 * fs / np.median(np.diff(p))) if len(p) > 3 else float("nan")


def score_job(name: str) -> list[dict]:
    from facevitals.methods.hr_v3.hr import estimate
    from facevitals.methods.hr_v3.pipeline import load_config

    cfg = load_config().back
    z = np.load(OUT / f"traces/{name}.npz")
    pid, cam, step = name.split("_")
    x, pt = stamps(ROOT / f"ppg/{pid}_{step}.PW")
    pt = pt - float(z["epoch"])
    rows = []
    t = z["t"]
    chrom = OUT / f"chrom/{name}.npz"
    records = load_records(chrom)[0] if chrom.exists() else None
    spans = [("whole", t[0], t[-1])] + [("30s", s, s + SEGMENT_S) for s in np.arange(0, t[-1] - SEGMENT_S + 0.5, SEGMENT_S)]
    for kind, a, b in spans:
        k = (t >= a) & (t < b + 1e-6)
        try:
            res = estimate({key: z[key][k] for key in KEYS} | {"t": t[k] - t[k][0], "meta": {}}, cfg)
        except Exception:  # noqa: BLE001 - counted as no result
            res = None
        ref, ref2 = ppg_ref(pt, x, max(a, pt[0]), min(b, pt[-1]))
        rows.append({"pid": pid, "view": VIEWS[cam], "step": step, "kind": kind, "start": float(a), "ref": ref,
                     "ref_peaks": ref2, "v3": float(res.clip_hr_raw) if res is not None else float("nan"),
                     **{m: chrom_median(records, a, b, m) if records else float("nan") for m in LAYOUT},
                     "F1+": f1_plus_hr(records, a, b) if records else float("nan")})
    return rows


def score_move_job(name: str) -> list[dict]:
    """F1+ v1.0 and v1.1 on the 30 s segments (normal) and on seconds 30-60 with simulated hand shake (D97)."""
    pid, _, step = name.split("_")
    x, pt = stamps(ROOT / f"ppg/{pid}_{step}.PW")
    pt = pt - stamps(ROOT / f"meta/{name}.txt")[1][0]
    rows = []
    for cond in ("move", "shake"):
        records = load_records(OUT / f"{cond}/{name}.npz")[0]
        move = np.load(OUT / f"{cond}/{name}.move.npy")
        t = np.array([r.timestamp_s for r in records])
        for a in [30.0] if cond == "shake" else np.arange(0, t[-1] - SEGMENT_S + 0.5, SEGMENT_S):
            k = np.flatnonzero((t >= a) & (t < a + SEGMENT_S + 1e-6))
            rec = [records[i] for i in k]
            v0, v1 = estimate_f1_plus(rec), estimate_f1_plus(rec, move=move[k])
            rows.append({"pid": pid, "step": step, "cond": "normal" if cond == "move" else "shake", "start": float(a),
                         "ref": ppg_ref(pt, x, max(a, pt[0]), min(a + SEGMENT_S, pt[-1]))[0],
                         "v1.0": float("nan") if v0.hr is None else v0.hr, "v1.1": float("nan") if v1.hr is None else v1.hr,
                         "reason": v1.reason, "cleaned": v1.cleaned, "skipped": v1.skipped, "windows": len(v1.t)})
    return rows


def summary(d: list[dict], method: str) -> dict:
    ok = [r for r in d if np.isfinite(r[method]) and np.isfinite(r["ref"])]
    pid = np.array([r["pid"] for r in ok])
    p, ref = (np.array([r[k] for r in ok]) for k in (method, "ref"))
    const, m = constant_logo(ref, pid), paired_metrics(p, ref)
    return {"n": len(d), "with_result": len(ok), "people": len(set(pid)), "mae": m["mae"],
            "mae_ci": bootstrap_ci(pid, p, ref, "mae"), "rmse": m["rmse"], "r": float(np.corrcoef(p, ref)[0, 1]),
            "bias": float(np.mean(p - ref)), "median_abs_error": float(np.median(np.abs(p - ref))),
            "within5_pct": 100 * float(np.mean(np.abs(p - ref) <= 5)), "within10_pct": 100 * float(np.mean(np.abs(p - ref) <= 10)),
            "constant_mae": float(np.abs(const - ref).mean()),
            "mae_minus_constant": bootstrap_diff_ci(pid, p, const, ref, "mae")}


def compare(d: list[dict], a: str, b: str) -> dict:
    """MAE(a) - MAE(b) on the segments where both gave a value, 95 % CI by person."""
    ok = [r for r in d if np.isfinite([r[a], r[b], r["ref"]]).all()]
    pid = [r["pid"] for r in ok]
    x, y, ref = (np.array([r[k] for r in ok]) for k in (a, b, "ref"))
    bad = np.abs(x - ref) > 10, np.abs(y - ref) > 10
    return {"n": len(ok), "mae": [float(np.abs(v - ref).mean()) for v in (x, y)], "diff": bootstrap_diff_ci(pid, x, y, ref, "mae"),
            "wrong_by_10": {"both": int((bad[0] & bad[1]).sum()), a: int((bad[0] & ~bad[1]).sum()), b: int((bad[1] & ~bad[0]).sum())}}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("extract", "extract-chrom", "extract-move", "extract-shake", "extract-ubfc", "score", "score-move", "score-ubfc"))
    ap.add_argument("--view", choices=tuple(VIEWS), default="FullHDwebcam")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    for sub in ("traces", "chrom", "move", "shake", "ubfc"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    pids = json.loads((ROOT / "pilot20.json").read_text())["patient_ids"]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        if a.stage == "score-ubfc":
            rows = list(pool.map(score_ubfc_job, sorted(p.stem for p in (OUT / "ubfc").glob("*.npz"))))
            (OUT / "rows_ubfc.json").write_text(json.dumps(rows))
            print(json.dumps({m: summary(rows, m) for m in ("F1", "v1.0", "v1.1")}
                             | {"v1.1 - v1.0": compare(rows, "v1.1", "v1.0"), "v1.0 - F1": compare(rows, "v1.0", "F1")}))
            return 0
        if a.stage == "score-move":
            names = sorted(p.stem for p in (OUT / "move").glob("*.npz") if (OUT / f"shake/{p.name}").exists())
            rows = [r for rs in pool.map(score_move_job, names) for r in rs]
            (OUT / "rows_move.json").write_text(json.dumps(rows))
            for cond in ("normal", "shake"):
                d = [r for r in rows if r["cond"] == cond]
                print(cond, json.dumps({m: summary(d, m) for m in ("v1.0", "v1.1")} | {"v1.1 - v1.0": compare(d, "v1.1", "v1.0")}))
            return 0
        if a.stage != "score":
            job, sub = {"extract": (extract_job, "traces"), "extract-chrom": (extract_chrom_job, "chrom"),
                        "extract-move": (extract_move_job, "move"), "extract-shake": (extract_shake_job, "shake"),
                        "extract-ubfc": (extract_ubfc_job, "ubfc")}[a.stage]
            names = [f"{i}_{a.view}_{s}" for i in pids for s in ("before", "after")]
            if a.stage == "extract-ubfc":
                names = sorted(ubfc_clips())
            names = [n for n in names if not (OUT / f"{sub}/{n}.npz").exists()]
            jobs = {pool.submit(job, n): n for n in names}
            with (OUT / f"extract_{sub}_{a.view}.jsonl").open("a") as fh:
                for j in as_completed(jobs):
                    r = {"clip": jobs[j], "error": repr(j.exception())} if j.exception() else j.result()
                    print(json.dumps(r), file=fh, flush=True)
                    print(r, flush=True)
            return 0
        names = sorted(p.stem for p in (OUT / "traces").glob("*.npz"))
        rows = [r for rs in pool.map(score_job, names) for r in rs]
    out = {"clips": len(names), "ref_check_disagree_gt5": sum(abs(r["ref"] - r["ref_peaks"]) > 5 for r in rows if r["kind"] == "30s")}
    for view in VIEWS.values():
        for kind in ("30s", "whole"):
            v = [r for r in rows if r["view"] == view and r["kind"] == kind]
            for m in METHODS:
                if not any(np.isfinite(r[m]) for r in v):
                    continue
                for step in ("all", "before", "after"):
                    out[f"{m}/{view}/{kind}/{step}"] = summary([r for r in v if step in ("all", r["step"])], m)
                if kind == "whole":
                    for step in ("before", "after"):
                        d = [r for r in v if r["step"] == step and np.isfinite(r[m])]
                        out[f"{m}/{view}/shuffled/{step}"] = shuffled_label_test(*(np.array([r[k] for r in d]) for k in (m, "ref")))
            for x, y in (("v3", "R0"), ("v3", "F1"), ("R0", "F1"), ("F1+", "F1"), ("F1+", "v3")):
                if any(np.isfinite([r[x], r[y]]).all() for r in v):
                    out[f"{x} - {y}/{view}/{kind}"] = compare(v, x, y)
    (OUT / "rows.json").write_text(json.dumps(rows))
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
