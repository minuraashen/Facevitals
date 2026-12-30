"""First HR baseline on SRMC (train split by default): GREEN / POS / CHROM, scored per clip (D23).

Stage 1 (slow, parallel): each clip -> ``FrontendStage`` -> per-frame ``FrameRecord``s, cached as
numbers only under ``outputs/roi_cache/<frontend key>/`` (reused when present).
Stage 2 (fast): cached records -> ``SignalStage`` (buffer + HR every 1 s) -> per-clip HR = median of
the valid outputs -> metrics against the clip's PR reading (MAE, RMSE, Pearson r, Bland-Altman,
% within 5 bpm, coverage), per method, overall and by task / lighting / skin tone, at clip and
subject level. Reference values are used for scoring only.

    python -m facevitals.benchmarks.round1.hr_baseline                 # all train clips, 5 workers
    python -m facevitals.benchmarks.round1.hr_baseline --limit 4       # quick check

Outputs (``outputs/benchmarks/hr_baseline/<run>/``): ``per_clip.csv``, ``updates.csv``,
``metrics.csv``, ``frontend.csv`` (frames, ms per frame), ``run_meta.json``. IDs only; no images.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from datetime import datetime
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from facevitals.benchmarks.round1.face_detection import _git_state, _sha256
from facevitals.contracts import RoiId, Validity
from facevitals.datasets.records import read_manifest
from facevitals.datasets.splits import read_splits
from facevitals.evaluation import clip_estimate, paired_metrics, subject_level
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

TOL_BPM = 5.0


def _clips(a) -> list[dict]:
    _, assignment = read_splits(a.splits)
    rows = [r for r in read_manifest(a.manifest) if r["dataset"] == "srmc" and r["included"] == "True"
            and assignment.get(r["group_id"]) == a.split]
    if a.clips:
        rows = [r for r in rows if r["clip_id"] in set(a.clips)]
    rows.sort(key=lambda r: r["clip_id"])
    return rows[: a.limit] if a.limit else rows


def _frontend_clip(job: tuple) -> dict:
    """Worker: run the frontend on one clip and cache its records. Never raises."""
    clip_id, video, cfg, cache_file = job
    import cv2

    from facevitals.acquisition import VideoFileSource

    cv2.setNumThreads(1)
    t0 = time.perf_counter()
    stage = None
    try:
        stage = FrontendStage.from_config(cfg)
        records, ms = [], []
        with VideoFileSource(video) as src:
            for f in src:
                t1 = time.perf_counter()
                records.append(stage.process(f)[1])
                ms.append((time.perf_counter() - t1) * 1e3)
        roi_ids = tuple(RoiId(r) for r in cfg["roi"]["ids"])
        save_records(cache_file, records, roi_ids, {"clip_id": clip_id})
        return {"clip_id": clip_id, "frames": len(records), "ms_median": float(np.median(ms)) if ms else np.nan,
                "seconds": round(time.perf_counter() - t0, 1), "error": ""}
    except Exception as e:  # noqa: BLE001 - report the failure and continue with the other clips
        return {"clip_id": clip_id, "frames": 0, "ms_median": np.nan,
                "seconds": round(time.perf_counter() - t0, 1), "error": f"{type(e).__name__}: {e}"}
    finally:
        if stage is not None:
            stage.close()


def run_frontend(a, cfg, clips, key) -> list[dict]:
    todo = [(c["clip_id"], str(a.data_root / c["video_path"]), cfg, str(cache_path(a.cache_root, key, c["clip_id"])))
            for c in clips if not cache_path(a.cache_root, key, c["clip_id"]).is_file()]
    print(f"frontend: {len(clips) - len(todo)} cached, {len(todo)} to run with {a.workers} workers", file=sys.stderr)
    out = []
    if not todo:
        return out
    if a.workers <= 1:
        for i, job in enumerate(todo, 1):
            out.append(_frontend_clip(job))
            print(f"[frontend {i}/{len(todo)}] {job[0]} {out[-1]['error'] or 'ok'}", file=sys.stderr)
        return out
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as ex:
        futs = [ex.submit(_frontend_clip, job) for job in todo]
        for i, fut in enumerate(as_completed(futs), 1):
            r = fut.result()
            out.append(r)
            print(f"[frontend {i}/{len(todo)}] {r['clip_id']} {r['error'] or 'ok'} ({r['seconds']} s)", file=sys.stderr)
    return out


def _metric_rows(method: str, level: str, group: str, pred, ref) -> dict:
    return {"method": method, "level": level, "group": group, **paired_metrics(pred, ref, TOL_BPM)}


def _score_one(job: tuple) -> tuple[dict, list[dict]] | None:
    """Replay one clip's cached records through ``SignalStage`` -> (per-clip row, per-update rows)."""
    cache_root, cfg, c, key = job
    f = cache_path(cache_root, key, c["clip_id"])
    if not f.is_file():
        return None
    methods = list(cfg["rppg"]["methods"])
    records, _ = load_records(f)
    t_start = records[0].timestamp_s if records else 0.0
    stage = SignalStage.from_config(cfg)
    values = {m: [] for m in methods}
    first_ok = {m: float("nan") for m in methods}
    ready, upd_rows = 0, []
    for u in stage.replay(records):
        ready += u.buffer_state == "ready"
        for m in methods:
            res = u.results[m]
            values[m].append(res.value)
            if res.value is not None and np.isnan(first_ok[m]):
                first_ok[m] = u.output_timestamp_s - t_start
            row = {"clip_id": c["clip_id"], "t_s": round(u.output_timestamp_s, 3), "method": m,
                   "validity": res.validity.value, "hr_bpm": res.value, "buffer": u.buffer_state,
                   "fps": round(u.effective_fps, 3), "dropped": u.dropped_frames}
            for r in u.per_roi.get(m, ()):
                row |= {f"{r.roi}_bpm": r.bpm, f"{r.roi}_snr_db": r.snr_db, f"{r.roi}_filled": r.filled_frac,
                        f"{r.roi}_reason": r.reason or "", f"{r.roi}_snr_fund_db": r.snr_fund_db,
                        f"{r.roi}_peak_dom_db": r.peak_dominance_db}
            row |= {f"q_{k}": v for k, v in u.quality.get(m, {}).items()}
            row["q_failed"] = ";".join(u.quality_failures.get(m, ()))
            upd_rows.append(row)
    row = {k: c[k] for k in ("clip_id", "subject_id", "group_id", "task", "lighting", "skin_tone")}
    row |= {"duration_s": c["duration_s"], "ref_hr_bpm": float(c["hr_bpm"]), "updates": len(values[methods[0]]),
            "ready_updates": ready}
    for m in methods:
        ok = np.array([v for v in values[m] if v is not None], float)
        row[f"hr_{m}"] = clip_estimate(values[m])
        row[f"n_ok_{m}"] = int(ok.size)
        row[f"first_ok_s_{m}"] = first_ok[m]
        row[f"spread_{m}"] = float(np.std(ok)) if ok.size > 1 else float("nan")  # stability of 1 s outputs
    return row, upd_rows


def score_clips(cache_root: Path, cfg: dict, clips: list[dict], key: str,
                workers: int = 1) -> tuple[list[dict], list[dict]]:
    """Replay every clip (in clip order; in parallel with ``workers`` > 1, same results)."""
    jobs = [(cache_root, cfg, c, key) for c in clips]
    if workers > 1:
        with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as ex:
            results = list(ex.map(_score_one, jobs, chunksize=4))
    else:
        results = [_score_one(j) for j in jobs]
    per_clip, upd_rows = [], []
    for res in results:
        if res is not None:
            per_clip.append(res[0])
            upd_rows.extend(res[1])
    return per_clip, upd_rows


def summarize(per_clip: list[dict], upd_rows: list[dict], methods: list[str]) -> list[dict]:
    metrics = []
    ref = np.array([r["ref_hr_bpm"] for r in per_clip])
    for m in methods:
        pred = np.array([r[f"hr_{m}"] for r in per_clip])
        overall = _metric_rows(m, "clip", "all", pred, ref)
        # time coverage: OK outputs among the updates where the buffer was ready
        oks = [u["validity"] == Validity.OK.value for u in upd_rows if u["method"] == m and u["buffer"] == "ready"]
        overall["ok_of_ready_updates_pct"] = 100.0 * float(np.mean(oks)) if oks else float("nan")
        metrics.append(overall)
        for factor in ("task", "lighting", "skin_tone"):
            for val in sorted({r[factor] for r in per_clip if r[factor]}):
                sel = np.array([r[factor] == val for r in per_clip])
                metrics.append(_metric_rows(m, "clip", f"{factor}={val}", pred[sel], ref[sel]))
        _, ps, rs = subject_level([r["subject_id"] for r in per_clip], pred, ref)
        metrics.append(_metric_rows(m, "subject", "all", ps, rs))
    return metrics


def evaluate(a, cfg, clips, key, out: Path) -> list[dict]:
    per_clip, upd_rows = score_clips(a.cache_root, cfg, clips, key, a.workers)
    _write_csv(out / "per_clip.csv", per_clip)
    _write_csv(out / "updates.csv", upd_rows)
    metrics = summarize(per_clip, upd_rows, list(cfg["rppg"]["methods"]))
    _write_csv(out / "metrics.csv", metrics)
    return metrics


def _write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        path.write_text("")
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys)
        w.writeheader()
        w.writerows(rows)


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="First HR baseline (GREEN/POS/CHROM) on SRMC.")
    p.add_argument("--config", type=Path, default=Path("configs/deployment/round1_classical.yaml"))
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--data-root", type=Path, default=Path("datasets/raw/FaceVitals"))
    p.add_argument("--split", default="train", choices=["train", "val"], help="the test split is never run here")
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/hr_baseline"))
    p.add_argument("--workers", type=int, default=5, help="parallel frontend processes (1 = serial)")
    p.add_argument("--limit", type=int, help="first N clips only (quick check)")
    p.add_argument("--clips", nargs="*", help="only these clip IDs")
    p.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value for this run, e.g. buffer.observation_window_s=10 (repeatable)")
    a = p.parse_args(argv)

    cfg = apply_overrides(load_config(a.config), a.overrides)
    key, desc = frontend_key(cfg)
    write_key_description(a.cache_root, key, desc)
    clips = _clips(a)
    out = a.out_root / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    t0 = time.time()
    fe = run_frontend(a, cfg, clips, key)
    _write_csv(out / "frontend.csv", fe)
    metrics = evaluate(a, cfg, clips, key, out)
    errors = [r for r in fe if r["error"]]
    meta = {"run_id": out.name, "args": {k: str(v) for k, v in vars(a).items()},
            "config_version": cfg.get("config_version"), "overrides": a.overrides, "config": cfg, "frontend_key": key,
            "n_clips": len(clips), "frontend_errors": errors,
            "data": {"manifest_sha256": _sha256(a.manifest), "splits_sha256": _sha256(a.splits)},
            "software": {"python": platform.python_version(), "numpy": np.__version__, "platform": platform.platform(),
                         "cpu_count": os.cpu_count()},
            "git": _git_state(), "elapsed_s": round(time.time() - t0, 1)}
    (out / "run_meta.json").write_text(json.dumps(meta, indent=2, default=str))
    for r in metrics:
        if r["level"] in ("clip", "subject") and r["group"] == "all":
            print(f"{r['method']:>6} {r['level']:>7}: n={r['n']}/{r['n_total']} MAE {r['mae']:.2f} RMSE {r['rmse']:.2f} "
                  f"r {r['pearson_r']:.3f} within5 {r['acc_5bpm_pct']:.1f}% bias {r['bias']:+.2f} "
                  f"LoA [{r['loa_low']:.1f}, {r['loa_high']:.1f}]", file=sys.stderr)
    print(f"wrote {out}" + (f" ({len(errors)} frontend errors)" if errors else ""), file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
