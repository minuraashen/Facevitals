"""One face pass over the MCD-rPPG front videos of a people group, for weight tuning (step 8) and the networks (step 7).

    python -m facevitals.benchmarks.mcd_faces train val --workers 5   # continues where it stopped

Per video, numbers only, no images:
``<clip>.npz``      frame records (average colours of full face, forehead, cheeks), as every F1+ test uses
``<clip>.grid.npy`` frames x 36 x 3: average RGB of a 6 x 6 grid on the lined-up face; NaN without landmarks
``<clip>.move.npy`` frames x 14: background colour and head movement (``methods/f1_plus/movement.py``)
The final test group is refused here until everything is frozen (D105).
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from facevitals.benchmarks.mcd_pilot import ROOT, stamps, ubfc_clips
from facevitals.datasets.mcd import FRONT, MORE, MORE_SIZES, SPLIT, read_split
from facevitals.methods.patch_net.core import face_grid

OUT = Path("outputs/benchmarks/mcd_faces")
REGIONS = ("forehead", "left_cheek", "right_cheek", "full_skin")


def source(name: str) -> tuple[Path, np.ndarray | None]:
    """Video file and frame times; None = the times written in the file are right (UBFC)."""
    if f"_{FRONT}_" in name:
        return ROOT / f"video/{name}.avi", stamps(ROOT / f"meta/{name}.txt")[1]
    from facevitals.benchmarks.round1.hr_diagnostic import DATA_ROOTS

    return DATA_ROOTS["ubfc"] / ubfc_clips()[name]["video_path"], None


def job(name: str) -> dict:
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.contracts import RoiId
    from facevitals.methods.f1_plus.movement import movement_features
    from facevitals.runtime import apply_overrides, load_config
    from facevitals.runtime.pipeline import FrontendStage
    from facevitals.runtime.roi_cache import save_records

    cv2.setNumThreads(1)
    t0 = time.time()
    stage = FrontendStage.from_config(apply_overrides(load_config(), [f"roi.ids={list(REGIONS)}"]))
    video, ft = source(name)
    records, grid, move, last = [], [], [], -1.0
    try:
        with VideoFileSource(video) as src:
            for i, f in enumerate(src):
                if ft is not None and i >= len(ft):
                    break
                last = f.timestamp_s if ft is None else max(float(ft[i] - ft[0]), last + 1e-3)
                r, rec = stage.process(replace(f, timestamp_s=last))
                rgb, lm = np.asarray(f.rgb), None if r.target is None else r.target.landmarks_xy
                records.append(rec)
                grid.append(face_grid(rgb, lm))
                move.append(movement_features(rgb, lm))
    finally:
        stage.close()
    np.save(OUT / f"{name}.grid.npy", np.array(grid, np.float32))
    np.save(OUT / f"{name}.move.npy", np.array(move, np.float32))
    part = OUT / f"part_{name}.npz"  # the records get their real name last: they mark the video as done
    save_records(part, records, tuple(RoiId(x) for x in REGIONS), {"clip_id": name})
    part.rename(OUT / f"{name}.npz")
    return {"clip": name, "frames": len(records), "frames_meta": None if ft is None else len(ft),
            "face_pct": round(100 * np.mean([r.obs is not None for r in records]), 1),
            "grid_pct": round(100 * float(np.isfinite(np.array(grid)[:, 0, 0]).mean()), 1), "s": round(time.time() - t0, 1)}


def names(group: str) -> list[str]:
    """Front videos of a people group of D105 or of the 20 ``pilot`` people of D94 (development only); or the ``ubfc`` clips."""
    if group == "ubfc":
        return sorted(ubfc_clips())
    people = (json.loads((ROOT / "pilot20.json").read_text())["patient_ids"] if group == "pilot"
              else [p for p, g in sorted(read_split(MORE if group in MORE_SIZES else SPLIT).items()) if g == group])
    return [f"{p}_{FRONT}_{s}" for p in people for s in ("before", "after")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", choices=("train", "val", "pilot", "ubfc", *MORE_SIZES))
    ap.add_argument("--workers", type=int, default=5)
    ap.add_argument("--limit", type=int, help="only the first N videos, to try it out")
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    todo = [n for g in a.groups for n in names(g) if not (OUT / f"{n}.npz").exists()][:a.limit]
    bad = 0
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool, (OUT / "extract.jsonl").open("a") as fh:
        jobs = {pool.submit(job, n): n for n in todo}
        for j in as_completed(jobs):
            bad += j.exception() is not None
            r = {"clip": jobs[j], "error": repr(j.exception())} if j.exception() else j.result()
            print(json.dumps(r), file=fh, flush=True)
            print(json.dumps(r), flush=True)
    print(f"finished: {len(todo) - bad} done, {bad} problems")
    return int(bool(bad))


if __name__ == "__main__":
    raise SystemExit(main())
