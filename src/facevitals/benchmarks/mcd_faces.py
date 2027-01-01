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

from facevitals.benchmarks.mcd_pilot import ROOT, stamps
from facevitals.datasets.mcd import FRONT, read_split

OUT = Path("outputs/benchmarks/mcd_faces")
REGIONS = ("forehead", "left_cheek", "right_cheek", "full_skin")
CELLS, CELL_PX = 6, 32
# outer eye corners and mouth corners (MediaPipe numbers) and their fixed places in the lined-up face, 0 to 1
POINTS = (33, 263, 61, 291)
PLACES = np.array([[0.205, 0.30], [0.795, 0.30], [0.335, 0.74], [0.665, 0.74]])


def align(pts: np.ndarray, places: np.ndarray) -> np.ndarray:
    """Best 2 x 3 shift + turn + resize (least squares) that takes ``pts`` to ``places``."""
    x, y = pts[:, 0], pts[:, 1]
    o, i = np.zeros(len(pts)), np.ones(len(pts))
    a = np.vstack([np.column_stack([x, -y, i, o]), np.column_stack([y, x, o, i])])
    c, s, tx, ty = np.linalg.lstsq(a, places.T.ravel(), rcond=None)[0]
    return np.array([[c, -s, tx], [s, c, ty]])


def face_grid(rgb: np.ndarray, landmarks: np.ndarray | None) -> np.ndarray:
    """Average colour of each grid cell, row by row (36 x 3)."""
    import cv2

    if landmarks is None or len(landmarks) < 468:
        return np.full((CELLS**2, 3), np.nan, np.float32)
    n = CELLS * CELL_PX
    # -0.5: cell borders lie on pixel edges, OpenCV counts from pixel centres
    face = cv2.warpAffine(rgb, align(np.asarray(landmarks, float)[list(POINTS)], PLACES * n - 0.5), (n, n),
                          flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return face.reshape(CELLS, CELL_PX, CELLS, CELL_PX, 3).mean((1, 3), dtype=np.float64).reshape(-1, 3).astype(np.float32)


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
    _, ft = stamps(ROOT / f"meta/{name}.txt")
    records, grid, move, last = [], [], [], -1.0
    try:
        with VideoFileSource(ROOT / f"video/{name}.avi") as src:
            for i, f in enumerate(src):
                if i >= len(ft):
                    break
                last = max(float(ft[i] - ft[0]), last + 1e-3)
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
    return {"clip": name, "frames": len(records), "frames_meta": len(ft),
            "face_pct": round(100 * np.mean([r.obs is not None for r in records]), 1),
            "grid_pct": round(100 * float(np.isfinite(np.array(grid)[:, 0, 0]).mean()), 1), "s": round(time.time() - t0, 1)}


def names(group: str) -> list[str]:
    return [f"{p}_{FRONT}_{s}" for p, g in sorted(read_split().items()) if g == group for s in ("before", "after")]


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("groups", nargs="+", choices=("train", "val"))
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
