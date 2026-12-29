"""Subprocess worker for ``public_compare`` (D89): the teammate's frozen v3 method (T3).

Their package is also called ``facevitals``, so it cannot be imported next to ours. This file is run
by path in its own interpreter (``python -P``) with their checkout as the only ``facevitals``:

    python -P public_t3_worker.py <teammate checkout> <jobs.json> <out.json> <workers>

Job kinds: ``video`` (their full pipeline, unchanged) and ``traces`` (their back end on ready RGB
traces, no artefact references: AiPEX crops). Output: numbers only.
"""

from __future__ import annotations

import json
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from multiprocessing import get_context
from zlib import crc32


def run_job(job: dict) -> dict:
    sys.path.insert(0, job["repo"])
    import cv2
    import numpy as np

    from facevitals.hr import estimate
    from facevitals.pipeline import finalise, load_frozen, run

    cv2.setNumThreads(1)
    out = {"clip_id": job["clip_id"], "condition": job["condition"], "error": ""}
    t0 = time.time()
    try:
        frozen = load_frozen()
        if job["kind"] == "video":
            seed = crc32(f"{job['path']}|base".encode())
            res, _ = run(job["path"], "base", frozen, seed=seed)
        else:
            cfg, cal, gmax = frozen
            z = np.load(job["path"])
            back = replace(cfg.back, regress=())  # crops: no background, no head motion
            cfg.back = back
            n = len(z["t"])
            rgb = np.full((n, 8, 3), np.nan)  # skin, lfh, ufh, rmal, lmal, bg_l, bg_r, frame
            rgb[:, 0], rgb[:, 1] = z["pool"], z["forehead"]
            rgb[:, 3], rgb[:, 4] = z["right_cheek"], z["left_cheek"]
            motion = np.tile([0.0, 0.0, 1.0, 0.0], (n, 1))
            res = finalise(estimate({"t": z["t"], "rgb": rgb, "motion": motion, "meta": {}}, back), cfg, cal, gmax)
        if res is None:
            out["error"] = "no_signal"
        else:
            out |= {"raw": float(res.clip_hr_raw), "final": float(res.clip_hr), "confidence": float(res.confidence),
                    "track_t": [float(x) for x in res.t], "track_hr": [float(x) for x in res.hr]}
    except Exception as e:  # noqa: BLE001 - recorded per clip, never hidden
        out["error"] = f"{type(e).__name__}: {e}"
    return out | {"elapsed_s": round(time.time() - t0, 2)}


def main() -> int:
    repo, jobs_file, out_file, workers = sys.argv[1:5]
    with open(jobs_file) as fh:
        jobs = [j | {"repo": repo} for j in json.load(fh)]
    with ProcessPoolExecutor(int(workers), mp_context=get_context("spawn")) as ex:
        res = list(ex.map(run_job, jobs))
    with open(out_file, "w") as fh:
        json.dump(res, fh)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
