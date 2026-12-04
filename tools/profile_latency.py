"""Per-stage latency of the Round 1 pipeline (Criterion 4: latency per frame, fps, real-time factor).

Times each front-end stage per frame (decode, constraint simulation, detection-size resize, landmarker,
ROI sampling) and the back end (one streaming update on the last window, and the full clip), single-threaded
OpenCV. Run it on an idle machine.

Usage: python tools/profile_latency.py --ids S_N45_Dim_Task2 S_N4_Resting --conditions base c4_640x480
Writes outputs/eval/latency.csv.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2                     # noqa: E402
import numpy as np             # noqa: E402
import pandas as pd            # noqa: E402

from facevitals import extract as fx                          # noqa: E402
from facevitals.constraints import FrameDegrader, ondevice_traces   # noqa: E402
from facevitals.hr import estimate                            # noqa: E402
from facevitals.pipeline import finalise, load_frozen         # noqa: E402
from facevitals.roi import RoiSampler                         # noqa: E402

T = defaultdict(list)


def timed(name, fn):
    def w(*a, **k):
        t0 = time.perf_counter()
        r = fn(*a, **k)
        T[name].append(time.perf_counter() - t0)
        return r
    return w


def timed_iter(gen_fn):
    def w(*a, **k):
        it = gen_fn(*a, **k)
        while True:
            t0 = time.perf_counter()
            try:
                x = next(it)
            except StopIteration:
                return
            T["decode"].append(time.perf_counter() - t0)
            yield x
    return w


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--conditions", nargs="+", default=["base", "c4_640x480"])
    ap.add_argument("--threads", type=int, default=1)
    a = ap.parse_args()
    cv2.setNumThreads(a.threads)
    fx.iter_frames = timed_iter(fx.iter_frames)
    FrameDegrader.__call__ = timed("constraint_sim", FrameDegrader.__call__)
    fx.Landmarker.detect = timed("landmarker", fx.Landmarker.detect)
    fx.Landmarker.__init__ = timed("init", fx.Landmarker.__init__)       # one-time model load (not per frame)
    RoiSampler.sample = timed("roi_sample", RoiSampler.sample)
    fx.frame_mean = timed("roi_sample", fx.frame_mean)
    fx.cv2 = type("cv2proxy", (), {**{k: getattr(cv2, k) for k in dir(cv2) if not k.startswith("__")},
                                   "resize": staticmethod(timed("resize_detect", cv2.resize))})
    cfg, cal, gmax = load_frozen()
    m = pd.read_csv(REPO / "Dataset" / "subjects_manifest.csv").set_index("video_id")
    rows = []
    for vid in a.ids:
        for cond in a.conditions:
            T.clear()
            t0 = time.perf_counter()
            tr = fx.extract(str(REPO / "Dataset" / m.loc[vid, "path"]), cond, cfg)
            wall = time.perf_counter() - t0
            arr = tr.arrays() | {"meta": tr.meta}
            n = len(arr["t"])
            dur = float(arr["t"][-1] - arr["t"][0])
            t1 = time.perf_counter()
            finalise(estimate(arr, cfg.back), cfg, cal, gmax)
            be_full = time.perf_counter() - t1
            # one streaming update: back end on the most recent window (+2 s margin), as a live system would run each second
            w = arr["t"] >= arr["t"][-1] - (cfg.back.win_s + 2)
            arr_w = {k: (v[w] if isinstance(v, np.ndarray) and v.shape[:1] == (n,) else v) for k, v in arr.items()}
            reps = 5
            t2 = time.perf_counter()
            for _ in range(reps):
                estimate(arr_w, cfg.back)
            be_upd = (time.perf_counter() - t2) / reps
            row = dict(video_id=vid, condition=cond, src=f"{int(m.loc[vid, 'width'])}x{int(m.loc[vid, 'height'])}",
                       analysed=f"{tr.meta['shape'][1]}x{tr.meta['shape'][0]}", frames=n, duration_s=round(dur, 1),
                       fps=round(n / dur, 1), wall_s=round(wall, 2), realtime_factor=round(wall / dur, 3),
                       backend_update_ms=round(1000 * be_upd, 1), backend_full_clip_ms=round(1000 * be_full, 1))
            for k in ("decode", "constraint_sim", "resize_detect", "landmarker", "roi_sample"):
                v = np.array(T.get(k, [0.0]))
                row[f"{k}_ms_per_frame"] = round(1000 * v.sum() / n, 2)
                row[f"{k}_calls"] = len(T.get(k, []))
            row["landmarker_ms_per_call"] = round(1000 * np.mean(T["landmarker"]), 2) if T["landmarker"] else np.nan
            row["init_s"] = round(sum(T.get("init", [0.0])), 2)
            row["frontend_ms_per_frame_excl_decode"] = round(1000 * (wall - sum(T["decode"]) - row["init_s"]) / n, 2)
            row["realtime_factor_steady"] = round((wall - row["init_s"]) / dur, 3)
            if cond == "base":
                t3 = time.perf_counter()
                od = ondevice_traces(arr)
                finalise(estimate(od, cfg.back), cfg, cal, gmax)
                row["ondevice_backend_full_clip_ms"] = round(1000 * (time.perf_counter() - t3), 1)
            rows.append(row)
            print({k: row[k] for k in ("video_id", "condition", "src", "fps", "realtime_factor_steady", "init_s", "decode_ms_per_frame",
                                       "frontend_ms_per_frame_excl_decode", "landmarker_ms_per_call",
                                       "backend_update_ms")}, flush=True)
    out = REPO / "outputs" / "eval" / "latency.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print("wrote", out)


if __name__ == "__main__":
    main()
