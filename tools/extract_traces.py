"""Batch front end: cache per-frame ROI traces for dataset videos under one or more conditions.

Usage (from the repo root, inside .venv):
  python tools/extract_traces.py --conditions base c4_640x480 c4_320x240 --workers 4
  python tools/extract_traces.py --conditions c5 --ids S_N4_Resting S_N5_Resting
Output: cache/traces/<condition>/<video_id>.npz  (git-ignored; no faces stored, only mean colours).
Already-cached files are skipped, so the command can be re-run after an interruption.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import traceback
import zlib
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("GLOG_minloglevel", "2")


def _job(path: str, vid: str, conds: list, outs: list) -> str:
    """One decode for all frame-level conditions of a video (or one C5 condition on its own encode)."""
    os.environ.setdefault("GLOG_minloglevel", "2")
    import cv2
    cv2.setNumThreads(2)
    from facevitals.extract import extract_multi
    seeds = [zlib.crc32(f"{vid}|{c}".encode()) for c in conds]   # reproducible noise per (video, condition)
    t0 = time.time()
    try:
        for tr, out in zip(extract_multi(path, conds, seeds=seeds), outs):
            tr.save(out)
        return f"OK   {vid} {','.join(conds)} frames={len(tr.t)} {time.time() - t0:.1f}s"
    except Exception:
        return "FAIL " + f"{vid} {conds}" + chr(10) + traceback.format_exc()


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--conditions", nargs="+", default=["base"])
    ap.add_argument("--ids", nargs="*", help="video_ids (default: every video in the manifest)")
    ap.add_argument("--ids-file", help="text file with one video_id per line")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--cache", default=str(REPO / "cache" / "traces"))
    a = ap.parse_args()
    m = pd.read_csv(REPO / "Dataset" / "subjects_manifest.csv")
    m = m[m.has_video == 1]
    ids = set(a.ids or [])
    if a.ids_file:
        ids |= {l.strip() for l in open(a.ids_file) if l.strip()}
    if ids:
        m = m[m.video_id.isin(ids)]
    from facevitals.constraints import ONDEVICE
    ondevice = ONDEVICE in a.conditions                # derived from the base traces, no decode of its own
    conds = [c for c in a.conditions if c != ONDEVICE] + (["base"] if ondevice and "base" not in a.conditions else [])
    jobs = []
    frame_level = [c for c in conds if not c.startswith("c5")]
    c5_conds = [c for c in conds if c.startswith("c5")]
    for r in m.itertuples():
        path = str(REPO / "Dataset" / r.path)
        todo = [(c, os.path.join(a.cache, c, f"{r.video_id}.npz")) for c in frame_level]
        todo = [(c, o) for c, o in todo if not os.path.exists(o)]
        if todo:
            jobs.append((path, r.video_id, [c for c, _ in todo], [o for _, o in todo]))
        for c in c5_conds:
            o = os.path.join(a.cache, c, f"{r.video_id}.npz")
            if not os.path.exists(o):
                jobs.append((path, r.video_id, [c], [o]))
    for _, _, _, outs in jobs:
        for o in outs:
            os.makedirs(os.path.dirname(o), exist_ok=True)
    print(f"{len(jobs)} jobs, {a.workers} workers", flush=True)
    t0 = time.time()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(_job, *j) for j in jobs]
        for k, f in enumerate(as_completed(futs), 1):
            print(f"[{k}/{len(jobs)} {time.time() - t0:.0f}s] {f.result()}", flush=True)
    if ondevice:
        from facevitals.constraints import ondevice_traces
        from facevitals.extract import load_traces, save_arrays
        n = 0
        for vid in m.video_id:
            src = os.path.join(a.cache, "base", f"{vid}.npz")
            dst = os.path.join(a.cache, ONDEVICE, f"{vid}.npz")
            if os.path.exists(src) and not os.path.exists(dst):
                save_arrays(dst, ondevice_traces(load_traces(src)))
                n += 1
        print(f"{ONDEVICE}: derived {n} trace files from base", flush=True)


if __name__ == "__main__":
    main()
