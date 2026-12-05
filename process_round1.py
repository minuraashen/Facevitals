"""IEEE SP Cup 2027 FaceVitals, Round 1: heart rate from RGB face video.

ONE main function runs the baseline and every constraint we address (C1 low light, C4 low resolution,
C5 low bandwidth) on each input video, as the organizer Q&A asks.

Usage (from the repo root, inside .venv):
  # Our held-out test recordings (from Dataset/), writing the full submission folder:
  python process_round1.py --split test --out Round1_Baseline
  # Any videos (e.g. the organizers' private test set): file(s) or a folder, no reference needed:
  python process_round1.py --input path/to/video.mp4 path/to/folder --out results_private
  # Add the stress variants (QVGA, C1 auto exposure, C5 with B-frames):
  python process_round1.py --split test --stress

Outputs (docs/04): Round1_<Condition>_<Constraint>.mat per condition, and per recording a folder
Subject{ID}_{SkinTone}_{Condition}_{Task}/ with target_video.mp4, reference_signal.csv, processed_output.csv.
For videos outside the dataset, the folder is named after the file, reference_signal.csv is omitted, and the
.mat files carry the estimates with an empty reference (NaN) and unknown subject parameters.
"""
from __future__ import annotations

import argparse
import os
import sys
import time
import zlib
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("GLOG_minloglevel", "2")

import numpy as np    # noqa: E402
import pandas as pd   # noqa: E402

from facevitals import export                                   # noqa: E402
from facevitals.constraints import ONDEVICE, ondevice_traces     # noqa: E402
from facevitals.extract import extract_multi, load_traces        # noqa: E402
from facevitals.hr import estimate                               # noqa: E402
from facevitals.pipeline import finalise, load_frozen, per_second_table   # noqa: E402

OFFICIAL = ["base", "c1_50", "c4_640x480", "c5", ONDEVICE]   # c5 = video stream; c5_ondevice = on-device mode
STRESS = ["c4_320x240", "c1_50_auto", "c5_bf"]
VIDEO_EXT = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}


def analyse_video(path: str, video_id: str, conditions: list, frozen, cache_dir: Path | None = None):
    """Run all conditions on one video. Frame-level conditions share one decode; each C5 variant is a
    real re-encode. Returns {condition: (HRResult|None, arrays)}."""
    cfg, cal, gmax = frozen
    out = {}
    todo = []
    derived = ONDEVICE in conditions
    conditions = [c for c in conditions if c != ONDEVICE]
    if derived and "base" not in conditions:
        conditions = ["base"] + conditions
    for c in conditions:
        p = cache_dir / c / f"{video_id}.npz" if cache_dir else None
        if p is not None and p.exists():
            arrays = load_traces(str(p))
            out[c] = (finalise(estimate(arrays, cfg.back), cfg, cal, gmax), arrays)
        else:
            todo.append(c)
    frame_level = [c for c in todo if not c.startswith("c5")]
    groups = ([frame_level] if frame_level else []) + [[c] for c in todo if c.startswith("c5")]
    for g in groups:
        seeds = [zlib.crc32(f"{video_id}|{c}".encode()) for c in g]
        for c, tr in zip(g, extract_multi(path, g, cfg, seeds=seeds)):
            arrays = tr.arrays() | {"meta": tr.meta}
            out[c] = (finalise(estimate(arrays, cfg.back), cfg, cal, gmax), arrays)
    if derived:                                                  # C5 on-device mode: 10 Hz traces from the base front end
        arrays = ondevice_traces(out["base"][1])
        out[ONDEVICE] = (finalise(estimate(arrays, cfg.back), cfg, cal, gmax), arrays)
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group(required=True)
    src.add_argument("--input", nargs="+", help="video files and/or folders")
    src.add_argument("--split", choices=["test", "train", "all"], help="recordings of Dataset/ by frozen split")
    ap.add_argument("--out", default="Round1_Baseline")
    ap.add_argument("--stress", action="store_true", help="also run the stress variants")
    ap.add_argument("--use-cache", action="store_true", help="reuse cache/traces (same code, faster)")
    ap.add_argument("--no-video-copy", action="store_true", help="do not write target_video.mp4")
    a = ap.parse_args(argv)
    conditions = OFFICIAL + (STRESS if a.stress else [])
    frozen = load_frozen()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    cache = REPO / "cache" / "traces" if a.use_cache else None

    if a.split:
        m = pd.read_csv(REPO / "Dataset" / "subjects_manifest.csv")
        sp = pd.read_csv(REPO / "config" / "splits_round1.csv")
        m = m[(m.has_video == 1) & (m.has_gt == 1)].drop(columns=["split"], errors="ignore").merge(sp, on="split_group")
        if a.split != "all":
            m = m[m.split == a.split]
        items = [(str(REPO / "Dataset" / r.path), r) for r in m.itertuples()]
    else:
        files = []
        for p in a.input:
            p = Path(p)
            files += sorted(q for q in p.rglob("*") if q.suffix.lower() in VIDEO_EXT) if p.is_dir() else [p]
        items = [(str(f), None) for f in files]

    per_cond = {c: {} for c in conditions}
    t0 = time.time()
    for k, (path, row) in enumerate(items, 1):
        vid = row.video_id if row is not None else Path(path).stem
        folder = export.subject_folder(row) if row is not None else export.mat_key(vid)
        fdir = out / folder
        fdir.mkdir(parents=True, exist_ok=True)
        try:
            results = analyse_video(path, vid, conditions, frozen, cache)
        except Exception as e:                                   # one bad file never stops the batch
            print(f"[{k}/{len(items)}] FAIL {vid}: {e!r}", flush=True)
            continue
        if not a.no_video_copy:
            export.remux_to_mp4(path, str(fdir / "target_video.mp4"))
        export.write_output_csv(str(fdir / "processed_output.csv"),
                                {c: per_second_table(results[c][0]) for c in conditions})
        if row is not None:
            export.write_reference_csv(str(fdir / "reference_signal.csv"), row)
        mrow = row if row is not None else export.unknown_row(path)       # videos outside Dataset/: no reference
        for c in conditions:
            res, arrays = results[c]
            c5info = (arrays.get("meta") or {}).get("c5")
            per_cond[c][folder] = export._per_subject(res, arrays, mrow, c, f"{folder}/target_video.mp4", c5info)
        summ = " ".join(f"{c}={results[c][0].clip_hr:.1f}" if results[c][0] is not None else f"{c}=NA" for c in conditions)
        ref = f" ref={row.pr_bpm:g}" if row is not None else ""
        print(f"[{k}/{len(items)} {time.time() - t0:.0f}s] {vid}: {summ}{ref}", flush=True)

    for c in export.MAT_NAME:                                           # --split and --input alike
        stress = {}
        for s, parent in export.STRESS_OF.items():
            if parent == c and s in per_cond and per_cond[s]:
                stress[export.mat_key(export.COND_LABEL[s])] = export.stress_summary(per_cond[s])
        if per_cond[c]:
            export.write_mat(str(out / f"{export.MAT_NAME[c]}.mat"), per_cond[c], stress or None)
            print("wrote", out / f"{export.MAT_NAME[c]}.mat", flush=True)


if __name__ == "__main__":
    main()
