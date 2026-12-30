"""Run the robustness benchmark on a public dataset: front end under every degradation condition (cached),
then our method and textbook baselines vs the contact reference.

  python tools/run_benchmark.py --dataset ubfc-rppg2                          # default condition set
  python tools/run_benchmark.py --dataset ubfc-rppg2 --conditions base c4_320x240 --limit 3
  python tools/run_benchmark.py --list                                          # registered datasets + counts

Traces:  cache/bench/<dataset>/<condition>/<rec_id>.npz  (tiny; re-running only fills what is missing)
Results: outputs/bench/<dataset>/<condition>_videos.csv, <condition>_windows.csv, summary.csv

Condition names (facevitals/constraints.py): base | c1_<lux>[_auto] | c4_<W>x<H> | c5[_<kbps>k][_<fps>fps][_bf]
| c5_ondevice. C1 lux values are relative to C1Config.baseline_lux; on public data we report them as an
exposure ratio (docs/research_plan.md §4).
"""
from __future__ import annotations

import argparse
import sys
import time
import zlib
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from facevitals.bench import BASELINES, evaluate                      # noqa: E402
from facevitals.config import REPO                                   # noqa: E402
from facevitals.constraints import ONDEVICE, ondevice_traces, parse_condition  # noqa: E402
from facevitals.datasets import get_recordings, list_datasets        # noqa: E402
from facevitals.extract import extract_multi, load_traces, save_arrays  # noqa: E402
from facevitals.metrics import toolbox_summary                       # noqa: E402
from facevitals.pipeline import load_frozen                          # noqa: E402

DEFAULT_CONDITIONS = ["base", "c1_50", "c1_50_auto", "c4_320x240", "c5", ONDEVICE]


def cache_path(dataset: str, cond: str, rec_id: str) -> Path:
    return REPO / "cache" / "bench" / dataset / cond / f"{rec_id}.npz"


def seed(key: str, cond: str) -> int:
    return zlib.crc32(f"{key}|{cond}".encode())


def ensure_traces(rec, conditions: list, cfg) -> None:
    """Extract every missing condition for one recording: frame-level ones from one shared decode,
    each C5 encode separately, the on-device mode from the base traces."""
    need = [c for c in conditions if not cache_path(rec.dataset, c, rec.rec_id).exists()]
    if ONDEVICE in need and "base" not in need and not cache_path(rec.dataset, "base", rec.rec_id).exists():
        need.append("base")                                  # the on-device traces are derived from base
    frame_level = [c for c in need if c != ONDEVICE and "c5" not in parse_condition(c)]
    if frame_level:
        for c, tr in zip(frame_level, extract_multi(str(rec.video), frame_level, cfg,
                                                    [seed(rec.key, c) for c in frame_level])):
            tr.save(str(cache_path(rec.dataset, c, rec.rec_id)))
    for c in need:
        if c != ONDEVICE and "c5" in parse_condition(c):
            tr = extract_multi(str(rec.video), [c], cfg, [seed(rec.key, c)])[0]
            tr.save(str(cache_path(rec.dataset, c, rec.rec_id)))
    if ONDEVICE in need:
        base = load_traces(str(cache_path(rec.dataset, "base", rec.rec_id)))
        save_arrays(str(cache_path(rec.dataset, ONDEVICE, rec.rec_id)), ondevice_traces(base, cfg.c5.fps))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset")
    ap.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    ap.add_argument("--limit", type=int, default=0, help="first N recordings only (smoke test)")
    ap.add_argument("--no-extract", action="store_true", help="evaluate cached traces only")
    ap.add_argument("--list", action="store_true")
    a = ap.parse_args()

    if a.list or not a.dataset:
        for d in list_datasets():
            print(f"{d:14s} {len(get_recordings(d))} recordings found")
        return
    cfg, _, _ = load_frozen()
    recs = get_recordings(a.dataset)
    if a.limit:
        recs = recs[:a.limit]
    if not recs:
        sys.exit(f"no recordings of {a.dataset} found under the data root (see docs/datasets.md)")

    if not a.no_extract:
        for i, rec in enumerate(recs, 1):
            t0 = time.time()
            ensure_traces(rec, a.conditions, cfg)
            print(f"[{i}/{len(recs)}] {rec.rec_id}: traces ready ({time.time() - t0:.0f} s)", flush=True)

    out_dir = REPO / "outputs" / "bench" / a.dataset
    out_dir.mkdir(parents=True, exist_ok=True)
    refs = {r.rec_id: r.load_reference() for r in recs}
    summary = []
    for cond in a.conditions:
        rows, wins = [], []
        for rec in recs:
            p = cache_path(rec.dataset, cond, rec.rec_id)
            if not p.exists():
                continue
            row, w = evaluate(load_traces(str(p)), refs[rec.rec_id], cfg.back)
            rows.append(dict(rec_id=rec.rec_id, subject=rec.subject, condition=cond, **row))
            wins.append(pd.DataFrame(dict(rec_id=rec.rec_id, subject=rec.subject, t=w["t"], est=w["est"],
                                          ref=w["ref"])))
        if not rows:
            continue
        df = pd.DataFrame(rows)
        df.to_csv(out_dir / f"{cond}_videos.csv", index=False)
        wdf = pd.concat(wins, ignore_index=True)
        wdf.to_csv(out_dir / f"{cond}_windows.csv", index=False)
        for m in ("ours",) + BASELINES:
            summary.append(dict(condition=cond, method=m, protocol="video", **toolbox_summary(df[m], df.ref_hr)))
        summary.append(dict(condition=cond, method="ours", protocol="window",
                            **toolbox_summary(wdf.est, wdf.ref)))
    s = pd.DataFrame(summary)
    s.to_csv(out_dir / "summary.csv", index=False)
    with pd.option_context("display.width", 160, "display.max_rows", 200):
        print(s.round(2).to_string(index=False))


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
