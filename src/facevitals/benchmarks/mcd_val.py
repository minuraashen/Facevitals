"""F1+ with step 1 on the 50 MCD-rPPG validation people (D106). Nothing is fitted here.

    python -m facevitals.benchmarks.mcd_val extract --workers 5   # face pass, front videos; continues where it stopped
    python -m facevitals.benchmarks.mcd_val score --workers 5

Same 30 s pieces, whole clips, frame times and finger-pulse reference as the pilot (D94). Saves numbers only.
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

from facevitals.benchmarks.mcd_pilot import (
    ROOT,
    SEGMENT_S,
    chrom_median,
    compare,
    f1_plus_hr,
    ppg_ref,
    stamps,
    summary,
)
from facevitals.datasets.mcd import FRONT, read_split
from facevitals.methods.f1_plus.step1 import estimate_f1_plus_step1
from facevitals.runtime.roi_cache import load_records

OUT = Path("outputs/benchmarks/mcd_val")
METHODS = ("F1+ step 1", "F1+", "F1")
MIN_REF_S = 20.0  # a piece needs at least this much finger pulse


def names() -> list[str]:
    return [f"{p}_{FRONT}_{s}" for p, g in sorted(read_split().items()) if g == "val" for s in ("before", "after")]


def extract_job(name: str) -> dict:
    import cv2

    from facevitals.acquisition import VideoFileSource
    from facevitals.contracts import RoiId
    from facevitals.methods.f1_plus.core import f1_config
    from facevitals.runtime.pipeline import FrontendStage
    from facevitals.runtime.roi_cache import save_records

    cv2.setNumThreads(1)
    t0 = time.time()
    stage = FrontendStage.from_config(f1_config())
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
    save_records(OUT / f"faces/{name}.npz", records, (RoiId.FULL_SKIN,), {"clip_id": name})
    return {"clip": name, "frames": len(records), "frames_meta": len(ft),
            "face_pct": round(100 * np.mean([r.obs is not None for r in records]), 1), "s": round(time.time() - t0, 1)}


def spans(name: str, end: float) -> list[dict]:
    """The whole clip and its 30 s pieces, each with the finger-pulse HR of the same seconds (NaN: too little pulse)."""
    pid, _, step = name.split("_")
    x, pt = stamps(ROOT / f"ppg/{pid}_{step}.PW")
    pt = pt - stamps(ROOT / f"meta/{name}.txt")[1][0]
    rows = []
    for kind, a, b in [("whole", 0.0, end)] + [("30s", s, s + SEGMENT_S) for s in np.arange(0, end - SEGMENT_S + 0.5, SEGMENT_S)]:
        lo, hi = max(a, pt[0]), min(b, pt[-1])
        ref = ppg_ref(pt, x, lo, hi) if hi - lo >= MIN_REF_S else (float("nan"),) * 2
        rows.append({"pid": pid, "step": step, "kind": kind, "start": float(a), "end": float(b), "ref": ref[0], "ref_peaks": ref[1]})
    return rows


def score_job(name: str, faces: Path = OUT / "faces") -> list[dict]:
    records = load_records(faces / f"{name}.npz")[0]
    rows = spans(name, records[-1].timestamp_s)
    for r in rows:
        a, b = r["start"], r["end"]
        hr = estimate_f1_plus_step1([x for x in records if a <= x.timestamp_s < b + 1e-6]).hr
        r |= {"F1+ step 1": float("nan") if hr is None else hr, "F1+": f1_plus_hr(records, a, b),
              "F1": chrom_median(records, a, b, "F1")}
    return rows


def report(rows: list[dict]) -> dict:
    out: dict = {"no_reference": sum(not np.isfinite(r["ref"]) for r in rows if r["kind"] == "30s"),
                 "reference_checks_differ_over_5": sum(abs(r["ref"] - r["ref_peaks"]) > 5 for r in rows if r["kind"] == "30s")}
    for kind in ("30s", "whole"):
        d = [r for r in rows if r["kind"] == kind and np.isfinite(r["ref"])]
        for g, v in {"all": d, "below90": [r for r in d if r["ref"] < 90], "90up": [r for r in d if r["ref"] >= 90],
                     "rest": [r for r in d if r["step"] == "before"], "after": [r for r in d if r["step"] == "after"]}.items():
            out[f"{kind}/{g}"] = {m: summary(v, m) for m in METHODS} | {f"step 1 - {m}": compare(v, "F1+ step 1", m) for m in METHODS[1:]}
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("extract", "score"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    (OUT / "faces").mkdir(parents=True, exist_ok=True)
    todo = [n for n in names() if not (OUT / f"faces/{n}.npz").exists()]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        if a.stage == "extract":
            jobs, bad = {pool.submit(extract_job, n): n for n in todo}, 0
            with (OUT / "extract.jsonl").open("a") as fh:
                for j in as_completed(jobs):
                    bad += j.exception() is not None
                    r = {"clip": jobs[j], "error": repr(j.exception())} if j.exception() else j.result()
                    print(json.dumps(r), file=fh, flush=True)
                    print(json.dumps(r), flush=True)
            print(f"finished: {len(todo) - bad} done, {bad} problems")
            return int(bool(bad))
        if todo:
            raise SystemExit(f"{len(todo)} videos have no face pass yet")
        rows = [r for rs in pool.map(score_job, names()) for r in rs]
    (OUT / "rows.json").write_text(json.dumps(rows))
    out = report(rows)
    (OUT / "summary.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
