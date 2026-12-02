"""Evaluate heart rate against the SRMC reference readings.

    python tools/evaluate_hr.py --root "E:/SP Cup/dataset" --limit 60

Writes a CSV keyed by video ID and prints agreement metrics beside a constant
predictor. The constant is not decoration: on this population it scores MAE
11.8, and a method that cannot beat it is measuring nothing.

Two signal variants are reported. ``raw`` is the waveform as the method
produces it. ``bg`` first removes the low-passed background reference, which
measurement showed cuts illumination drift by up to 87 % while leaving the
pulse band intact; the reference is only subtracted when it actually
correlates with the facial trace, so a background that shares nothing with the
face does nothing.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import numpy as np

from facevitals.acquisition import VideoFileSource
from facevitals.buffer import RoiRingBuffer
from facevitals.contracts import RoiId
from facevitals.evaluation import agreement, constant_baseline, subject_level
from facevitals.io import load_records, load_trace, trace_paths
from facevitals.roi import ReferenceExtractor, RoiExtractor, SkinModel
from facevitals.rppg.classical import METHODS
from facevitals.vision import DesignatedTargetTracker, FaceLandmarkerDetector
from facevitals.vitals import HeartRateEstimator

WARMUP_FRAMES = 50
MIN_BG_CORRELATION = 0.3

# One detector per worker process, built on first use. Creating it per clip
# would pay the model load every time; sharing one across processes is not
# possible, since the MediaPipe graph holds native state.
_DETECTOR = None


def _detector():
    global _DETECTOR
    if _DETECTOR is None:
        # OpenCV decodes with its own thread pool and MediaPipe runs XNNPACK
        # underneath. Several workers each doing that oversubscribes the cores
        # and they spend their time competing rather than working.
        try:
            import cv2
            cv2.setNumThreads(1)
        except Exception as exc:  # noqa: BLE001 - thread tuning is best effort
            print(f"could not limit OpenCV threads: {exc}")
        _DETECTOR = FaceLandmarkerDetector(max_faces=1, input_max_side=320)
    return _DETECTOR


def _free_memory_gb() -> float | None:
    """Free physical memory, or None where it cannot be read."""
    try:
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                        ("ullTotalPhys", ctypes.c_ulonglong),
                        ("ullAvailPhys", ctypes.c_ulonglong),
                        ("ullTotalPageFile", ctypes.c_ulonglong),
                        ("ullAvailPageFile", ctypes.c_ulonglong),
                        ("ullTotalVirtual", ctypes.c_ulonglong),
                        ("ullAvailVirtual", ctypes.c_ulonglong),
                        ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

        status = Status()
        status.dwLength = ctypes.sizeof(Status)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return status.ullAvailPhys / 1e9
    except Exception:  # noqa: BLE001 - advisory only
        return None


def run_one(record, args):
    """Process one clip in whichever process joblib hands it to."""
    try:
        return process(record, _detector(), HeartRateEstimator(), args)
    except Exception as exc:  # noqa: BLE001 - one bad clip must not end the run
        return {"video_id": record.video_id, "subject_id": record.subject_id,
                "reference_pr": record.pulse_rate,
                "note": f"{type(exc).__name__}: {exc}"}


def remove_background(values, reference, rate):
    """Subtract the slow part of the background reference, if it correlates.

    Low-passing first matters: subtracting the raw background injects its own
    broadband noise straight into the pulse band, which measured as a 35-55 %
    rise in power there.
    """
    from scipy import signal as sp

    v = np.asarray(values, float)
    b = np.asarray(reference, float)
    if v.size != b.size or v.size < 32 or not np.isfinite(b).all() or b.std() < 1e-9:
        return v, False
    cutoff = min(0.5, rate / 2.0 * 0.9)
    sos = sp.butter(2, cutoff, btype="low", fs=rate, output="sos")
    slow = sp.sosfiltfilt(sos, b - b.mean())
    if slow.std() < 1e-9 or abs(np.corrcoef(v, slow)[0, 1]) < MIN_BG_CORRELATION:
        return v, False
    design = np.vstack([np.ones_like(slow), slow]).T
    coefficients, *_ = np.linalg.lstsq(design, v, rcond=None)
    return v - design @ coefficients, True


def process(record, detector, estimator, args):
    """One clip -> a row of estimates, or a row saying why there are none."""
    row = {
        "video_id": record.video_id, "subject_id": record.subject_id,
        "cohort": record.cohort, "protocol": record.protocol,
        "lighting": record.lighting, "skin_tone": record.skin_tone,
        "age": record.age, "reference_pr": record.pulse_rate,
    }

    patches = RoiExtractor()
    tracker = DesignatedTargetTracker()
    skin_samples = []
    for frame in VideoFileSource(record.path, max_frames=WARMUP_FRAMES).frames():
        update = tracker.update(detector.detect(frame), frame.timestamp_s,
                                (frame.width, frame.height))
        if update.track is None:
            continue
        geometry = patches.geometry(frame, update.track)
        for roi in (RoiId.LEFT_CHEEK, RoiId.RIGHT_CHEEK):
            x0, y0, x1, y1 = geometry[roi].bbox_xyxy
            skin_samples.append(frame.rgb[y0:y1, x0:x1][geometry[roi].mask])

    if not skin_samples or len(np.vstack(skin_samples)) < SkinModel.MIN_TRAIN:
        row["note"] = "no face during warm-up"
        return row

    model = SkinModel.fit(np.vstack(skin_samples))
    extractor = RoiExtractor(roi_ids=(RoiId.FULL_SKIN,), skin_model=model)
    references = ReferenceExtractor()

    tracker = DesignatedTargetTracker()
    buffer = RoiRingBuffer(window_s=args.window_s, max_gap_s=0.5, max_fps=60.0)
    background, tracked = [], 0
    for frame in VideoFileSource(record.path, max_frames=args.max_frames,
                                 target_fps=args.target_fps).frames():
        detections = detector.detect(frame)
        update = tracker.update(detections, frame.timestamp_s,
                                (frame.width, frame.height))
        if update.track is None:
            continue
        tracked += 1
        buffer.append(extractor.extract(frame, update.track,
                                        motion_px=update.motion_px))
        reference = references.extract(
            frame, update.track, face_boxes=tuple(d.bbox_xywh for d in detections))
        background.append(reference.pooled_mean_rgb()[1])

    if args.select == "calmest":
        window = buffer.calmest_window(args.select_s, require_full=False)
    else:
        window = buffer.window()
    if window is None:
        row["note"] = "no usable window"
        return row
    row["motion_median"] = round(buffer.motion_summary()["median"], 4)

    row.update(frames=tracked, seconds=round(window.duration_s, 1),
               fps=round(window.effective_fps, 2),
               coverage=round(buffer.coverage(), 3))

    # Align the background trace to the samples the buffer actually kept.
    bg = np.asarray(background[-len(window.timestamps_s):], float)

    for name in args.methods:
        candidate = METHODS[name](window, RoiId.FULL_SKIN)
        if candidate.values.size == 0:
            row[f"{name}_raw"] = None
            continue
        result = estimator.estimate(candidate)
        row[f"{name}_raw"] = round(result.value, 2) if result.is_valid else None
        if not result.is_valid:
            row[f"{name}_raw_why"] = result.validity.value

        if bg.size == candidate.values.size:
            corrected, applied = remove_background(
                candidate.values, bg, candidate.metadata.get("rate_hz", 30.0))
            if applied:
                from dataclasses import replace
                fixed = estimator.estimate(replace(candidate, values=corrected))
                row[f"{name}_bg"] = round(fixed.value, 2) if fixed.is_valid else None
                row[f"{name}_bg_applied"] = True
            else:
                row[f"{name}_bg"] = row[f"{name}_raw"]
                row[f"{name}_bg_applied"] = False
    return row


def score_trace(trace, args):
    """Run the methods over a cached trace. No video is touched."""
    from facevitals.buffer import RoiRingBuffer

    buffer = RoiRingBuffer(window_s=args.window_s, max_gap_s=0.5, max_fps=120.0)
    for observation in trace.observations():
        buffer.append(observation)

    row = {"video_id": trace.video_id,
           "subject_id": trace.meta.get("subject_id"),
           "cohort": trace.meta.get("cohort"),
           "protocol": trace.meta.get("protocol"),
           "lighting": trace.meta.get("lighting"),
           "skin_tone": trace.meta.get("skin_tone"),
           "age": trace.meta.get("age"),
           "reference_pr": trace.reference_pr,
           "frames": trace.n_samples,
           "fps": round(trace.effective_fps, 2),
           "coverage": round(buffer.coverage(), 3)}

    if args.select == "calmest":
        window = buffer.calmest_window(args.select_s, require_full=False)
    else:
        window = buffer.window()
    if window is None:
        row["note"] = "no usable window"
        return row
    row["seconds"] = round(window.duration_s, 1)

    roi = RoiId.FULL_SKIN if RoiId.FULL_SKIN in window.roi_ids else window.roi_ids[0]
    background = trace.background_channel()[-window.n_samples:]
    estimator = HeartRateEstimator()

    for name in args.methods:
        candidate = METHODS[name](window, roi)
        if candidate.values.size == 0:
            row[f"{name}_raw"] = None
            continue
        result = estimator.estimate(candidate)
        row[f"{name}_raw"] = round(result.value, 2) if result.is_valid else None
        if background.size == candidate.values.size and np.all(np.isfinite(background)):
            corrected, applied = remove_background(
                candidate.values, background, candidate.metadata.get("rate_hz", 30.0))
            if applied:
                from dataclasses import replace
                fixed = estimator.estimate(replace(candidate, values=corrected))
                row[f"{name}_bg"] = round(fixed.value, 2) if fixed.is_valid else None
            else:
                row[f"{name}_bg"] = row[f"{name}_raw"]
    return row


def report(frame, args):

    reference = frame["reference_pr"].to_numpy(float)
    print(f"\n{'estimator':<14}{'n':>5}{'MAE':>8}{'RMSE':>8}{'bias':>8}"
          f"{'LoA':>18}{'r':>7}{'<5bpm':>8}{'<10bpm':>9}")

    baseline = constant_baseline(reference)
    print(f"{'predict mean':<14}{baseline.n:>5}{baseline.mae:>8.2f}{baseline.rmse:>8.2f}"
          f"{baseline.bias:>8.2f}{'':>18}{'':>7}"
          f"{100 * baseline.within[5.0]:>7.1f}%{100 * baseline.within[10.0]:>8.1f}%")

    for name in args.methods:
        for variant in ("raw", "bg"):
            column = f"{name}_{variant}"
            if column not in frame:
                continue
            result = agreement(frame[column].to_numpy(float), reference)
            if result.n < 3:
                continue
            flag = "" if result.limits_are_valid else "  (limits invalid: trend with magnitude)"
            print(f"{column:<14}{result.n:>5}{result.mae:>8.2f}{result.rmse:>8.2f}"
                  f"{result.bias:>8.2f}"
                  f"{f'{result.loa_lower:.0f} to {result.loa_upper:.0f}':>18}"
                  f"{result.pearson_r:>7.2f}"
                  f"{100 * result.within[5.0]:>7.1f}%{100 * result.within[10.0]:>8.1f}%{flag}")

    best = f"{args.methods[-1]}_bg" if f"{args.methods[-1]}_bg" in frame else f"{args.methods[-1]}_raw"
    subjects = subject_level(frame["subject_id"].to_numpy(),
                             frame[best].to_numpy(float), reference)
    print(f"\nsubject-level ({best}, clips averaged per subject): "
          f"n {subjects.n}, MAE {subjects.mae:.2f}, r {subjects.pearson_r:.2f}")

    for column in ("lighting", "skin_tone", "protocol", "cohort"):
        groups = [g for g in frame[column].dropna().unique()]
        if len(groups) < 2:
            continue
        print(f"\nby {column}:")
        for value in sorted(groups, key=str):
            subset = frame[frame[column] == value]
            if len(subset) < 4:
                continue
            res = agreement(subset[best].to_numpy(float),
                            subset["reference_pr"].to_numpy(float))
            base = constant_baseline(subset["reference_pr"].to_numpy(float))
            print(f"  {value!s:<16} n {res.n:>3}   MAE {res.mae:>6.2f}"
                  f"   r {res.pearson_r:>5.2f}   <5bpm {100 * res.within[5.0]:>5.1f}%"
                  f"   (mean baseline MAE {base.mae:.2f})")


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="E:/SP Cup/dataset")
    parser.add_argument("--out", default="outputs/hr_evaluation.csv")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=600)
    parser.add_argument("--window-s", type=float, default=30.0)
    parser.add_argument("--methods", nargs="+", default=["green", "pos", "chrom"])
    parser.add_argument("--protocol", default=None, help="e.g. Resting")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--from-traces", default=None,
                        help="score cached traces instead of decoding video; "
                             "seconds instead of hours")
    parser.add_argument("--target-fps", type=float, default=None,
                        help="decimate to this rate; 10 matches the official C5 "
                             "condition and cuts the per-frame work accordingly")
    parser.add_argument("--select", choices=["latest", "calmest"], default="latest",
                        help="which stretch of the buffer to measure; 'calmest' "
                             "follows de Haan & Jeanne eq. 17")
    parser.add_argument("--select-s", type=float, default=15.0,
                        help="length of the calmest stretch to select")
    parser.add_argument("--jobs", type=int, default=1,
                        help="clips to process in parallel (each worker holds "
                             "its own detector, about 500 MB)")
    parser.add_argument("--resume", action="store_true",
                        help="skip clips already present in --out")
    parser.add_argument("--report-only", action="store_true",
                        help="re-print the metrics from an existing --out, processing nothing")
    args = parser.parse_args(argv)

    import pandas as pd

    if args.from_traces:
        rows = [score_trace(load_trace(p), args) for p in trace_paths(args.from_traces)]
        frame = pd.DataFrame([r for r in rows if r])
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(args.out, index=False)
        print(f"{len(frame)} traces scored -> {args.out}")
        usable = frame.dropna(subset=["reference_pr"])
        if len(usable) >= 3:
            report(usable, args)
        return 0

    if args.report_only:
        frame = pd.read_csv(args.out)
        report(frame.dropna(subset=["reference_pr"]), args)
        return 0

    records = [r for r in load_records(args.root) if r.pulse_rate is not None]
    if args.protocol:
        records = [r for r in records if r.protocol.lower() == args.protocol.lower()]
    if args.limit and len(records) > args.limit:
        rng = np.random.default_rng(args.seed)
        records = [records[i] for i in
                   sorted(rng.choice(len(records), args.limit, replace=False))]
    done_ids: set[str] = set()
    rows: list[dict] = []
    if args.resume and Path(args.out).is_file():
        existing = pd.read_csv(args.out)
        rows = existing.to_dict("records")
        done_ids = set(existing["video_id"].astype(str))
        records = [r for r in records if r.video_id not in done_ids]
        print(f"resuming: {len(done_ids)} clips already done")

    print(f"{len(records)} clips to process, "
          f"{len({r.subject_id for r in records})} subjects")

    started = time.perf_counter()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    def record_row(row, index):
        rows.append(row)
        # Written after every clip, not at the end: a long run has to survive
        # being interrupted, and these take about a minute each.
        pd.DataFrame(rows).to_csv(args.out, index=False)
        done = ", ".join(f"{m}={row.get(f'{m}_bg', row.get(f'{m}_raw'))}"
                         for m in args.methods)
        print(f"[{index:>3}/{len(records)}] {row['video_id']:<24}"
              f" ref {row.get('reference_pr', float('nan')):>5.0f}"
              f"   {done}{'   ' + row['note'] if 'note' in row else ''}")

    jobs = max(1, args.jobs)
    if jobs > 1:
        # Each worker peaks around 500 MB while decoding. Warn rather than
        # fail: on a machine with little free memory the workers page, and
        # paging is slower than doing the clips one at a time.
        for variable in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                         "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
            os.environ.setdefault(variable, "1")
        free_gb = _free_memory_gb()
        if free_gb is not None and free_gb < 0.8 * jobs:
            print(f"warning: {free_gb:.1f} GB free, {jobs} workers want about "
                  f"{0.8 * jobs:.1f} GB. Expect paging; try --jobs "
                  f"{max(1, int(free_gb / 0.8))} or close other applications.")
    if jobs == 1:
        for i, record in enumerate(records, 1):
            record_row(run_one(record, args), i)
        if _DETECTOR is not None:
            _DETECTOR.close()
    else:
        from joblib import Parallel, delayed
        # Results stream back as they finish rather than arriving in one batch,
        # so the CSV keeps growing and an interrupted run still keeps its work.
        # Unordered: a slow clip must not hold up the ones behind it.
        stream = Parallel(n_jobs=jobs, return_as="generator_unordered",
                          backend="loky")(
            delayed(run_one)(record, args) for record in records)
        for i, row in enumerate(stream, 1):
            record_row(row, i)

    frame = pd.DataFrame(rows)
    frame.to_csv(args.out, index=False)
    elapsed = time.perf_counter() - started
    print(f"\n{len(frame)} clips in {elapsed / 60:.1f} min -> {args.out}")

    usable = frame.dropna(subset=["reference_pr"])
    if len(usable) >= 3:
        report(usable, args)
    return 0


if __name__ == "__main__":
    sys.exit(main())
