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
import sys
import time
from pathlib import Path

import numpy as np

from facevitals.acquisition import VideoFileSource
from facevitals.buffer import RoiRingBuffer
from facevitals.contracts import RoiId
from facevitals.evaluation import agreement, constant_baseline, subject_level
from facevitals.io import load_records
from facevitals.roi import ReferenceExtractor, RoiExtractor, SkinModel
from facevitals.rppg.classical import METHODS
from facevitals.vision import DesignatedTargetTracker, FaceLandmarkerDetector
from facevitals.vitals import HeartRateEstimator

WARMUP_FRAMES = 50
MIN_BG_CORRELATION = 0.3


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
    for frame in VideoFileSource(record.path, max_frames=args.max_frames).frames():
        detections = detector.detect(frame)
        update = tracker.update(detections, frame.timestamp_s,
                                (frame.width, frame.height))
        if update.track is None:
            continue
        tracked += 1
        buffer.append(extractor.extract(frame, update.track))
        reference = references.extract(
            frame, update.track, face_boxes=tuple(d.bbox_xywh for d in detections))
        background.append(reference.pooled_mean_rgb()[1])

    window = buffer.window()
    if window is None:
        row["note"] = "no usable window"
        return row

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
    parser.add_argument("--resume", action="store_true",
                        help="skip clips already present in --out")
    parser.add_argument("--report-only", action="store_true",
                        help="re-print the metrics from an existing --out, processing nothing")
    args = parser.parse_args(argv)

    import pandas as pd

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

    detector = FaceLandmarkerDetector(max_faces=1, input_max_side=320)
    estimator = HeartRateEstimator()
    started = time.perf_counter()
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for i, record in enumerate(records, 1):
        try:
            row = process(record, detector, estimator, args)
        except Exception as exc:  # noqa: BLE001 - one bad clip must not end the run
            row = {"video_id": record.video_id, "subject_id": record.subject_id,
                   "reference_pr": record.pulse_rate,
                   "note": f"{type(exc).__name__}: {exc}"}
        rows.append(row)
        # Written after every clip, not at the end: a long run has to survive
        # being interrupted, and these take about a minute each.
        pd.DataFrame(rows).to_csv(args.out, index=False)
        done = ", ".join(f"{m}={row.get(f'{m}_bg', row.get(f'{m}_raw'))}"
                         for m in args.methods)
        print(f"[{i:>3}/{len(records)}] {record.video_id:<24} ref {record.pulse_rate:>5.0f}"
              f"   {done}{'   ' + row['note'] if 'note' in row else ''}")
    detector.close()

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
