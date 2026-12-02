"""Extract per-clip ROI traces once, so later experiments cost seconds.

    python tools/extract_traces.py --root "E:/SP Cup/dataset" --out outputs/traces

Decode, landmarks and ROI extraction are about 50 ms a frame; everything after
is under a millisecond. Running the first to answer a question about the
second is what makes each experiment take an hour. This does the expensive
part once.

Resumable: a clip whose trace already exists is skipped, so an interrupted run
costs nothing. Traces hold raw channel means, the validity mask, the
background reference and the motion measurement, with the reference pulse rate
and a pseudonymous subject ID. No names, wards or diagnoses.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from facevitals.acquisition import VideoFileSource
from facevitals.contracts import ROI_ORDER, RoiId
from facevitals.io import load_records
from facevitals.io.traces import Trace, save_trace
from facevitals.roi import ReferenceExtractor, RoiExtractor, SkinModel
from facevitals.vision import DesignatedTargetTracker, FaceLandmarkerDetector

WARMUP_FRAMES = 50
_DETECTOR = None


def detector():
    global _DETECTOR
    if _DETECTOR is None:
        try:
            import cv2
            cv2.setNumThreads(1)
        except Exception as exc:  # noqa: BLE001 - thread tuning is best effort
            print(f"could not limit OpenCV threads: {exc}")
        _DETECTOR = FaceLandmarkerDetector(max_faces=1, input_max_side=320)
    return _DETECTOR


def fit_skin_model(record, args):
    """Fit on cheek skin from the opening frames, then freeze it."""
    patches = RoiExtractor()
    tracker = DesignatedTargetTracker()
    samples = []
    source = VideoFileSource(record.path, max_frames=WARMUP_FRAMES,
                             target_fps=args.target_fps)
    for frame in source.frames():
        update = tracker.update(detector().detect(frame), frame.timestamp_s,
                                (frame.width, frame.height))
        if update.track is None:
            continue
        geometry = patches.geometry(frame, update.track)
        for roi in (RoiId.LEFT_CHEEK, RoiId.RIGHT_CHEEK):
            x0, y0, x1, y1 = geometry[roi].bbox_xyxy
            samples.append(frame.rgb[y0:y1, x0:x1][geometry[roi].mask])
    if not samples:
        return None
    stacked = np.vstack(samples)
    if len(stacked) < SkinModel.MIN_TRAIN:
        return None
    return SkinModel.fit(stacked)


def extract(record, args) -> Trace | None:
    """One clip -> one trace, or None when no face could be tracked."""
    model = fit_skin_model(record, args)
    if model is None:
        return None

    roi_ids = (*ROI_ORDER, RoiId.FULL_SKIN) if args.all_rois else (RoiId.FULL_SKIN,)
    extractor = RoiExtractor(roi_ids=roi_ids, skin_model=model)
    references = ReferenceExtractor()
    tracker = DesignatedTargetTracker()

    times, means, valids, motions, backgrounds = [], [], [], [], []
    read = 0
    source = VideoFileSource(record.path, max_frames=args.max_frames,
                             target_fps=args.target_fps)
    for frame in source.frames():
        read += 1
        detections = detector().detect(frame)
        update = tracker.update(detections, frame.timestamp_s,
                                (frame.width, frame.height))
        if update.track is None:
            continue
        observation = extractor.extract(frame, update.track,
                                        motion_px=update.motion_px)
        reference = references.extract(
            frame, update.track, face_boxes=tuple(d.bbox_xywh for d in detections))

        times.append(observation.timestamp_s)
        means.append(observation.mean_rgb)
        valids.append(observation.valid)
        motions.append(np.nan if update.motion_px is None else update.motion_px)
        backgrounds.append(reference.pooled_mean_rgb()
                           if reference.any_valid else np.full(3, np.nan))

    if len(times) < 10:
        return None

    report = source.timing_report()
    return Trace(
        video_id=record.video_id,
        roi_ids=roi_ids,
        timestamps_s=np.asarray(times, float),
        mean_rgb=np.stack(means),
        valid=np.stack(valids),
        motion_px=np.asarray(motions, float),
        background_rgb=np.stack(backgrounds),
        meta={
            "subject_id": record.subject_id, "cohort": record.cohort,
            "protocol": record.protocol, "lighting": record.lighting,
            "skin_tone": record.skin_tone or "", "age": record.age,
            "reference_pr": record.pulse_rate, "spo2": record.spo2,
            "frames_read": read, "frames_tracked": len(times),
            "source_fps": report.effective_fps,
            "measured_timestamps": report.uses_measured_timestamps,
            "target_fps": args.target_fps or 0.0,
            "skin_model_n": model.n_train,
        },
    )


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="E:/SP Cup/dataset")
    parser.add_argument("--out", default="outputs/traces")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--max-frames", type=int, default=None,
                        help="default is the whole clip; traces are cheap to store")
    parser.add_argument("--target-fps", type=float, default=None,
                        help="decimate before extracting, e.g. 10 for the C5 rate")
    parser.add_argument("--protocol", default=None)
    parser.add_argument("--all-rois", action="store_true",
                        help="store the three patches alongside the full-skin region")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args(argv)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    records = [r for r in load_records(args.root) if r.pulse_rate is not None]
    if args.protocol:
        records = [r for r in records if r.protocol.lower() == args.protocol.lower()]
    if args.limit and len(records) > args.limit:
        rng = np.random.default_rng(args.seed)
        records = [records[i] for i in
                   sorted(rng.choice(len(records), args.limit, replace=False))]

    pending = [r for r in records
               if args.overwrite or not (out / f"{r.video_id}.npz").is_file()]
    print(f"{len(records)} clips, {len(records) - len(pending)} already extracted, "
          f"{len(pending)} to do")

    started, written, skipped = time.perf_counter(), 0, 0
    for i, record in enumerate(pending, 1):
        try:
            trace = extract(record, args)
        except Exception as exc:  # noqa: BLE001 - one bad clip must not end the run
            print(f"[{i:>3}/{len(pending)}] {record.video_id:<24} FAILED "
                  f"{type(exc).__name__}: {exc}")
            skipped += 1
            continue
        if trace is None:
            print(f"[{i:>3}/{len(pending)}] {record.video_id:<24} no face tracked")
            skipped += 1
            continue
        path = save_trace(out / f"{record.video_id}.npz", trace)
        written += 1
        elapsed = time.perf_counter() - started
        rate = elapsed / i
        print(f"[{i:>3}/{len(pending)}] {record.video_id:<24} "
              f"{trace.n_samples:>4} samples  {trace.effective_fps:5.2f} fps  "
              f"{path.stat().st_size / 1024:5.0f} KB  "
              f"eta {rate * (len(pending) - i) / 60:5.1f} min")

    if _DETECTOR is not None:
        _DETECTOR.close()
    total = sum(p.stat().st_size for p in out.glob("*.npz")) / 1e6
    print(f"\n{written} written, {skipped} skipped, "
          f"{time.perf_counter() - started:.0f} s, {total:.1f} MB in {out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
