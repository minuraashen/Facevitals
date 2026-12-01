"""Render a clip with the measured ROIs drawn on it.

What is tinted is the set of pixels the statistics were computed from, after
erosion and after the skin model, not the requested polygon. Seeing that
difference is the point: it is how the bindi and vibhuti problems on SRMC_N
were found, and unit tests cannot show it.

    python tools/render_roi.py <clip> <output.mp4> [--full-skin] [--no-skin-model]

Output goes wherever you point it; outputs/ is gitignored, which is where
participant video belongs.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

from facevitals.acquisition import VideoFileSource
from facevitals.buffer import RoiRingBuffer
from facevitals.contracts import ROI_ORDER, RoiId
from facevitals.roi import RoiExtractor, SkinModel
from facevitals.vision import DesignatedTargetTracker, FaceLandmarkerDetector

OUT_W = 960
COLOUR = {
    "forehead": (110, 240, 140),
    "left_cheek": (255, 185, 80),
    "right_cheek": (235, 130, 235),
    "full_skin": (120, 220, 255),
}
INVALID = (70, 70, 235)


def fit_skin_model(clip, detector, extractor, warmup):
    """Fit once on cheek skin, then freeze.

    Fitting once is the point. A classifier re-decided every frame makes the
    measured pixel set vary over time, which on SRMC_N cost 22% more jitter
    than the pixel count alone predicts.
    """
    tracker = DesignatedTargetTracker()
    samples = []
    for frame in VideoFileSource(clip, max_frames=warmup).frames():
        update = tracker.update(
            detector.detect(frame), frame.timestamp_s, (frame.width, frame.height)
        )
        if update.track is None:
            continue
        geometry = extractor.geometry(frame, update.track)
        for roi in (RoiId.LEFT_CHEEK, RoiId.RIGHT_CHEEK):
            x0, y0, x1, y1 = geometry[roi].bbox_xyxy
            samples.append(frame.rgb[y0:y1, x0:x1][geometry[roi].mask])
    if not samples:
        return None
    return SkinModel.fit(np.vstack(samples))


def main(argv=None) -> int:
    import cv2

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("clip")
    parser.add_argument("output")
    parser.add_argument("--full-skin", action="store_true",
                        help="draw the whole-face region instead of the three patches")
    parser.add_argument("--no-skin-model", action="store_true",
                        help="skip the skin model, so marks and shadow stay in")
    parser.add_argument("--warmup", type=int, default=60,
                        help="frames used to fit the skin model")
    parser.add_argument("--max-frames", type=int, default=None)
    args = parser.parse_args(argv)

    rois = (RoiId.FULL_SKIN,) if args.full_skin else ROI_ORDER
    detector = FaceLandmarkerDetector(max_faces=2, input_max_side=320)
    extractor = RoiExtractor(roi_ids=rois)

    model = None
    if not args.no_skin_model:
        model = fit_skin_model(args.clip, detector, RoiExtractor(), args.warmup)
        if model is None:
            print("no face in the warm-up frames; continuing without a skin model")
        else:
            print(f"skin model fitted on {model.n_train} cheek pixels")
            extractor = RoiExtractor(roi_ids=rois, skin_model=model)

    source = VideoFileSource(args.clip, max_frames=args.max_frames)
    tracker = DesignatedTargetTracker()
    buffer = RoiRingBuffer(window_s=20.0, max_gap_s=0.5)

    writer, pending, written = None, [], 0
    started = time.perf_counter()

    for frame in source.frames():
        canvas = cv2.cvtColor(np.array(frame.rgb), cv2.COLOR_RGB2BGR)
        update = tracker.update(
            detector.detect(frame), frame.timestamp_s, (frame.width, frame.height)
        )
        lines = ["no measurement"]

        if update.track is not None:
            observation = extractor.extract(frame, update.track)
            buffer.append(observation)
            overlay = canvas.copy()
            for roi, (bbox, mask) in extractor.measured_masks(frame, update.track).items():
                i = observation.roi_ids.index(roi)
                colour = COLOUR[roi.value] if observation.valid[i] else INVALID
                x0, y0, x1, y1 = bbox
                overlay[y0:y1, x0:x1][mask] = colour
            cv2.addWeighted(overlay, 0.42, canvas, 0.58, 0, canvas)

            lines = []
            for i, roi in enumerate(observation.roi_ids):
                if observation.valid[i]:
                    m = observation.mean_rgb[i]
                    lines.append(
                        f"{roi.value:<11} R{m[0]:6.1f} G{m[1]:6.1f} B{m[2]:6.1f}"
                        f" {observation.valid_pixel_count[i]:>6}px"
                        f" vis {observation.visibility[i]:.2f}"
                    )
                else:
                    lines.append(f"{roi.value:<11} INVALID  vis {observation.visibility[i]:.2f}")

        height, width = canvas.shape[:2]
        canvas = cv2.resize(canvas, (OUT_W, round(height * OUT_W / width)))
        target = update.track.track_id if update.track else "-"
        cv2.putText(canvas, f"t={frame.timestamp_s:6.2f}s  {update.status.value}"
                            f"  target {target}",
                    (16, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (245, 245, 245), 2, cv2.LINE_AA)
        for k, text in enumerate(lines):
            cv2.putText(canvas, text, (16, 54 + k * 22), cv2.FONT_HERSHEY_SIMPLEX,
                        0.48, (230, 230, 230), 1, cv2.LINE_AA)

        # Hold the first frames until the rate can be measured, or the file
        # claims a playback rate the source does not have.
        if writer is None:
            pending.append(canvas)
            fps = source.timing_report().effective_fps
            if len(pending) >= 8 and np.isfinite(fps) and fps > 1:
                Path(args.output).parent.mkdir(parents=True, exist_ok=True)
                writer = cv2.VideoWriter(args.output, cv2.VideoWriter_fourcc(*"mp4v"),
                                         fps, (canvas.shape[1], canvas.shape[0]))
                if not writer.isOpened():
                    print("could not open the video writer", file=sys.stderr)
                    return 1
                for held in pending:
                    writer.write(held)
                    written += 1
                pending.clear()
        else:
            writer.write(canvas)
            written += 1

    if writer is not None:
        writer.release()
    detector.close()

    report = source.timing_report()
    print(f"wrote {written} frames to {args.output}")
    print(f"source : {report.effective_fps:.2f} fps measured, {report.duration_s:.1f} s")
    print(f"buffer : {len(buffer)} samples, {buffer.duration_s:.1f} s, "
          f"coverage {buffer.coverage():.2f}")
    print(f"render : {time.perf_counter() - started:.1f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
