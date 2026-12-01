"""Live face-detection viewer for checking detectors by eye (local use only; nothing is saved).

Examples::

    python -m facevitals.vision.demo --detector yunet                    # webcam 0
    python -m facevitals.vision.demo --detector all --source path/to/clip.mp4
    python -m facevitals.vision.demo --detector haar --low-light         # simulated C1
    python -m facevitals.vision.demo --detector mediapipe --c4 qvga      # simulated C4
    python -m facevitals.vision.demo --track kalman                      # C3: IDs + target
    python -m facevitals.vision.demo --track klt --detect-every 3

Each detector's boxes are drawn in its own colour (Haar blue, YuNet orange, MediaPipe aqua)
with score and keypoints; the overlay shows detect time (rolling median ms) per detector.
Keys: ``q``/Esc quit, space pause, ``1`` Haar, ``2`` YuNet, ``3`` MediaPipe, ``a`` all.

Tracking mode (``--track``): every confirmed track gets a thin box with its ID, the designated
target a thick white box. The top line shows the target state (searching / locked / lost) and
reason. Click a face to designate it as the target (operator selection); ``r`` resets.
"""

from __future__ import annotations

import argparse
import statistics
import sys
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np

from facevitals.acquisition import CameraSource, VideoFileSource
from facevitals.degradation.simulate import low_light, resize_c4
from facevitals.vision.detectors import DETECTORS, create_detector
from facevitals.vision.frontend import FaceFrontend
from facevitals.vision.target import TargetSelector
from facevitals.vision.tracking import TRACKERS, create_tracker

COLORS_BGR = {"haar": (224, 125, 37), "yunet": (48, 114, 244), "mediapipe": (148, 184, 0)}
KEYS = {ord("1"): ["haar"], ord("2"): ["yunet"], ord("3"): ["mediapipe"], ord("a"): list(DETECTORS)}


def _draw(bgr: np.ndarray, name: str, found, scale: float) -> None:
    color = COLORS_BGR[name]
    for d in found:
        x, y, w, h = (v * scale for v in d.bbox_xywh)
        cv2.rectangle(bgr, (round(x), round(y)), (round(x + w), round(y + h)), color, 2)
        cv2.putText(bgr, f"{name} {d.score:.2f}", (round(x), max(14, round(y) - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, color, 1, cv2.LINE_AA)
        if d.keypoints_xy is not None:
            for kx, ky in d.keypoints_xy * scale:
                cv2.circle(bgr, (round(kx), round(ky)), 3, color, -1)


def _open_source(a):
    return (CameraSource(int(a.source), width=1280, height=720, fps=30) if a.source.isdigit()
            else VideoFileSource(Path(a.source)))


def _track_loop(a) -> int:
    name = "mediapipe" if a.detector == "all" else a.detector
    fe = FaceFrontend(create_detector(name, a.max_side), create_tracker(a.track), TargetSelector(),
                      a.detect_every)
    title = f"FaceVitals tracking: {a.track} + {name} (click = designate, r = reset, q = quit)"
    state = {"click": None}
    cv2.namedWindow(title)
    cv2.setMouseCallback(title, lambda ev, x, y, *_: state.update(click=(x, y)) if ev == cv2.EVENT_LBUTTONDOWN else None)
    times = deque(maxlen=30)
    rng = np.random.default_rng(0)
    paused = False
    with _open_source(a) as src:
        for frame in src:
            if a.c4 or a.low_light:
                rgb = resize_c4(frame.rgb, a.c4)[0] if a.c4 else frame.rgb
                rgb = low_light(rgb, rng=rng) if a.low_light else rgb
                frame = type(frame)(rgb=rgb, timestamp_s=frame.timestamp_s,
                                    sequence_id=frame.sequence_id, source_id=frame.source_id)
            t = time.perf_counter()
            r = fe.process(frame)
            times.append((time.perf_counter() - t) * 1e3)
            scale = a.display_width / frame.width
            bgr = cv2.cvtColor(cv2.resize(frame.rgb, (a.display_width, round(frame.height * scale))),
                               cv2.COLOR_RGB2BGR)
            if state["click"] is not None:
                cx, cy = (v / scale for v in state["click"])
                for tr in r.tracks:
                    x, y, w, h = tr.bbox_xywh
                    if x <= cx <= x + w and y <= cy <= y + h:
                        fe.selector.designate(tr.track_id)
                state["click"] = None
            for tr in r.tracks:
                x, y, w, h = (v * scale for v in tr.bbox_xywh)
                color = (255, 255, 255) if tr.is_designated_target else COLORS_BGR.get(name, (0, 200, 255))
                cv2.rectangle(bgr, (round(x), round(y)), (round(x + w), round(y + h)), color,
                              4 if tr.is_designated_target else 1)
                label = f"TARGET id {tr.track_id}" if tr.is_designated_target else f"id {tr.track_id}"
                cv2.putText(bgr, label, (round(x), max(14, round(y) - 6)), cv2.FONT_HERSHEY_SIMPLEX,
                            0.6, color, 2, cv2.LINE_AA)
            src_note = "" if r.detector_ran else " (flow)"
            cv2.putText(bgr, f"{r.target_state.value}: {r.target_reason}  target={r.target_id}  "
                        f"epoch={r.target_epoch}  {statistics.median(times):.1f} ms{src_note}",
                        (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.imshow(title, bgr)
            while True:
                key = cv2.waitKey(0 if paused else 1) & 0xFF
                if key in (ord("q"), 27):
                    cv2.destroyAllWindows()
                    return 0
                if key == ord(" "):
                    paused = not paused
                if key == ord("r"):
                    fe.reset()
                if not paused:
                    break
    cv2.destroyAllWindows()
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Live face-detection viewer.")
    p.add_argument("--detector", default="all", choices=[*DETECTORS, "all"])
    p.add_argument("--source", default="0", help="camera index or video file path")
    p.add_argument("--max-side", type=int, default=320, help="detector input long side (px)")
    p.add_argument("--low-light", action="store_true", help="simulate C1 (gain 1/6 + Poisson noise)")
    p.add_argument("--c4", choices=["vga", "qvga"], help="simulate C4 downscale")
    p.add_argument("--display-width", type=int, default=960)
    p.add_argument("--track", choices=sorted(TRACKERS), help="tracking + designated target mode")
    p.add_argument("--detect-every", type=int, default=1, help="tracking mode: run detector every N frames")
    a = p.parse_args(argv)
    if a.track:
        return _track_loop(a)

    detectors = {n: create_detector(n, a.max_side) for n in DETECTORS}
    active = list(DETECTORS) if a.detector == "all" else [a.detector]
    times = {n: deque(maxlen=30) for n in DETECTORS}
    rng = np.random.default_rng(0)
    src = _open_source(a)
    title = "FaceVitals detector demo (q to quit)"
    paused = False
    with src:
        for frame in src:
            rgb = frame.rgb
            if a.c4:
                rgb, _ = resize_c4(rgb, a.c4)
            if a.low_light:
                rgb = low_light(rgb, rng=rng)
            results = {}
            for n in active:
                t = time.perf_counter()
                found = detectors[n].detect(rgb)
                times[n].append((time.perf_counter() - t) * 1e3)
                results[n] = [d for d in found if d.score >= detectors[n].default_threshold]
            scale = a.display_width / rgb.shape[1]
            bgr = cv2.cvtColor(cv2.resize(rgb, (a.display_width, round(rgb.shape[0] * scale))),
                               cv2.COLOR_RGB2BGR)
            for n, found in results.items():
                _draw(bgr, n, found, scale)
            y = 22
            for n in active:
                ms = statistics.median(times[n])
                cv2.putText(bgr, f"{n}: {len(results[n])} face(s), {ms:.1f} ms", (10, y),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.6, COLORS_BGR[n], 2, cv2.LINE_AA)
                y += 24
            info = f"{rgb.shape[1]}x{rgb.shape[0]} t={frame.timestamp_s:.1f}s" + (
                " C1" if a.low_light else "") + (f" C4-{a.c4}" if a.c4 else "")
            cv2.putText(bgr, info, (10, bgr.shape[0] - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                        (255, 255, 255), 1, cv2.LINE_AA)
            cv2.imshow(title, bgr)
            while True:
                key = cv2.waitKey(0 if paused else 1) & 0xFF
                if key in (ord("q"), 27):
                    cv2.destroyAllWindows()
                    return 0
                if key == ord(" "):
                    paused = not paused
                if key in KEYS:
                    active = KEYS[key]
                if not paused:
                    break
    cv2.destroyAllWindows()
    for n in DETECTORS:
        if times[n]:
            print(f"{n}: median {statistics.median(times[n]):.1f} ms (last {len(times[n])} frames)",
                  file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
