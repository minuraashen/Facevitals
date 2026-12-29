"""Heart-rate app for the chosen method, HR v3 (D90): webcam or recorded video.

    python -m facevitals.apps.hr_app                       # webcam 0, until q is pressed
    python -m facevitals.apps.hr_app --camera 1 --seconds 60
    python -m facevitals.apps.hr_app --video clip.mp4

The first value appears after about 8.5 s, then every second from the latest 8 s window. At the end one HR for
the whole session is shown and printed. The number is blanked when no face is seen. Nothing is saved unless asked:
``--log hr.csv`` writes numbers only, ``--save-video face.mp4`` writes the camera video.

Keys: q / Esc = stop, m = mirror view. Research prototype, not a medical device. There is no validated
signal-quality check yet, so a value can be shown even when the pulse is too weak to trust.
"""

from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import cv2
import numpy as np

from facevitals.hr_v3 import LiveHR
from facevitals.hr_v3.roi import OVAL, REGIONS
from facevitals.hr_v3.video import iter_frames

W, H = 1280, 720
VID = (10, 50, 800, 600)  # x, y, w, h of the video area
PX, PW = 825, 445  # right-hand panel
FACE_TIMEOUT_S = 1.0  # no face for longer: the HR is blanked
BG, PANEL, FG, DIM = (24, 24, 28), (38, 38, 44), (235, 235, 235), (150, 150, 150)
GREEN, ORANGE, BLUE, RED = (80, 200, 80), (60, 170, 255), (255, 180, 60), (60, 60, 255)


def _text(img, s, x, y, scale=0.5, color=FG, thick=1):
    cv2.putText(img, s, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def _plot(img, y0, title, x, y, color, ylim=None, marker=None):
    h = 140
    cv2.rectangle(img, (PX, y0), (PX + PW, y0 + h), PANEL, -1)
    _text(img, title, PX + 6, y0 + 16, 0.45, DIM)
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.size < 2:
        return
    lo, hi = ylim or (float(y.min()), float(y.max()))
    span, dx = max(hi - lo, 1e-9), max(x[-1] - x[0], 1e-9)
    if ylim:
        _text(img, f"{hi:g}", PX + PW - 30, y0 + 30, 0.35, DIM)
        _text(img, f"{lo:g}", PX + PW - 30, y0 + h - 8, 0.35, DIM)
    xs = PX + 4 + (x - x[0]) / dx * (PW - 8)
    ys = y0 + h - 6 - (np.clip(y, lo, hi) - lo) / span * (h - 28)
    cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, color, 1, cv2.LINE_AA)
    if marker is not None:
        mx = int(PX + 4 + (marker - x[0]) / dx * (PW - 8))
        cv2.line(img, (mx, y0 + 22), (mx, y0 + h - 4), RED, 1)


def _camera_view(canvas, frame, landmarks, mirror):
    x0, y0, w, h = VID
    img = frame.copy()
    if landmarks is not None:
        p = np.asarray(landmarks).astype(np.int32)
        cv2.polylines(img, [p[OVAL]], True, GREEN, 2, cv2.LINE_AA)
        for idx in REGIONS.values():
            cv2.polylines(img, [p[idx]], True, ORANGE, 1, cv2.LINE_AA)
    if mirror:
        img = cv2.flip(img, 1)  # display only
    s = min(w / img.shape[1], h / img.shape[0])
    dw, dh = int(img.shape[1] * s), int(img.shape[0] * s)
    ox, oy = x0 + (w - dw) // 2, y0 + (h - dh) // 2
    canvas[oy:oy + dh, ox:ox + dw] = cv2.resize(img, (dw, dh), interpolation=cv2.INTER_AREA)


def status(warmup_s: float, no_face_s: float, hr: float | None) -> tuple[str, str]:
    """(big text, message) for the live view; an HR only while a face is being measured."""
    if no_face_s > FACE_TIMEOUT_S:
        return "--", "No face: look at the camera"
    if warmup_s > 0:
        return "--", f"Warming up: {warmup_s:.0f} s, keep still"
    if hr is None:
        return "--", "No usable signal yet, keep still"
    return f"{hr:.0f}", "Live heart rate (latest 8 s)"


def render(frame, landmarks, big, message, res, history, footer, mirror=False) -> np.ndarray:
    c = np.full((H, W, 3), BG, np.uint8)
    _text(c, "FaceVitals | heart rate (HR v3)", 12, 32, 0.7, FG, 2)
    if frame is not None:
        _camera_view(c, frame, landmarks, mirror)
    _text(c, big, PX, 125, 2.4, GREEN if big != "--" else DIM, 5)
    (tw, _), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 2.4, 5)
    _text(c, "bpm", PX + tw + 14, 125, 0.8, DIM, 2)
    _text(c, message, PX, 160, 0.55, FG if big != "--" else ORANGE)
    k = res.bvp_t >= res.bvp_t[-1] - 10 if res is not None else None
    _plot(c, 180, "pulse signal, last 10 s", res.bvp_t[k] if res is not None else [],
          res.bvp[k] if res is not None else [], BLUE)
    _plot(c, 330, "spectrum of the latest 8 s (40-180 bpm), red = heart rate", res.grid if res is not None else [],
          res.window_spectra[-1] if res is not None else [], GREEN, marker=res.hr[-1] if res is not None else None)
    _plot(c, 480, "heart rate over time (bpm)", [t for t, _ in history], [v for _, v in history], ORANGE, (40, 180))
    _text(c, footer, 12, H - 40, 0.5, DIM)
    _text(c, "Research prototype - not a medical device", 12, H - 16, 0.5, (110, 110, 200))
    return c


def camera_frames(index: int, seconds: float, save: Path | None):
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        raise SystemExit(f"cannot open camera {index}: try another --camera number, or allow camera access for "
                         "your terminal (System Settings > Privacy & Security > Camera)")
    for prop, v in ((cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720), (cv2.CAP_PROP_FPS, 30)):
        cap.set(prop, v)
    writer, t0 = None, time.perf_counter()
    try:
        while True:
            ok, f = cap.read()
            t = time.perf_counter() - t0
            if not ok or (seconds and t > seconds):
                break
            if save is not None:
                if writer is None:
                    writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, f.shape[1::-1])
                writer.write(f)
            yield t, f
    finally:
        cap.release()
        if writer is not None:
            writer.release()


def run(frames, *, realtime: bool = False, show: bool = True, mirror: bool = False):
    """Feed (t, BGR frame) pairs through the engine. Returns (engine, final result or None, live values)."""
    eng = LiveHR()
    live: list[tuple[float, float]] = []
    last_face, wall0 = 0.0, time.perf_counter()
    view = (None, None)
    for n, (t, frame) in enumerate(frames, 1):
        if realtime and (lag := t - (time.perf_counter() - wall0)) > 0:
            time.sleep(lag)
        eng.push(t, frame)
        updated = eng.maybe_update()
        if eng.emitted:
            ft, fr, lm, _ = eng.emitted[-1]
            view = (fr, lm)
            last_face = ft if lm is not None else last_face
            eng.emitted.clear()
        hr = float(eng.res.hr[-1]) if eng.res is not None else None
        big, message = status(eng.warmup_left_s(), t - last_face, hr)
        if updated and big != "--":
            live.append((t, hr))
        if show:
            fps = n / max(time.perf_counter() - wall0, 1e-6)
            res = eng.res if big != "--" else None
            cv2.imshow("FaceVitals", render(*view, big, message, res, live, f"{t:5.1f} s   {fps:4.1f} fps   "
                                            "keys: q stop, m mirror", mirror))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord("m"):
                mirror = not mirror
    final, _ = eng.finish()
    if show and view[0] is not None:
        big = f"{final.clip_hr_raw:.0f}" if final is not None else "--"
        message = "Heart rate for the whole session" if final is not None else "No result: face seen for too short a time"
        cv2.imshow("FaceVitals", render(*view, big, message, final, live, "done: press any key to close", mirror))
        cv2.waitKey(0)
    if show:
        cv2.destroyAllWindows()
    return eng, final, live


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    src.add_argument("--video", type=Path, help="recorded video instead of the camera")
    p.add_argument("--seconds", type=float, default=0.0, help="camera session length; 0 = until q (default)")
    p.add_argument("--log", type=Path, help="save the live HR values to a CSV (numbers only)")
    p.add_argument("--save-video", type=Path, help="also save the camera video (contains your face)")
    p.add_argument("--no-display", action="store_true", help="no window (testing)")
    a = p.parse_args(argv)
    if a.no_display and not a.video and not a.seconds:
        p.error("--no-display with a camera needs --seconds")
    frames = iter_frames(str(a.video)) if a.video else camera_frames(a.camera, a.seconds, a.save_video)
    _, final, live = run(frames, realtime=bool(a.video) and not a.no_display, show=not a.no_display,
                         mirror=not a.video)
    if a.log:
        with a.log.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["time_s", "hr_bpm"])
            w.writerows([f"{t:.1f}", f"{v:.1f}"] for t, v in live)
    print("no result: face seen for too short a time" if final is None
          else f"heart rate for the whole session: {final.clip_hr_raw:.1f} bpm ({len(live)} live values)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
