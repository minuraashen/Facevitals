"""Heart-rate app for the chosen method, HR v3 (D90, D92): record first, then show one final heart rate.

    python -m facevitals.apps.hr_app                       # webcam 0: SPACE starts a 30 s recording
    python -m facevitals.apps.hr_app --camera 1 --seconds 40
    python -m facevitals.apps.hr_app --video clip.mp4      # use a whole recorded video instead

Steps: get ready -> recording (countdown) -> processing -> final heart rate, computed once from the whole
recording. While recording, a small "live" value is shown and marked "not final" (``--hide-live`` removes it).
There is no result when the face was out of view for too long or the camera was too slow.

Each frame is reduced to average skin colours as it is recorded, so the face video is neither kept nor saved,
unless ``--save-video face.mp4`` is given. ``--log hr.csv`` writes numbers only.

Keys: SPACE = start / measure again, m = mirror view, q / Esc = quit. Research prototype, not a medical device.
There is no validated signal-quality check yet, so a wrong value is possible when the pulse is weak.
"""

from __future__ import annotations

import argparse
import csv
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from facevitals.hr_v3 import LiveHR
from facevitals.hr_v3.roi import OVAL, REGIONS
from facevitals.hr_v3.video import iter_frames

W, H = 1280, 720
VID = (10, 50, 800, 600)  # x, y, w, h of the video area
PX, PW = 825, 445  # right-hand panel
FACE_TIMEOUT_S = 1.0  # no face for longer: warn, and blank the live value
RECORD_S = 30.0  # D92: shorter recordings were less accurate, 40 s not significantly better
MIN_S, MAX_S = 10.0, 120.0  # one 8 s window plus margin; bounded memory
MIN_FACE_FRAC = 0.8  # engineering limits, not tuned on data
MIN_FPS = 9.0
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


@dataclass
class Session:
    """One measurement: ready -> recording -> processing -> done. No camera or window code here."""

    seconds: float | None = RECORD_S  # None: until the source ends (video file)
    state: str = "ready"
    hr: float | None = None  # the final HR; set only when a completed recording gave a valid result
    problem: str = ""
    live: list = field(default_factory=list)  # (t, bpm), not final
    result: object = None
    view: tuple = (None, None)  # latest analysed frame and its landmarks
    elapsed: float = 0.0
    engine: type = LiveHR
    eng: object = None  # open engine, only while recording

    def start(self) -> None:
        self.close()
        self.__init__(seconds=self.seconds, engine=self.engine)
        self.state, self.eng, self.t0, self.last_face = "recording", self.engine(), None, 0.0

    def close(self) -> None:
        if self.eng is not None:
            self.eng.close()
            self.eng = None

    def push(self, t: float, frame: np.ndarray) -> None:
        self.t0 = t if self.t0 is None else self.t0
        self.elapsed = t - self.t0
        self.eng.push(self.elapsed, frame)
        if self.eng.maybe_update() and self.eng.res is not None and not self.face_lost:
            self.live.append((self.elapsed, float(self.eng.res.hr[-1])))
        if self.eng.emitted:
            ft, fr, lm, _ = self.eng.emitted[-1]
            self.view = (fr, lm)
            self.last_face = ft if lm is not None else self.last_face
            self.eng.emitted.clear()
        if self.seconds is not None and self.elapsed >= self.seconds:
            self.state = "processing"

    @property
    def face_lost(self) -> bool:
        return self.elapsed - self.last_face > FACE_TIMEOUT_S

    @property
    def live_hr(self) -> float | None:
        """Latest live value, only while it is fresh and a face is in view."""
        if self.face_lost or not self.live or self.elapsed - self.live[-1][0] > 2.5:
            return None
        return self.live[-1][1]

    def process(self) -> None:
        """Final HR from the whole recording."""
        self.state = "done"
        res, a = self.eng.finish()
        self.eng = None  # finish() closed it
        n = len(a["t"])
        span = float(a["t"][-1] - a["t"][0]) if n > 1 else 0.0
        if span < MIN_S - 1:
            self.problem = "Recording too short"
        elif (n - 1) / span < MIN_FPS:
            self.problem = f"Camera too slow ({(n - 1) / span:.0f} fps)"
        elif np.isfinite(a["rgb"][:, 0]).all(axis=1).mean() < MIN_FACE_FRAC:
            self.problem = "Face out of view for too long"
        elif res is None or not np.isfinite(res.clip_hr_raw):
            self.problem = "No usable pulse signal"
        else:
            self.result, self.hr = res, float(res.clip_hr_raw)


def render(s: Session, frame, landmarks, mirror=False, show_live=True) -> np.ndarray:
    c = np.full((H, W, 3), BG, np.uint8)
    _text(c, "FaceVitals | heart rate (HR v3)", 12, 32, 0.7, FG, 2)
    if frame is not None:
        _camera_view(c, frame, landmarks, mirror)
    keys = "SPACE start    m mirror    q quit"
    if s.state == "ready":
        _text(c, "Ready", PX, 100, 1.3, FG, 2)
        for i, line in enumerate((f"Press SPACE to record for {s.seconds or 0:.0f} seconds.", "Face the camera, in even light.",
                                  "Keep still and do not talk.", "The heart rate is shown at the end.")):
            _text(c, line, PX, 145 + 30 * i, 0.55, DIM if i else FG)
    elif s.state == "recording":
        keys = "SPACE restart    m mirror    q quit"
        left = f"{max(s.seconds - s.elapsed, 0):.0f} s left" if s.seconds else f"{s.elapsed:.0f} s"
        cv2.circle(c, (PX + 10, 90), 9, RED, -1, cv2.LINE_AA)
        _text(c, f"Recording: {left}", PX + 30, 100, 1.0, FG, 2)
        cv2.rectangle(c, (PX, 125), (PX + PW, 139), PANEL, -1)
        if s.seconds:
            cv2.rectangle(c, (PX, 125), (PX + int(PW * min(s.elapsed / s.seconds, 1)), 139), BLUE, -1)
        _text(c, "No face: look at the camera" if s.face_lost else "Keep still and do not talk", PX, 175, 0.55,
              ORANGE if s.face_lost else FG)
        if show_live:
            v = f"{s.live_hr:.0f} bpm" if s.live_hr is not None else "--"
            _text(c, f"live: {v}  (not final)", PX, 215, 0.5, DIM)
    elif s.state == "processing":
        keys = ""
        _text(c, "Processing...", PX, 100, 1.3, FG, 2)
        _text(c, "Computing the heart rate from the whole recording.", PX, 145, 0.5, DIM)
    elif s.hr is None:
        keys = "SPACE try again    q quit"
        _text(c, "No result", PX, 100, 1.3, ORANGE, 2)
        _text(c, s.problem, PX, 145, 0.6)
        _text(c, "Press SPACE to try again.", PX, 175, 0.55, DIM)
    else:
        keys = "SPACE measure again    q quit"
        big, r = f"{s.hr:.0f}", s.result
        _text(c, "Final heart rate", PX, 62, 0.6, DIM)
        _text(c, big, PX, 135, 2.6, GREEN, 6)
        (tw, _), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 2.6, 6)
        _text(c, "bpm", PX + tw + 14, 135, 0.8, DIM, 2)
        _text(c, f"from a {s.elapsed:.0f} s recording", PX, 165, 0.5, DIM)
        k = r.bvp_t >= r.bvp_t[-1] - 10
        _plot(c, 180, "pulse signal, last 10 s", r.bvp_t[k], r.bvp[k], BLUE)
        _plot(c, 330, "average spectrum (40-180 bpm), red = final", r.grid, np.mean(r.window_spectra, axis=0),
              GREEN, marker=s.hr)
        _plot(c, 480, "heart rate during the recording (bpm)", r.t, r.hr, ORANGE, (40, 180))
    _text(c, keys, 12, H - 40, 0.5, DIM)
    _text(c, "Research prototype - not a medical device", 12, H - 16, 0.5, (110, 110, 200))
    return c


def open_camera(index: int):
    """An open capture asking for 720p at 30 fps, or None."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    for prop, v in ((cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720), (cv2.CAP_PROP_FPS, 30)):
        cap.set(prop, v)
    return cap


def camera_frames(index: int):
    cap = open_camera(index)
    if cap is None:
        raise SystemExit(f"cannot open camera {index}: try another --camera number, or allow camera access for "
                         "your terminal (System Settings > Privacy & Security > Camera)")
    t0 = time.perf_counter()
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            yield time.perf_counter() - t0, f
    finally:
        cap.release()


def report(s: Session) -> None:
    print(f"no result: {s.problem}" if s.hr is None
          else f"FINAL heart rate: {s.hr:.1f} bpm (from a {s.elapsed:.0f} s recording)", flush=True)


def run(frames, s: Session, *, autostart=False, show=True, mirror=False, show_live=True,
        save: Path | None = None) -> Session:
    """Drive a session from (t, BGR frame) pairs until the user quits (or, without a window, one result)."""
    writer, frame = None, None

    def draw(wait_ms: int) -> int:
        fr, lm = s.view if s.state != "ready" and s.view[0] is not None else (frame, None)
        cv2.imshow("FaceVitals", render(s, fr, lm, mirror, show_live))
        return cv2.waitKey(wait_ms) & 0xFF

    def finish() -> None:
        s.state = "processing"
        if show:
            draw(1)
        s.process()
        report(s)

    if autostart:
        s.start()
    quit_ = False
    try:
        for t, frame in frames:
            if s.state == "recording":
                if save is not None:
                    if writer is None:
                        writer = cv2.VideoWriter(str(save), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, frame.shape[1::-1])
                    writer.write(frame)
                s.push(t, frame)
                if s.state == "processing":
                    finish()
            if not show:
                if s.state == "done":
                    break
                continue
            key = draw(1)
            if quit_ := key in (ord("q"), 27):
                break
            if key == ord(" "):
                if writer is not None:
                    writer.release()
                    writer = None  # a new recording replaces the saved video
                s.start()
            elif key == ord("m"):
                mirror = not mirror
        if s.state == "recording" and not quit_:  # the source ended: a video file, or the camera stopped
            finish()
            if show:
                draw(0)
    finally:
        s.close()
        if writer is not None:
            writer.release()
        if show:
            cv2.destroyAllWindows()
    return s


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    src.add_argument("--video", type=Path, help="recorded video instead of the camera (the whole file is used)")
    p.add_argument("--seconds", type=float, default=RECORD_S, help="camera recording length (default 30)")
    p.add_argument("--hide-live", action="store_true", help="do not show the small live value while recording")
    p.add_argument("--log", type=Path, help="save the HR numbers of the last recording to a CSV")
    p.add_argument("--save-video", type=Path, help="also save the camera recording (contains your face)")
    p.add_argument("--no-display", action="store_true", help="no window: record once, print the result")
    a = p.parse_args(argv)
    if not MIN_S <= a.seconds <= MAX_S:
        p.error(f"--seconds must be between {MIN_S:.0f} and {MAX_S:.0f}")
    s = Session(seconds=None if a.video else a.seconds)
    frames = iter_frames(str(a.video)) if a.video else camera_frames(a.camera)
    run(frames, s, autostart=bool(a.video) or a.no_display, show=not a.no_display, mirror=not a.video,
        show_live=not a.hide_live, save=None if a.video else a.save_video)
    if a.log and s.state == "done":
        with a.log.open("w", newline="") as fh:
            w = csv.writer(fh)
            w.writerow(["kind", "time_s", "hr_bpm"])
            w.writerows(["live", f"{t:.1f}", f"{v:.1f}"] for t, v in s.live)
            w.writerow(["final", f"{s.elapsed:.1f}", "" if s.hr is None else f"{s.hr:.1f}"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
