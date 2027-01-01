"""One recording, whatever the HR method: ready -> recording -> processing -> done. Used by ``hr_web`` and ``hr_app``."""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

FACE_TIMEOUT_S = 1.0  # no face for longer: warn, and blank the live value
RECORD_S = 30.0  # D92: shorter recordings were less accurate, 40 s not significantly better
MIN_S, MAX_S = 10.0, 120.0  # one 8 s window plus margin (a method can ask for more, ``min_s``); bounded memory
MIN_FACE_FRAC = 0.8  # engineering limits, not tuned on data
MIN_FPS = 9.0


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
    engine: type | None = None  # the HR method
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
        shortest, needs = getattr(self.eng, "min_s", MIN_S), getattr(self.eng, "min_fps", 0.0)
        res, a = self.eng.finish()
        self.eng = None  # finish() closed it
        n = len(a["t"])
        span = float(a["t"][-1] - a["t"][0]) if n > 1 else 0.0
        if span < shortest - 1:
            self.problem = "Recording too short"
        elif (n - 1) / span < MIN_FPS:
            self.problem = f"Camera too slow ({(n - 1) / span:.0f} fps)"
        elif slowest_fps(a["t"]) < needs:
            self.problem = f"Camera too slow ({slowest_fps(a['t']):.0f} fps)"
        elif np.isfinite(a["rgb"][:, 0]).all(axis=1).mean() < MIN_FACE_FRAC:
            self.problem = "Face out of view for too long"
        elif res is None or not np.isfinite(res.clip_hr_raw):
            self.problem = "No usable pulse signal"
        elif not getattr(res, "sure", True):  # the method itself does not trust its result (D112, D115)
            self.problem = "Not sure, please record again"
        else:
            self.result, self.hr = res, float(res.clip_hr_raw)


def slowest_fps(t: np.ndarray, seconds: float = 10.0) -> float:
    """Pictures per second in the slowest ``seconds`` of a recording (0 if it is shorter than that)."""
    count = np.arange(t.size) - np.searchsorted(t, t - seconds - 1e-9)
    whole = t - t[0] >= seconds - 1e-9
    return float(count[whole].min() / seconds) if whole.any() else 0.0


def open_camera(index: int):
    """An open capture asking for 720p at 30 fps, or None."""
    cap = cv2.VideoCapture(index)
    if not cap.isOpened():
        cap.release()
        return None
    for prop, v in ((cv2.CAP_PROP_FRAME_WIDTH, 1280), (cv2.CAP_PROP_FRAME_HEIGHT, 720), (cv2.CAP_PROP_FPS, 30)):
        cap.set(prop, v)
    return cap


def report(s: Session) -> None:
    print(f"no result: {s.problem}" if s.hr is None
          else f"FINAL heart rate: {s.hr:.1f} bpm (from a {s.elapsed:.0f} s recording)", flush=True)
