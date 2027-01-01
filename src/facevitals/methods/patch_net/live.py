"""The patch network frame by frame, with the interface the recording app expects (``apps.session.Session``; D115).

The small live values, "(not final)", are those of F1+, because the network needs a recording of at least 30 s. The final
heart rate comes from the network alone. Only average colours and the head position of each frame are kept, no images.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.interpolate import CubicSpline

from facevitals.contracts import Frame
from facevitals.methods.f1_plus.core import F1Plus, f1_config
from facevitals.methods.f1_plus.movement import movement_features
from facevitals.methods.patch_net.core import COLUMNS, PATCHES, SECONDS, PatchHR, face_grid
from facevitals.runtime.pipeline import FrontendStage

__all__ = ["LiveResult", "PatchNetEngine"]


@dataclass(frozen=True)
class LiveResult:
    clip_hr_raw: float  # heart rate of everything recorded so far (bpm)
    t: np.ndarray       # time of each 1 s update
    hr: np.ndarray      # tracked heart rate at those times
    bvp_t: np.ndarray   # pulse signal, for display
    bvp: np.ndarray
    sure: bool = True   # False: do not show this heart rate
    how_sure: float | None = None  # only for the final result


class PatchNetEngine:
    min_s = float(SECONDS)  # a shorter recording gives no result
    min_fps = 19.5  # 20 pictures per second, with a little room, in every 10 s: below that, lamp flicker can look like a pulse

    def __init__(self) -> None:
        cfg = f1_config()  # the face pass of the tests
        self.net, self.front, self.live = PatchHR(), FrontendStage.from_config(cfg), F1Plus(cfg)
        self.emitted: list[tuple] = []  # (t, BGR frame, landmarks or None, None) since the last display
        self.res: LiveResult | None = None  # the latest live value
        self._t: list[float] = []
        self._rows: list[np.ndarray] = []
        self._person: list[int] = []
        self._new = False

    def push(self, t: float, frame: np.ndarray) -> None:
        """``frame``: BGR image as OpenCV gives it; ``t``: seconds since the recording began."""
        f = Frame.from_bgr(frame, t, len(self._t), "app")
        r, rec = self.front.process(f)
        self._new |= self.live.push(rec)
        rgb, landmarks = np.asarray(f.rgb), None if r.target is None else r.target.landmarks_xy
        self._t.append(t)
        self._rows.append(np.concatenate([face_grid(rgb, landmarks).ravel(), movement_features(rgb, landmarks)]))
        self._person.append(r.target_epoch)
        self.emitted.append((t, frame, landmarks, None))

    def maybe_update(self) -> bool:
        """Refresh the live value ``res`` when a new 1 s window has arrived."""
        if not self._new:
            return False
        self._new, r = False, self.live.result()
        self.res = None if r.hr is None else LiveResult(r.hr, r.t, r.track, *self.live.spectra.wave)
        return True

    def close(self) -> None:
        self.front.close()

    def finish(self) -> tuple[LiveResult | None, dict]:
        """The final result, and the average face colour of every frame that counts (NaN: no face, or another person)."""
        self.close()
        t, rows = np.array(self._t), np.array(self._rows, np.float32).reshape(-1, COLUMNS)
        face = np.isfinite(rows[:, : 3 * PATCHES]).all(1)
        if face.any():  # never mix two people: the one seen longest counts
            person = np.array(self._person)
            rows[face & (person != np.bincount(person[face]).argmax())] = np.nan
        colour = rows[:, : 3 * PATCHES].reshape(-1, PATCHES, 3).mean(1)
        res = None
        if np.isfinite(colour).any():
            r = self.net(t, rows)
            fine = np.linspace(r.wave_t[0], r.wave_t[-1], 4 * r.wave.size - 3)  # a smooth curve for the page
            res = LiveResult(r.hr, r.t, r.track, fine, CubicSpline(r.wave_t, r.wave)(fine), r.ok, r.sure)
        return res, {"t": t, "rgb": colour[:, None]}
