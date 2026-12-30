"""F1+ with step 1 (D98) frame by frame, with the interface the recording app expects (``apps.hr_app.Session``).

The same face pass and the same signal steps as in the tests on MCD-rPPG and UBFC. Only average skin colours are kept.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from facevitals.contracts import Frame
from facevitals.methods.f1_plus.core import f1_config
from facevitals.methods.f1_plus.step1 import F1PlusStep1
from facevitals.runtime.pipeline import FrontendStage

__all__ = ["F1PlusEngine", "LiveResult"]


@dataclass(frozen=True)
class LiveResult:
    clip_hr_raw: float   # final HR of everything recorded so far (bpm)
    t: np.ndarray        # time of each 1 s update
    hr: np.ndarray       # tracked HR at those times
    bvp_t: np.ndarray    # latest 10 s of the pulse signal, for display
    bvp: np.ndarray


class F1PlusEngine:
    def __init__(self) -> None:
        cfg = f1_config()
        self.front, self.signal = FrontendStage.from_config(cfg), F1PlusStep1(cfg)
        self.emitted: list[tuple] = []  # (t, BGR frame, landmarks or None, None) since the last display
        self.res: LiveResult | None = None
        self._t: list[float] = []
        self._rgb: list[np.ndarray] = []
        self._new = False

    def push(self, t: float, frame: np.ndarray) -> None:
        """``frame``: BGR image as OpenCV gives it; ``t``: seconds since the recording began."""
        r, rec = self.front.process(Frame.from_bgr(frame, t, len(self._t), "app"))
        self._new |= self.signal.push(rec)
        self._t.append(t)
        ok = rec.obs is not None and rec.obs.valid[0]
        self._rgb.append(np.array(rec.obs.mean_rgb[0], float) if ok else np.full(3, np.nan))
        self.emitted.append((t, frame, None if r.target is None else r.target.landmarks_xy, None))

    def maybe_update(self) -> bool:
        """Refresh ``res`` when a new 1 s window has arrived."""
        if not self._new:
            return False
        self._new, self.res = False, self._result()
        return True

    def _result(self) -> LiveResult | None:
        r = self.signal.result()
        if r.hr is None:
            return None
        return LiveResult(r.hr, r.t, r.track, *self.signal.spectra.wave)

    def close(self) -> None:
        self.front.close()

    def finish(self) -> tuple[LiveResult | None, dict]:
        self.close()
        return self._result(), {"t": np.array(self._t), "rgb": np.array(self._rgb).reshape(-1, 1, 3)}
