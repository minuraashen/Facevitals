"""F1+ v1.0 (D96, D107) frame by frame, with the interface the recording app expects (``apps.session.Session``).

At the end of the recording the checker (D112) decides whether the heart rate is safe to show. The same face pass and the same signal steps as in the tests on MCD-rPPG and UBFC. Only average skin colours are kept.
The app used this engine until the patch network took its place (D115).
"""

from __future__ import annotations

from dataclasses import dataclass, replace

import numpy as np

from facevitals.contracts import Frame
from facevitals.methods.f1_plus.checker import Check, Checker
from facevitals.methods.f1_plus.core import F1Plus, f1_config
from facevitals.runtime.pipeline import FrontendStage

__all__ = ["F1PlusEngine", "LiveResult"]


@dataclass(frozen=True)
class LiveResult:
    clip_hr_raw: float   # final HR of everything recorded so far (bpm)
    t: np.ndarray        # time of each 1 s update
    hr: np.ndarray       # tracked HR at those times
    bvp_t: np.ndarray    # latest 10 s of the pulse signal, for display
    bvp: np.ndarray
    check: Check | None = None  # only for the final result

    @property
    def sure(self) -> bool:
        """False: do not show this heart rate."""
        return self.check is None or self.check.ok


class F1PlusEngine:
    def __init__(self) -> None:
        cfg = f1_config()
        self.front, self.signal, self.checker = FrontendStage.from_config(cfg), F1Plus(cfg), Checker()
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
        r = self._result()
        if r is not None:
            r = replace(r, check=self.checker(r.t, np.array(self.signal.pairs), r.clip_hr_raw))
        return r, {"t": np.array(self._t), "rgb": np.array(self._rgb).reshape(-1, 1, 3)}
