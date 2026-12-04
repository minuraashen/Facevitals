"""Frame-by-frame HR engine for the interactive app (video file or live camera).

It uses exactly the batch pipeline's code: the same front end (extract._Branch: landmarks, ROIs, constraint
simulation) and the same back end (hr.estimate + pipeline.finalise with config/round1_frozen.json). A video
analysed here gives the same final result as process_round1.py.

Live display: every `update_s` seconds the back end runs on the last `history_s` seconds of traces. The live
HR is the last state of the Viterbi track, which depends only on past windows (causal). The final clip HR
(the scored number: one HR per whole video, docs/11 §1) is computed once at the end on the whole recording.
"""
from __future__ import annotations

import time
import zlib

import numpy as np

from .constraints import ONDEVICE, ondevice_traces
from .extract import _Branch
from .hr import estimate
from .pipeline import finalise, load_frozen

PER_FRAME = ("t", "rgb", "cnt", "motion", "box", "face_ok", "enhanced")


class LiveHR:
    def __init__(self, condition: str = "base", name: str = "live", frozen=None,
                 history_s: float = 30.0, update_s: float = 1.0, seed_key: str | None = None):
        self.cfg, self.cal, self.gmax = frozen or load_frozen()
        self.condition = condition
        self.ondevice = condition == ONDEVICE                  # C5 on-device mode: 10 Hz traces from the base front end
        # simulated C1 noise is seeded by (video id, condition), as in process_round1.py / tools/extract_traces.py,
        # so the same video gives the same result in the app and in the batch pipeline
        seed = zlib.crc32(f"{seed_key or name}|{condition}".encode())
        self.branch = _Branch(name, "base" if self.ondevice else condition, self.cfg, seed, on_frame=self._on_frame)
        self.history_s, self.update_s = history_s, update_s
        self.emitted = []                  # frames processed since the last display: (t, frame, landmarks, box)
        self.res = None                    # latest back-end result
        self.hr_hist = []                  # (t, live HR)
        self.last_update_t = -1e9
        self.update_ms = 0.0
        self.frontend_ms = []              # per pushed frame

    def _on_frame(self, frame, t, L, box):
        self.emitted.append((t, frame, L, box))

    def push(self, t: float, frame: np.ndarray) -> None:
        t0 = time.perf_counter()
        self.branch.push(t, frame)
        self.frontend_ms.append(1000 * (time.perf_counter() - t0))

    def collected_s(self) -> float:
        tr = self.branch.tr
        return float(tr.t[-1] - tr.t[0]) if len(tr.t) > 1 else 0.0

    def warmup_left_s(self) -> float:
        return max(0.0, self.cfg.back.win_s + 0.5 - self.collected_s())

    def maybe_update(self) -> bool:
        """Run the back end once per update_s on the last history_s seconds (after the first window fills)."""
        tr = self.branch.tr
        if not tr.t or self.warmup_left_s() > 0 or tr.t[-1] - self.last_update_t < self.update_s:
            return False
        self.last_update_t = tr.t[-1]
        t0 = time.perf_counter()
        res = self._estimate(self._arrays(self.history_s))
        self.update_ms = 1000 * (time.perf_counter() - t0)
        if res is not None and len(res.hr):
            self.res = res
            self.hr_hist.append((tr.t[-1], float(res.hr[-1])))
        return True

    def _arrays(self, history_s: float | None = None) -> dict:
        a = self.branch.tr.arrays() | {"meta": {"shape": self.branch.shape}}
        if history_s and len(a["t"]):
            keep = a["t"] >= a["t"][-1] - history_s
            for k in PER_FRAME:
                a[k] = a[k][keep]
        return a

    def _estimate(self, a: dict):
        if self.ondevice:
            a = ondevice_traces(a)
        try:
            return finalise(estimate(a, self.cfg.back, keep_bvp=True), self.cfg, self.cal, self.gmax)
        except Exception:                                      # too little face data yet, etc.
            return None

    def finish(self):
        """Flush the front end and compute the final result on the whole recording (as process_round1 does)."""
        tr = self.branch.finish({}, 0.0)
        a = tr.arrays() | {"meta": tr.meta}
        return self._estimate(a), a
