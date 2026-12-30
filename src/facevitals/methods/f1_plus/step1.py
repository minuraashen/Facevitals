"""F1+ with step 1 (D98): the current best method, used by the browser app (D103).

Before tracking, each blended spectrum of F1+ v1.0 is divided by the usual background pattern to the power 0.25,
which lowers the unfair advantage of low heart rates. The pattern is fixed: ``configs/deployment/f1_plus_step1.json``,
the average of the 20 MCD-rPPG pilot people. Not yet confirmed on new people.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np

from facevitals.methods.f1_plus.core import GRID, F1Plus, F1PlusResult
from facevitals.runtime.pipeline import FrameRecord

__all__ = ["STEP1_FILE", "F1PlusStep1", "estimate_f1_plus_step1", "flatten", "step1_background"]

STEP1_FILE = Path(__file__).resolve().parents[4] / "configs" / "deployment" / "f1_plus_step1.json"


def flatten(s: np.ndarray, b: np.ndarray, beta: float) -> np.ndarray:
    """Step 1: divide the usual pattern ``b`` out of each spectrum (rows); ``beta`` 0 = unchanged."""
    p = s / b**beta
    return p / p.sum(1, keepdims=True)


@cache
def step1_background() -> tuple[np.ndarray, float]:
    """(usual background pattern, beta) of step 1."""
    d = json.loads(STEP1_FILE.read_text())
    b = np.array(d["background"], float)
    if b.shape != GRID.shape or [d["grid_bpm"][k] for k in ("low", "high", "step")] != [GRID[0], GRID[-1], GRID[1] - GRID[0]]:
        raise ValueError(f"{STEP1_FILE.name} does not match the F1+ heart-rate grid")
    b.setflags(write=False)
    return b, float(d["beta"])


class F1PlusStep1(F1Plus):
    def __init__(self, cfg: dict | None = None):
        super().__init__(cfg)
        self.background = step1_background()

    def adjust(self, spec: np.ndarray) -> np.ndarray:
        return flatten(spec, *self.background)


def estimate_f1_plus_step1(records: Iterable[FrameRecord], cfg: dict | None = None) -> F1PlusResult:
    """HR of one recording from its ``full_skin`` frame records."""
    f = F1PlusStep1(cfg)
    for r in records:
        f.push(r)
    return f.result()
