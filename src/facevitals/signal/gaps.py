"""Short-gap handling for one ROI of a window, before resampling (D22).

Only interior holes are bridged: a hole is the time between two valid samples around a run of
invalid samples. The ROI is usable for the window only if
- the first and last samples are valid (no leading/trailing hole: those cannot be bridged
  without extrapolating),
- every hole is at most ``max_gap_s``, and
- the bridged (invalid) samples are at most ``max_fill_frac`` of the window.

Bridging is linear, and happens implicitly in the resampling step: the valid samples are passed
to ``resample_uniform``, which interpolates between them. Raw values are never modified.
Both limits are provisional, to be chosen by HR error.
"""

from __future__ import annotations

from typing import NamedTuple

import numpy as np

__all__ = ["GapCheck", "check_gaps"]


class GapCheck(NamedTuple):
    usable: bool
    reason: str | None  # None when usable
    filled_frac: float  # invalid samples / all samples
    max_hole_s: float  # longest interior hole between valid samples (0 if none)


def check_gaps(timestamps_s: np.ndarray, valid: np.ndarray, max_gap_s: float, max_fill_frac: float) -> GapCheck:
    t = np.asarray(timestamps_s, float)
    v = np.asarray(valid, bool)
    n = v.size
    if n < 2 or v.sum() < 2:
        return GapCheck(False, "too_few_valid", 1.0 - v.sum() / max(n, 1), float("nan"))
    filled = float(1.0 - v.mean())
    tv = t[v]
    hole = float(np.max(np.diff(tv)))
    if not (v[0] and v[-1]):
        return GapCheck(False, "edge_invalid", filled, hole)
    if filled == 0.0:
        return GapCheck(True, None, 0.0, hole)
    if hole > max_gap_s + 1e-9:
        return GapCheck(False, "gap_too_long", filled, hole)
    if filled > max_fill_frac + 1e-9:
        return GapCheck(False, "too_much_fill", filled, hole)
    return GapCheck(True, None, filled, hole)
