"""Per-update HR quality features and the gate (D30).

Features are computed from the video-derived waveforms only (no reference signal):
- ``snr_fund_db``: median over usable ROIs of the fundamental-only spectral SNR;
- ``peak_dominance_db``: median over usable ROIs of chosen peak / largest rival peak;
- ``roi_spread_bpm``: max - min of the usable ROIs' HRs (NaN with fewer than 2);
- ``method_diff_bpm``: |CHROM - POS| combined HRs (NaN unless both exist);
- ``motion_px``: largest frame-to-frame face-box shift in the window;
- ``filled_frac``: largest bridged fraction among usable ROIs;
- ``visibility``: lowest mean visibility among usable ROIs.

Gate: each feature has an optional threshold (``None`` = off), a scalar or a per-method
mapping. ``min`` features fail below, ``max`` features above. A NaN feature with an active
threshold fails (the property cannot be verified, so the value is not reported).
Thresholds are fitted on train only and frozen (``benchmarks/hr_gating.py``).
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

__all__ = ["QUALITY_FEATURES", "QualityGate"]

#: feature -> direction of a good value ("min": must be >= threshold, "max": <= threshold)
QUALITY_FEATURES: dict[str, str] = {
    "snr_fund_db": "min", "peak_dominance_db": "min", "roi_spread_bpm": "max", "method_diff_bpm": "max",
    "motion_px": "max", "filled_frac": "max", "visibility": "min",
}


class QualityGate:
    def __init__(self, thresholds: Mapping | None = None):
        self.thresholds: dict[str, object] = {}
        for k, v in (thresholds or {}).items():
            if k not in QUALITY_FEATURES:
                raise ValueError(f"unknown quality feature {k!r}; choose from {sorted(QUALITY_FEATURES)}")
            if v is not None:
                self.thresholds[k] = dict(v) if isinstance(v, Mapping) else float(v)

    @property
    def active(self) -> bool:
        return bool(self.thresholds)

    def threshold(self, feature: str, method: str) -> float | None:
        v = self.thresholds.get(feature)
        if isinstance(v, dict):
            v = v.get(method)
        return None if v is None else float(v)

    def failures(self, method: str, features: Mapping[str, float]) -> list[str]:
        """Names of the active features this update fails (empty list = passes)."""
        out = []
        for name, direction in QUALITY_FEATURES.items():
            thr = self.threshold(name, method)
            if thr is None:
                continue
            x = float(features.get(name, np.nan))
            if np.isnan(x) or (x < thr if direction == "min" else x > thr):
                out.append(name)
        return out
