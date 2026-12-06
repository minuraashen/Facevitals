"""SpectraPhys V3 final deployable estimator: shared-graph (batched) repository estimator + confidence-gated prior.

Numerically equivalent to facevitals.pipeline.finalise(facevitals.hr.estimate(...)) with the frozen configuration
(verified on every recording). Inputs are the cached front-end traces (t, rgb, motion ...); CPU only, no deep-learning runtime."""
from __future__ import annotations

import numpy as np

from facevitals import hr as H
from facevitals.pipeline import clip_shrink, load_frozen
from facevitals.quality import Calibrator

from .fastrepo import estimate_variants


class FinalEstimator:
    def __init__(self, frozen_path=None):
        self.cfg, self.cal, _ = load_frozen(frozen_path)
        self.b = self.cfg.back

    def __call__(self, tr: dict) -> dict:
        prep = H.prepare(tr, self.b)
        if prep is None:
            return dict(hr=float(self.b.prior_mu), hr_raw=np.nan, confidence=0.0, flags=["NO_SIGNAL_PRIOR_ONLY"])      # explicit fallback, full coverage
        fs, tu, R, Mo, valid, info = prep
        out = estimate_variants(tr, self.b, {"base8": {}}, prep)["base8"]
        E, grid = out["E"], out["grid"]
        raw = out["raw"]
        mean_raw = E.mean(0)
        pk_raw = float(mean_raw[np.abs(grid - raw) <= 5].sum())
        # window consistency, head motion per second: same definitions as H.estimate (label-free quality features)
        wpeak = grid[np.argmax(E, 1)]
        feats = dict(peak_mass_raw=float(mean_raw[np.abs(grid - raw) <= 5].sum()),
                     win_consistency=float(np.mean(np.abs(wpeak - raw) <= 5)),
                     motion_s=float(np.median(np.abs(np.diff(Mo[:, :2], axis=0)).sum(1)) / (np.nanmedian(Mo[:, 2]) + 1e-9) * fs))
        conf = float(self.cal.predict(feats)[0])
        hr = clip_shrink(raw, conf, self.b.prior_mu, self.b.shrink_k, self.b.shrink_keep)
        return dict(hr=float(hr), hr_raw=float(raw), confidence=conf, flags=["LOW_CONF"] if conf < 0.5 else [])
