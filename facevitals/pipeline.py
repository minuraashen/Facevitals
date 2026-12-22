"""End-to-end HR for one video under one condition.

Research branch: the configuration is config/method.json, which holds structural back-end choices only. The
population prior and the confidence calibrator of the SP Cup version were fitted on the organizer data and are
NOT part of this branch, so by default finalise() returns the physics-only estimate (clip_hr = clip_hr_raw).
The shrinkage code is kept for the app and for possible later use with public-data fits (docs/research_plan.md).

SP Cup history (for reference):

Raw clip HR = median of the Viterbi track over the per-window spectra (physics only, always reported).
Final clip HR (frozen v3, BackEndConfig.prior_mode = "clip"): the raw estimate shrunk toward the population mean
once, at clip level, final = w*raw + (1-w)*mu with w = confidence^shrink_k (shrink_k 1; see clip_shrink). The
confidence is a calibrated P(|raw error| <= 10 bpm) from peak mass, window consistency and head motion per second.
Confident clips keep the physics estimate; clips whose spectrum shows no clear pulse lean toward the population HR
instead of returning an arbitrary peak (docs/14 §6).
v2 ("window" mode, config/round1_v2.json): every window spectrum inside the track is multiplied by the prior
N(mu, sd)^gamma, gamma = gamma_max * (1 - confidence).
"""
from __future__ import annotations

import json
import os
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import BackEndConfig, Config, REPO
from .extract import extract
from .hr import CLIP_MODES, HRResult, clip_from_spectra, estimate
from .quality import Calibrator

FROZEN = REPO / "config" / "method.json"


def load_frozen(path: Path | None = None):
    """Returns (Config, Calibrator | None, gamma_max). The environment variable FACEVITALS_FROZEN can point to a
    candidate configuration (evaluated on train before it replaces the frozen one)."""
    path = Path(path or os.environ.get("FACEVITALS_FROZEN") or FROZEN)
    cfg = Config()
    cal, gmax = None, 0.0
    if path.exists():
        d = json.loads(path.read_text())
        cfg.back = replace(BackEndConfig(), **{k: tuple(v) if isinstance(v, list) else v
                                               for k, v in d.get("backend", {}).items()})
        if d.get("calibrator"):
            cal = Calibrator.from_json(json.dumps(d["calibrator"]))
        gmax = float(d.get("gating", {}).get("gamma_max", 0.0))
    return cfg, cal, gmax


def shrink_weight(conf: float, k: float, keep: float) -> float:
    """Weight of the physics estimate in clip-level shrinkage ("clip" prior mode)."""
    conf = float(np.clip(conf, 0.0, 1.0))
    return 1.0 if conf >= keep else conf ** k


def clip_shrink(raw: float, conf: float, mu: float, k: float, keep: float) -> float:
    """Clip HR = w*raw + (1-w)*mu: an uncertain physics estimate is pulled toward the population mean once, at clip
    level, instead of letting the prior steer every window of the track (which drags confident low / high rates)."""
    w = shrink_weight(conf, k, keep)
    return float(w * raw + (1.0 - w) * mu)


def finalise(res: HRResult | None, cfg: Config, cal: Calibrator | None, gmax: float) -> HRResult | None:
    """Apply the calibrated confidence and the confidence-gated prior to a back-end result."""
    if res is None:
        return None
    if cal is not None:
        res.confidence = float(cal.predict(res.features)[0])
        b = cfg.back
        if b.prior_mode == "clip":
            res.clip_hr = clip_shrink(res.clip_hr_raw, res.confidence, b.prior_mu, b.shrink_k, b.shrink_keep)
            res.features["prior_weight_used"] = 1.0 - shrink_weight(res.confidence, b.shrink_k, b.shrink_keep)
        else:
            gamma = gmax * (1.0 - res.confidence)
            mode = b.clip_estimator if b.clip_estimator in CLIP_MODES else "posterior"
            res.clip_hr = clip_from_spectra(res.window_spectra, res.grid, b.prior_mu, b.prior_sd, gamma, mode,
                                            b.track_sigma_bpm, b.track_jump)
            res.features["prior_gamma_used"] = gamma
        if res.confidence < 0.5:
            res.flags.append("LOW_CONF")
    return res


def run(video_path: str, condition: str = "base", frozen=None, seed: int = 0, on_frame=None):
    """Returns (HRResult | None, traces_dict). A video with no usable face gives None (caller flags it)."""
    cfg, cal, gmax = frozen or load_frozen()
    tr = extract(video_path, condition, cfg, seed=seed, on_frame=on_frame)
    arrays = tr.arrays() | {"meta": tr.meta}
    return finalise(estimate(arrays, cfg.back), cfg, cal, gmax), arrays


def per_second_table(res: HRResult | None) -> list[dict]:
    if res is None:
        return [dict(t_s="", hr_bpm="", clip_hr_bpm="", clip_hr_raw_bpm="", confidence=0.0, flags="NO_SIGNAL")]
    conf = round(res.confidence, 3) if np.isfinite(res.confidence) else ""
    return [dict(t_s=round(float(t), 2), hr_bpm=round(float(h), 1), clip_hr_bpm=round(res.clip_hr, 1),
                 clip_hr_raw_bpm=round(res.clip_hr_raw, 1), confidence=conf, flags="|".join(res.flags))
            for t, h in zip(res.t, res.hr)]
