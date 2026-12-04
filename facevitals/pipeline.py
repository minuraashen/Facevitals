"""End-to-end HR for one video under one condition, with the frozen Round 1 configuration.

Final clip HR = median of the Viterbi track over the per-window spectra, each multiplied by a confidence-gated
population prior N(mu, sd)^gamma, gamma = gamma_max * (1 - confidence) (frozen v2: clip_estimator="track_median",
gamma_max 0.75). Confident clips keep the physics estimate; clips whose spectrum
shows no clear pulse lean toward the population HR instead of returning an arbitrary peak (docs/14 §6).
The raw physics estimate (gamma = 0) is always reported alongside.
"""
from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from .config import BackEndConfig, Config, REPO
from .extract import extract
from .hr import CLIP_MODES, HRResult, clip_from_spectra, estimate
from .quality import Calibrator

FROZEN = REPO / "config" / "round1_frozen.json"


def load_frozen(path: Path = FROZEN):
    """Returns (Config, Calibrator | None, gamma_max)."""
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


def finalise(res: HRResult | None, cfg: Config, cal: Calibrator | None, gmax: float) -> HRResult | None:
    """Apply the calibrated confidence and the confidence-gated prior to a back-end result."""
    if res is None:
        return None
    if cal is not None:
        res.confidence = float(cal.predict(res.features)[0])
        gamma = gmax * (1.0 - res.confidence)
        b = cfg.back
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
