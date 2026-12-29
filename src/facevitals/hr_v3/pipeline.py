"""End-to-end HR for one video: front end (``extract``) -> back end (``hr.estimate``), settings from
``configs/deployment/hr_v3.json``. The clip HR is ``HRResult.clip_hr_raw``: the median of the Viterbi track over
the per-window spectra, with no population prior (D90)."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path

from .config import REPO, BackEndConfig, Config
from .extract import extract
from .hr import HRResult, estimate

CONFIG = REPO / "configs" / "deployment" / "hr_v3.json"


def load_config(path: Path | None = None) -> Config:
    cfg = Config()
    cfg.back = replace(BackEndConfig(), **json.loads(Path(path or CONFIG).read_text())["backend"])
    if cfg.back.prior_gamma != 0:
        raise ValueError("hr_v3 runs without a population prior (D90): prior_gamma must be 0")
    return cfg


def run(video_path: str, condition: str = "base", cfg: Config | None = None, seed: int = 0,
        on_frame=None) -> tuple[HRResult | None, dict]:
    """(result, traces). The result is None when a face was seen for less than 3 s."""
    cfg = cfg or load_config()
    tr = extract(str(video_path), condition, cfg, seed=seed, on_frame=on_frame)
    arrays = tr.arrays() | {"meta": tr.meta}
    return estimate(arrays, cfg.back), arrays
