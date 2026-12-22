"""Dataset-agnostic description of a recording and its contact reference.

Every public dataset loader yields `Recording`s. A recording knows its video file, the subject (the unit for
subject-level grouping and bootstrap), and how to load its reference (contact PPG waveform and/or HR, SpO2, BP).
Videos are never copied into the repo: they live under the data root (env FACEVITALS_DATA, default ~/rppg_data).
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

import numpy as np


def data_root() -> Path:
    """Root folder holding the public datasets (outside the repo; never committed)."""
    return Path(os.environ.get("FACEVITALS_DATA") or Path.home() / "rppg_data")


@dataclass
class Reference:
    """Contact reference of one recording. Times are seconds from the first video frame. Any field may be None."""
    t_ppg: np.ndarray | None = None     # contact PPG / BVP waveform and its timestamps
    ppg: np.ndarray | None = None
    t_hr: np.ndarray | None = None      # device-reported HR (e.g. pulse oximeter), for reference only
    hr: np.ndarray | None = None
    t_spo2: np.ndarray | None = None
    spo2: np.ndarray | None = None
    bp_sys: float | None = None         # spot or mean values where the dataset provides them
    bp_dia: float | None = None

    @property
    def ppg_fs(self) -> float:
        if self.t_ppg is None or len(self.t_ppg) < 2:
            return float("nan")
        return float(1.0 / np.median(np.diff(self.t_ppg)))


@dataclass
class Recording:
    dataset: str
    rec_id: str                          # unique within the dataset; also the cache file stem
    subject: str                         # grouping unit (subject-level splits and bootstrap)
    video: Path
    load_reference: Callable[[], Reference] = field(repr=False, default=lambda: Reference())
    meta: dict = field(default_factory=dict)

    @property
    def key(self) -> str:
        return f"{self.dataset}/{self.rec_id}"


_REGISTRY: dict[str, Callable[[Path | None], list[Recording]]] = {}


def register(name: str):
    def deco(fn):
        _REGISTRY[name] = fn
        return fn
    return deco


def list_datasets() -> list[str]:
    return sorted(_REGISTRY)


def get_recordings(name: str, root: Path | None = None) -> list[Recording]:
    """All recordings of a registered dataset found on disk (sorted by rec_id)."""
    if name not in _REGISTRY:
        raise KeyError(f"unknown dataset {name!r}; known: {list_datasets()}")
    return sorted(_REGISTRY[name](root), key=lambda r: r.rec_id)
