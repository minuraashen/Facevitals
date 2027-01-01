"""Checker of F1+ (D112): is the heart rate of this recording safe to show?

A small network (``mlp.py``) reads the same CHROM and POS spectra as F1+ and finds its own heart rate. F1+ keeps giving
the number; it is shown only if the network finds nearly the same one and is sure about it. The network was not good
enough to replace the fixed mix of F1+ (D111), but it notices unclear recordings.

Its 1,665 numbers are in ``checker.json``: trained on 150 people of MCD-rPPG with the finger pulse as the answer
(``benchmarks/mcd_mlp.py``). Here it needs only the face video, like F1+.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from facevitals.methods.f1_plus.core import GRID, follow
from facevitals.methods.f1_plus.mlp import posterior

__all__ = ["FILE", "Check", "Checker"]

FILE = Path(__file__).with_name("checker.json")


@dataclass(frozen=True)
class Check:
    ok: bool     # the heart rate of F1+ may be shown
    hr: float    # what the network finds (bpm); for records only, never shown
    sure: float  # 0 to 1: mean share of its belief close to that heart rate


class Checker:
    def __init__(self, path: Path = FILE):
        d = json.loads(path.read_text())
        self.layers = [tuple(np.array(x[k], np.float32).astype(float) for k in ("weights", "bias")) for x in d["layers"]]
        self.near, self.min_sure = float(d["near_bpm"]), float(d["min_sure"])

    def __call__(self, t: np.ndarray, pairs: np.ndarray, hr: float) -> Check:
        """``t``: update times; ``pairs``: (updates, 2, 277) CHROM and POS spectra; ``hr``: final HR of F1+."""
        p = posterior(pairs, self.layers)
        own = float(np.median(follow(t, p)))
        sure = float(p[:, np.abs(GRID - own) <= self.near].sum(1).mean())
        return Check(abs(hr - own) <= self.near and sure >= self.min_sure, own, sure)
