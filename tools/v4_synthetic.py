#!/usr/bin/env python3
"""Synthetic end-to-end test of the classical branch (cache format) at known HRs with realistic impairments."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from dsp.classical import ClassicalBranch, textbook_baselines

HRS = [45, 60, 75, 90, 110, 130, 150, 180]


def synth(hr: float, kind: str, dur: float = 30.0, fps: float = 30.0, seed: int = 0) -> dict:
    rng = np.random.default_rng(seed)
    n = int(dur * fps)
    t = np.arange(n) / fps
    if kind in ("irregular", "dropped", "all"):
        t = t + rng.normal(0, 0.25 / fps, n); t = np.maximum.accumulate(t + 1e-6 * np.arange(n))
    base = np.array([150.0, 110.0, 90.0])
    pulse = np.sin(2 * np.pi * hr / 60.0 * t + 1.0)
    rgb = np.zeros((n, 8, 3))
    amp = 0.004 * base * np.array([0.35, 1.0, 0.55])           # relative pulse strength R<B<G (skin)
    illum = np.ones(n)
    if kind in ("illum", "all"):
        illum = 1 + 0.04 * np.sin(2 * np.pi * 0.13 * t) + 0.03 * (t > dur / 2) + 0.01 * np.sin(2 * np.pi * 0.8 * t + 2)
    mot = np.tile([320.0, 240.0, 90.0, 0.0], (n, 1))
    art = np.zeros(n)
    if kind in ("motion", "all"):
        m = 3.0 * np.sin(2 * np.pi * 0.45 * t) + 1.2 * np.sin(2 * np.pi * 1.3 * t + 0.4) + 0.8 * rng.standard_normal(n).cumsum() * 0.05
        mot[:, 0] += m; mot[:, 1] += 0.7 * m
        art = 0.0025 * np.gradient(m, t)
    for r in range(8):
        k = 1.0 if r < 5 else 0.0                                  # ROIs carry pulse; background/frame refs do not
        rgb[:, r] = illum[:, None] * (base + k * amp * pulse[:, None]) * (1 + art[:, None] * (0.4 + 0.2 * r / 8)) + rng.normal(0, 0.15, (n, 3))
    cnt = np.full((n, 8), 600.0)
    keep = np.ones(n, bool)
    if kind in ("dropped", "all"):
        for s in rng.choice(n - 30, 6, replace=False):
            keep[s:s + rng.integers(3, 12)] = False
        keep &= rng.random(n) > 0.02
    return dict(t=t[keep], rgb=rgb[keep], cnt=cnt[keep], motion=mot[keep])


def main():
    rows = []
    br = ClassicalBranch()
    for kind in ("clean", "irregular", "dropped", "motion", "illum", "all"):
        for hr in HRS:
            c = synth(hr, kind, seed=hr)
            for causal in (True, False):
                r = br.process(c, causal=causal)
                tb = textbook_baselines(c, causal=causal)
                rows.append(dict(kind=kind, hr=hr, causal=causal, branch=r["clip_hr"], **tb))
    d = pd.DataFrame(rows)
    for k in ("branch", "A0_green", "A1_pos", "A2_chrom", "A3_pos_nlms"):
        d[f"err_{k}"] = d[k] - d.hr
    out = REPO / "results" / "RepPhys_V4"; out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "synthetic_classical.csv", index=False)
    pd.set_option("display.width", 250)
    print(d.groupby(["causal", "kind"])[[c for c in d if c.startswith("err_")]].agg(lambda x: np.abs(x).mean()).round(1))
    print("per-HR abs error, branch causal, kind=all:")
    print(d[(d.causal) & (d.kind == "all")][["hr", "branch", "A1_pos", "A2_chrom"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
