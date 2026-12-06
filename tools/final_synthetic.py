#!/usr/bin/env python3
"""Synthetic end-to-end frequency recovery for the FINAL implementation (spectraphys.final_pipeline.FinalEstimator).
Traces use the repository front-end format (8 ROI columns: skin, lfh, ufh, rmal, lmal, bg_l, bg_r, frame)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from spectraphys.final_pipeline import FinalEstimator

HRS = (45, 60, 75, 90, 110, 130, 150, 180)
TONES = {"light": (190., 150., 125.), "medium": (150., 110., 90.), "dark": (95., 68., 52.)}


def make(hr, kind, tone="medium", seed=0, dur=30.0, fps=30.0):
    rng = np.random.default_rng(seed)
    n = int(dur * fps); t = np.arange(n) / fps
    if kind in ("irregular", "dropped", "all"):
        t = np.maximum.accumulate(t + rng.normal(0, 0.25 / fps, n) + 1e-6 * np.arange(n))
    f0 = hr / 60.0; ph = rng.uniform(0, 6.28)
    wave = np.sin(2 * np.pi * f0 * t + ph)
    if kind in ("harmonic", "all"):                                        # non-sinusoidal pulse: strong 2nd harmonic (+ weaker 3rd)
        wave = wave + 0.6 * np.sin(2 * np.pi * 2 * f0 * t + 1.3 * ph) + 0.2 * np.sin(2 * np.pi * 3 * f0 * t + 0.5)
        wave /= np.abs(wave).max()
    base = np.array(TONES[tone])
    amp = 0.004 * base * np.array([0.35, 1.0, 0.55])
    illum = np.ones(n)
    if kind in ("illum", "all"):
        illum = 1 + 0.04 * np.sin(2 * np.pi * 0.13 * t) + 0.03 * (t > dur / 2) + 0.01 * np.sin(2 * np.pi * 0.8 * t + 2)
    mot = np.tile([320.0, 240.0, 90.0, 0.0], (n, 1)); art = np.zeros(n)
    if kind in ("motion", "all"):
        m = 3.0 * np.sin(2 * np.pi * 0.45 * t) + 1.2 * np.sin(2 * np.pi * 1.3 * t + 0.4) + 0.05 * rng.standard_normal(n).cumsum()
        mot[:, 0] += m; mot[:, 1] += 0.7 * m; mot[:, 2] += 0.2 * m; art = 0.0025 * np.gradient(m, t)
    rgb = np.zeros((n, 8, 3))
    for r in range(8):
        k = 1.0 if r < 5 else 0.0                                          # ROIs carry the pulse; bg_l, bg_r, frame do not
        rgb[:, r] = illum[:, None] * (base + k * amp * wave[:, None]) * (1 + art[:, None] * (0.4 + 0.1 * r)) + rng.normal(0, 0.12 * base.mean() / 110, (n, 3))
    keep = np.ones(n, bool)
    if kind in ("dropped", "all"):
        for s in rng.choice(n - 30, 6, replace=False):
            keep[s:s + rng.integers(3, 12)] = False
        keep &= rng.random(n) > 0.02
    return dict(t=t[keep], rgb=rgb[keep], cnt=np.full((keep.sum(), 8), 600.0), motion=mot[keep], box=np.tile([100., 80., 200., 260.], (keep.sum(), 1)),
                face_ok=np.ones(keep.sum(), bool), meta={})


def main():
    fe = FinalEstimator(); rows = []
    for kind in ("clean", "irregular", "dropped", "motion", "illum", "harmonic", "all"):
        for tone in ("light", "medium", "dark") if kind in ("clean", "all") else ("medium",):
            for hr in HRS:
                for seed in (0, 1):
                    o = fe(make(hr, kind, tone, seed + hr))
                    rows.append(dict(scenario=kind, tone=tone, hr=hr, seed=seed, raw=o["hr_raw"], final=o["hr"], confidence=o["confidence"]))
    D = pd.DataFrame(rows); D["err_raw"] = (D.raw - D.hr).abs(); D["err_final"] = (D.final - D.hr).abs()
    out = REPO / "results" / "SpectraPhys_Final"; out.mkdir(parents=True, exist_ok=True); D.to_csv(out / "synthetic_recovery.csv", index=False)
    pd.set_option("display.width", 200)
    print("mean |error| (BPM) of the raw estimate by scenario:"); print(D.groupby("scenario").err_raw.agg(["mean", "max"]).round(2).T.to_string())
    print("\nper HR, scenario=all (medium skin), raw / final / confidence:")
    print(D[(D.scenario == "all") & (D.tone == "medium")].groupby("hr")[["raw", "final", "confidence"]].mean().round(2).to_string())
    print(f"\noverall raw: within 3 bpm {100*(D.err_raw<=3).mean():.0f}%, within 5 bpm {100*(D.err_raw<=5).mean():.0f}%, MAE {D.err_raw.mean():.2f}; final (with prior) MAE {D.err_final.mean():.2f}")
    print("raw errors > 5 BPM:"); print(D[D.err_raw > 5][["scenario", "tone", "hr", "raw", "confidence"]].round(1).to_string(index=False))


if __name__ == "__main__":
    main()
