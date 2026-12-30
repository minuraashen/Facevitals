"""P3-1 (D63): CHROM window-boundary diagnostic on synthetic signals (no data, no labels).

    python -m facevitals.benchmarks.round1.chrom_boundary

Production path per 10 s window: ``chrom`` -> smoothness-priors detrend 0.5 Hz -> order-2
band-pass -> periodogram peak. Comparator: the same readout on the ideal pulse (no CHROM).
Material problem (noise-free, any fs): (A) max |CHROM error| > comparator max |error| + 1 bpm, or
(B) spread of CHROM HR over window-start offsets (fixed HR, fs, length) > 1 bpm.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from facevitals.rppg.classical._common import window_length
from facevitals.rppg.classical.chrom import chrom
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import HR_BAND_HZ, bandpass
from facevitals.signal.spectrum import dominant_frequency

FS_LIST = (10.0, 20.0, 30.0)
HRS = (48.3, 72.4, 97.3, 120.6, 149.6, 170.2)
DC = np.array([180.0, 120.0, 100.0])
BLOOD = np.array([0.33, 0.77, 0.53]) / np.linalg.norm([0.33, 0.77, 0.53])
AMP, NOISE, SEEDS, TOTAL_S = 0.002, 0.001, 5, 60.0
OUT_ROOT = Path("outputs/diagnostics/chrom_boundary")


def trace(fs: float, bpm: float, noise: float, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(rgb T x 3, ideal pulse T) for one continuous trace."""
    t = np.arange(int(TOTAL_S * fs)) / fs
    p = np.sin(2 * np.pi * bpm / 60 * t + 0.7)
    rgb = DC * (1 + AMP * p[:, None] * BLOOD)
    if noise:
        rgb = rgb + np.random.default_rng(seed).normal(0, noise, rgb.shape) * DC
    return rgb, p


def readout(x: np.ndarray, fs: float) -> float:
    w = bandpass(detrend_signal(x, fs, "smoothness_priors", 0.5), fs, HR_BAND_HZ, order=2)
    return 60 * dominant_frequency(w, fs, HR_BAND_HZ)


def edge_ratio(raw: np.ndarray, hop: int) -> float:
    e = raw ** 2
    inner = e[hop:-hop].mean() if raw.size > 2 * hop else np.nan
    return float(np.concatenate((e[:hop], e[-hop:])).mean() / inner) if inner else np.nan


def run() -> pd.DataFrame:
    rows = []
    for fs in FS_LIST:
        length = window_length(1.6, fs)
        length += length % 2
        hop = length // 2
        n0 = int(10 * fs)
        for bpm in HRS:
            for seed in range(SEEDS + 1):
                rgb, p = trace(fs, bpm, NOISE if seed else 0.0, seed)
                for n in range(n0 - 2, n0 + 3):
                    last = (n - length) // hop * hop + length
                    for off in range(length):
                        a = int(5 * fs) + off
                        raw = chrom(rgb[a:a + n], fs)
                        rows.append({"fs": fs, "true_bpm": bpm, "seed": seed, "n": n, "offset": off,
                                     "uncovered": n - last, "chrom_bpm": readout(raw, fs),
                                     "ideal_bpm": readout(p[a:a + n], fs), "edge_ratio": edge_ratio(raw, hop)})
    d = pd.DataFrame(rows)
    d["chrom_err"] = d.chrom_bpm - d.true_bpm
    d["ideal_err"] = d.ideal_bpm - d.true_bpm
    return d


def main() -> int:
    d = run()
    clean = d[d.seed == 0]
    g = clean.groupby(["fs", "true_bpm", "n"])
    spread = (g.chrom_bpm.max() - g.chrom_bpm.min()).rename("offset_spread")
    per_fs = clean.groupby("fs").agg(max_abs_chrom_err=("chrom_err", lambda x: x.abs().max()),
                                     max_abs_ideal_err=("ideal_err", lambda x: x.abs().max()),
                                     max_uncovered=("uncovered", "max"), edge_ratio_median=("edge_ratio", "median"))
    per_fs["max_offset_spread"] = spread.groupby("fs").max()
    per_fs["A_material"] = per_fs.max_abs_chrom_err > per_fs.max_abs_ideal_err + 1.0
    per_fs["B_material"] = per_fs.max_offset_spread > 1.0
    noisy = d[d.seed > 0].groupby(["fs", "true_bpm"]).agg(
        mae_chrom=("chrom_err", lambda x: x.abs().mean()), mae_ideal=("ideal_err", lambda x: x.abs().mean()))
    unc = clean.groupby(["fs", "uncovered"]).chrom_err.apply(lambda x: x.abs().max()).rename("max_abs_err")
    out = OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    d.to_csv(out / "rows.csv", index=False)
    verdict = {"material_problem": bool(per_fs.A_material.any() or per_fs.B_material.any()),
               "per_fs": per_fs.reset_index().to_dict("records")}
    (out / "summary.json").write_text(json.dumps(verdict, indent=2, default=float))
    pd.set_option("display.width", 200)
    print(per_fs.round(3).to_string(), file=sys.stderr)
    print(unc.round(2).to_string(), file=sys.stderr)
    print(noisy.round(2).to_string(), file=sys.stderr)
    print(f"material problem: {verdict['material_problem']}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
