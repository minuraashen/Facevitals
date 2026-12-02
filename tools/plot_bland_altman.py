"""Bland-Altman plots (checklist docs/12: "Bland-Altman plot + LoA") from tools/evaluate_frozen.py results.

One small panel per condition, shared axes: x = mean of reference and estimate, y = estimate - reference,
with the mean bias and the 95 % limits of agreement (bias +- 1.96 SD). Normal / Abnormal subjects are coloured.
Usage: python tools/plot_bland_altman.py --split test [--estimator final|raw] [--conditions base c1_50 c4_640x480 c5]
Writes outputs/figures/bland_altman_<split>_<estimator>.png (+ .pdf)
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt   # noqa: E402
import numpy as np                # noqa: E402
import pandas as pd               # noqa: E402

REPO = Path(__file__).resolve().parent.parent
LABEL = {"base": "Baseline (original video)", "c1_50": "C1 low light, 50 lux", "c4_640x480": "C4 low resolution, 640×480",
         "c5": "C5 low bandwidth, 500 kbps / 10 fps", "c5_ondevice": "C5 on-device mode (13 kbps)",
         "c1_50_auto": "C1 50 lux, auto exposure", "c4_320x240": "C4 320×240", "c5_bf": "C5 with B-frames"}
# reference palette (dataviz skill, references/palette.md): categorical slots 1-2, light surface, text inks
SERIES = {"N": "#2a78d6", "AB": "#eb6834"}
GROUP = {"N": "Normal (SRMC_N)", "AB": "Abnormal (SRMC_AB)"}
SURFACE, INK, INK2, GRID = "#fcfcfb", "#0b0b0b", "#52514e", "#e4e3df"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["train", "test"])
    ap.add_argument("--estimator", default="final", choices=["final", "raw"])
    ap.add_argument("--conditions", nargs="+", default=["base", "c1_50", "c4_640x480", "c5"])
    a = ap.parse_args()
    col = "hr_final" if a.estimator == "final" else "hr_raw"
    suf = "_withtest" if a.split == "test" else ""
    data = {}
    for c in a.conditions:
        f = REPO / "outputs" / "eval" / f"frozen_{c}{suf}.csv"
        d = pd.read_csv(f)
        d = d[(d.split == a.split) & d.pr_bpm.notna() & d[col].notna()]
        data[c] = d
    allx = np.concatenate([(d[col] + d.pr_bpm) / 2 for d in data.values()])
    ally = np.concatenate([d[col] - d.pr_bpm for d in data.values()])
    xlim = (np.floor(allx.min() / 10) * 10 - 5, np.ceil(allx.max() / 10) * 10 + 5)
    ylim = (-max(abs(ally.min()), abs(ally.max())) - 5, max(abs(ally.min()), abs(ally.max())) + 5)

    n = len(a.conditions)
    ncol = 2 if n > 1 else 1
    nrow = int(np.ceil(n / ncol))
    plt.rcParams.update({"font.size": 9, "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "font.family": "DejaVu Sans"})
    fig, axes = plt.subplots(nrow, ncol, figsize=(5.2 * ncol, 3.6 * nrow), sharex=True, sharey=True,
                             facecolor=SURFACE, squeeze=False)
    for ax, c in zip(axes.flat, a.conditions):
        d = data[c]
        x, y = (d[col] + d.pr_bpm) / 2, d[col] - d.pr_bpm
        bias, sd = y.mean(), y.std(ddof=1)
        lo, hi = bias - 1.96 * sd, bias + 1.96 * sd
        ax.set_facecolor(SURFACE)
        ax.grid(True, color=GRID, linewidth=0.6)
        ax.set_axisbelow(True)
        ax.axhline(0, color=GRID, linewidth=1.0)
        for v, ls, txt in ((bias, "-", f"bias {bias:+.1f}"), (lo, "--", f"−1.96 SD {lo:+.1f}"), (hi, "--", f"+1.96 SD {hi:+.1f}")):
            ax.axhline(v, color=INK2, linewidth=1.0, linestyle=ls)
            ax.text(xlim[1] - 1, v + 1.0, txt, ha="right", va="bottom", fontsize=8, color=INK2)
        for g in ("N", "AB"):
            m = (d.group == g).values
            if m.any():
                ax.scatter(x[m], y[m], s=26, color=SERIES[g], edgecolor=SURFACE, linewidth=1.0, label=GROUP[g], zorder=3)
        mae = np.mean(np.abs(y))
        ax.set_title(f"{LABEL.get(c, c)}   (n = {len(d)}, MAE {mae:.1f})", fontsize=9.5, color=INK, loc="left")
        ax.set_xlim(*xlim); ax.set_ylim(*ylim)
    for ax in axes.flat[n:]:
        ax.set_visible(False)
    for ax in axes[-1]:
        ax.set_xlabel("mean of reference and estimate (bpm)")
    for ax in axes[:, 0]:
        ax.set_ylabel("estimate − reference (bpm)")
    h, l = axes.flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper right", frameon=False, ncol=2, fontsize=8.5, labelcolor=INK2)
    est = "final clip HR (submitted)" if a.estimator == "final" else "raw physics estimate"
    fig.suptitle(f"Bland–Altman, {a.split} split, {est}", x=0.01, ha="left", fontsize=11, color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out = REPO / "outputs" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    p = out / f"bland_altman_{a.split}_{a.estimator}"
    fig.savefig(p.with_suffix(".png"), dpi=200, facecolor=SURFACE)
    fig.savefig(p.with_suffix(".pdf"), facecolor=SURFACE)
    print("wrote", p.with_suffix(".png"))


if __name__ == "__main__":
    main()
