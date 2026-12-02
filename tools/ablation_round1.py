"""Leave-one-out ablation of the frozen Round 1 pipeline (v3), train split, out-of-fold (docs/14 §6.2, docs/15).

Each row changes ONE component of the frozen configuration and re-runs the same validation as
tools/freeze_round1.py (238 train recordings, 5 subject-grouped folds, prior and calibrator refitted
without the held-out fold). The change in MAE vs the frozen pipeline has a 95 % bootstrap CI that
resamples subject groups (split_group), so repeated recordings of one person stay together.

Usage: python tools/ablation_round1.py [--workers 6] [--only name ...] [--table-only]
Writes outputs/eval/cv_round1_abl_<name>[_clips].csv and outputs/eval/ablation_round1.csv
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
EV = REPO / "outputs" / "eval"

# name: (description, --set overrides, --gamma-max, --features)   (v2 ablation: outputs/eval/v2_ablation/)
VARIANTS = {
    "no_regress":   ("No artefact regression (background, frame and motion references)", ["regress=()"], None, None),
    "ols":          ("Ordinary least squares instead of ridge 0.05", ["regress_ridge=0.0"], None, None),
    "chrom_only":   ("CHROM only (no POS)", ["methods=('chrom',)", "method_weights=(1.0,)"], None, None),
    "pos_only":     ("POS only (no CHROM)", ["methods=('pos',)", "method_weights=(1.0,)"], None, None),
    "skin_only":    ("Full-skin ROI only (no forehead / cheek ROIs)", ["rois=('skin',)"], None, None),
    "skin_floor04": ("Skin floor 0.4 instead of 0.7", ["skin_floor=0.4"], None, None),
    "sum_fusion":   ("Weighted-mean fusion instead of geometric", ["fusion='sum'"], None, None),
    "posterior":    ("Mean spectrum over windows instead of track median", ["clip_estimator='posterior'"], None, None),
    "win10":        ("10 s windows instead of 8 s", ["win_s=10.0"], None, None),
    "band065":      ("Band 0.65-3.0 Hz instead of 0.5-3.3 Hz", ["band_lo_hz=0.65", "band_hi_hz=3.0"], None, None),
    "gop_regress":  ("Codec frame-type pattern regressed", ["gop_comb='regress'"], None, None),
    "conf_f1":      ("Confidence from peak mass only (v2) instead of 3 features", [], None, "peak_mass_raw"),
    "window_prior": ("Prior on every window spectrum (v2, gamma_max 0.75) instead of clip-level shrinkage",
                     ["prior_mode='window'"], 0.75, None),
    "shrink_k05":   ("Shrinkage weight confidence^0.5 instead of confidence", ["shrink_k=0.5"], None, None),
    "v2":           ("Configuration v2 (window prior, peak-mass confidence)", ["prior_mode='window'"], 0.75, "peak_mass_raw"),
    "v1":           ("Configuration v1 (weighted-mean fusion, mean over windows, window prior gamma_max 1, "
                     "peak-mass confidence)", ["fusion='sum'", "clip_estimator='posterior'", "prior_mode='window'"],
                     1.0, "peak_mass_raw"),
}


def group_boot(d: pd.DataFrame, col: str, n_boot: int = 4000, seed: int = 0):
    """Mean paired difference and 95 % CI, resampling subject groups."""
    rng = np.random.default_rng(seed)
    g = d.groupby("split_group")[col].agg(["sum", "count"])
    s, c = g["sum"].values, g["count"].values
    idx = rng.integers(0, len(g), (n_boot, len(g)))
    bs = s[idx].sum(1) / c[idx].sum(1)
    return float(s.sum() / c.sum()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summ(est, pr):
    e = est - pr
    return dict(mae=np.mean(np.abs(e)), r=np.corrcoef(est, pr)[0, 1], w5=np.mean(np.abs(e) <= 5),
                w10=np.mean(np.abs(e) <= 10))


def table() -> pd.DataFrame:
    ref = pd.read_csv(EV / "cv_round1_clips.csv")          # the frozen v3 validation (tools/freeze_round1.py)
    rows = []
    names = [("ref", "Frozen pipeline v3 (reference)")] + [(k, v[0]) for k, v in VARIANTS.items()]
    for name, desc in names:
        f = EV / ("cv_round1_clips.csv" if name == "ref" else f"cv_round1_abl_{name}_clips.csv")
        if not f.exists():
            print("missing", f.name)
            continue
        d = pd.read_csv(f)[["video_id", "split_group", "pr_bpm", "hr_raw", "hr_final_oof"]]
        x = d.merge(ref[["video_id", "hr_raw", "hr_final_oof"]], on="video_id", suffixes=("", "_ref")).dropna()
        row = dict(variant=name, description=desc, n=len(x))
        for est, k in (("hr_raw", "raw"), ("hr_final_oof", "final")):
            s = summ(x[est].values, x.pr_bpm.values)
            x["dd"] = np.abs(x[est] - x.pr_bpm) - np.abs(x[est + "_ref"] - x.pr_bpm)
            m, lo, hi = group_boot(x, "dd")
            row.update({f"{k}_mae": s["mae"], f"{k}_r": s["r"], f"{k}_within5": s["w5"], f"{k}_within10": s["w10"],
                        f"{k}_delta": m, f"{k}_delta_lo": lo, f"{k}_delta_hi": hi})
        rows.append(row)
    R = pd.DataFrame(rows)
    R.to_csv(EV / "ablation_round1.csv", index=False)
    return R


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--only", nargs="*", default=None)
    ap.add_argument("--table-only", action="store_true")
    a = ap.parse_args()
    if not a.table_only:
        for name, (desc, sets, gmax, feats) in VARIANTS.items():
            if a.only and name not in a.only:
                continue
            cmd = [sys.executable, str(REPO / "tools" / "freeze_round1.py"), "--cv-only", "--tag", f"abl_{name}",
                   "--workers", str(a.workers)]
            if sets:
                cmd += ["--set", *sets]
            if gmax is not None:
                cmd += ["--gamma-max", str(gmax)]
            if feats:
                cmd += ["--features", feats]
            print(f"== {name}: {desc}", flush=True)
            subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL)
    R = table()
    pd.set_option("display.width", 250)
    cols = ["variant", "n", "raw_mae", "raw_r", "raw_within5", "raw_delta", "raw_delta_lo", "raw_delta_hi",
            "final_mae", "final_r", "final_within5", "final_within10", "final_delta", "final_delta_lo", "final_delta_hi"]
    print(R[cols].round(2).to_string(index=False))


if __name__ == "__main__":
    main()
