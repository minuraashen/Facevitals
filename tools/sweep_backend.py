"""Back-end configuration sweep on the TRAIN split only (out-of-fold), from cached traces.

Each variant changes BackEndConfig fields. Variants are compared on out-of-fold MAE together with r,
% within 5 bpm and the HEVC/H.264 strata, so a variant cannot "win" by shrinking to the mean.
Usage: python tools/sweep_backend.py --condition base [--variants name ...]
Writes outputs/eval/sweep_<condition>.csv.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from facevitals import evaluation as ev, metrics  # noqa: E402

BASE = dict(win_s=8.0, skin_floor=0.7)
FZ = dict(BASE, regress_ridge=0.05, band_lo_hz=0.5, band_hi_hz=3.3, gop_comb="off")   # = config/round1_frozen.json
VARIANTS = {
    "default": {},
    "combo1": BASE,
    "c1_motion_d": dict(BASE, regress=("bg", "motion", "motion_d")),
    "c1_bg_chrom": dict(BASE, regress=("bg", "bg_chrom", "motion")),
    "c1_all": dict(BASE, regress=("bg", "bg_chrom", "motion", "motion_d")),
    "c1_skin_luma": dict(BASE, regress=("bg", "motion", "skin_luma")),
    "c1_win6": dict(BASE, win_s=6.0),
    "c1_proj1.0": dict(BASE, proj_win_s=1.0),
    "c1_proj3.2": dict(BASE, proj_win_s=3.2),
    "c1_rulebook": dict(BASE, band_lo_hz=0.7, bpm_lo=42.0),
    "frozen": dict(BASE, regress_ridge=0.05),
    "frozen_gop_off": dict(BASE, regress_ridge=0.05, gop_comb="off"),
    "frozen_gop_comb": dict(BASE, regress_ridge=0.05, gop_comb="comb"),
    # filter edges outside the 40-180 bpm search range (0.65/3.0 Hz cost 4.7 dB at 40 bpm and 6 dB at 180 bpm)
    "frozen_wide": dict(BASE, regress_ridge=0.05, band_lo_hz=0.55, band_hi_hz=3.2),
    "frozen_wide2": dict(BASE, regress_ridge=0.05, band_lo_hz=0.5, band_hi_hz=3.3),
    # peak selection (step 1 of the improvement plan), relative to the frozen configuration "fz"
    **{name: dict(FZ, **o) for name, o in {
        "fz": {}, "fz_geo": dict(fusion="geo"), "fz_h0.5": dict(harmonic_weight=0.5),
        "fz_h0.25": dict(harmonic_weight=0.25), "fz_h1": dict(harmonic_weight=1.0), "fz_geo_h0.5": dict(fusion="geo", harmonic_weight=0.5), "fz_geo_h0.25": dict(fusion="geo", harmonic_weight=0.25),
        "fz_win12": dict(win_s=12.0), "fz_win16": dict(win_s=16.0), "fz_win20": dict(win_s=20.0)}.items()},
    # textbook baselines (benchmark): one projection on the face-skin mask, rule-book band, no artefact
    # regression, no ROI fusion, clip HR = peak of the window-averaged spectrum
    **{f"plain_{mth}": dict(win_s=8.0, methods=(mth,), method_weights=(1.0,), rois=("skin",), regress=(),
                             gop_comb="off", band_lo_hz=0.7, band_hi_hz=3.0, bpm_lo=42.0)
       for mth in ("pos", "chrom", "green")},
    "c1_bgpos": dict(BASE, regress=("bg_pos", "motion")),
    "c1_bggreen": dict(BASE, regress=("bg_green", "motion")),
    "c1_ridge0.01": dict(BASE, regress_ridge=0.01),
    "c1_ridge0.05": dict(BASE, regress_ridge=0.05),
    "c1_ridge0.2": dict(BASE, regress_ridge=0.2),
    "c1_all_ridge0.05": dict(BASE, regress=("bg", "bg_chrom", "motion", "motion_d"), regress_ridge=0.05),
    "chrom_only": dict(methods=("chrom",), method_weights=(1.0,)),
    "pos_only": dict(methods=("pos",), method_weights=(1.0,)),
    "chrom_skin": dict(methods=("chrom",), method_weights=(1.0,), rois=("skin",)),
    "no_regress": dict(regress=()),
    "regress_motion": dict(regress=("motion",)),
    "regress_bg": dict(regress=("bg",)),
    "coherence": dict(coherence=True),
    "win8": dict(win_s=8.0),
    "win15": dict(win_s=15.0),
    "band_rulebook": dict(band_lo_hz=0.7, bpm_lo=42.0),
    "skin_floor_0.7": dict(skin_floor=0.7),
    "skin_floor_0.2": dict(skin_floor=0.2),
}


def summarise(name: str, df: pd.DataFrame) -> list[dict]:
    out = []
    dev = ev.device(df)
    for col in ("hr_raw", "hr_track_median", "hr_prior0.5", "hr_prior1"):
        s = metrics.summary(df[col], df.pr_bpm)
        hd, lo = dev.str.endswith(">=1080p"), dev.str.endswith("<=848x480")     # HD recordings vs 848x480 phone clips
        sh = metrics.summary(df.loc[hd, col], df.loc[hd, "pr_bpm"])
        sl = metrics.summary(df.loc[lo, col], df.loc[lo, "pr_bpm"])
        sn = metrics.summary(df.loc[df.group == "N", col], df.loc[df.group == "N", "pr_bpm"])
        sa = metrics.summary(df.loc[df.group == "AB", col], df.loc[df.group == "AB", "pr_bpm"])
        out.append(dict(variant=name, estimator=col, n=s["n"], mae=s["mae"], rmse=s["rmse"], r=s["r"],
                        within5=s["within5"], within10=s["within10"], mae_hevc=sh.get("mae"), r_hevc=sh.get("r"),
                        w5_hevc=sh.get("within5"), mae_h264=sl.get("mae"), r_h264=sl.get("r"),
                        n_N=sn["n"], mae_N=sn.get("mae"), r_N=sn.get("r"), n_AB=sa["n"], mae_AB=sa.get("mae"), r_AB=sa.get("r")))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--condition", default="base")
    ap.add_argument("--variants", nargs="*")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--tag", default="", help="suffix of the output csv (keeps earlier sweeps)")
    a = ap.parse_args()
    m = ev.load_table(a.condition, include_test=False)
    allrows = []
    for n in a.variants or list(VARIANTS):
        df, spectra = ev.run_all(m, VARIANTS[n], a.workers)
        df["hr_prior0.5"] = ev.prior_estimates(df, spectra, 0.5)
        df["hr_prior1"] = ev.prior_estimates(df, spectra, 1.0)
        rows = summarise(n, df)
        allrows += rows
        r, p = rows[0], rows[2]
        print(f"{n:16s} raw MAE {r['mae']:5.2f} r {r['r']:.3f} w5 {r['within5']:.2f} | HD MAE {r['mae_hevc']:5.2f} "
              f"r {r['r_hevc']:.2f} w5 {r['w5_hevc']:.2f} | 480p MAE {r['mae_h264']:5.2f} r {r['r_h264']:.2f} "
              f"| N {r['mae_N'] or float('nan'):5.2f} r {r['r_N'] or float('nan'):.2f} | AB {r['mae_AB'] if r['mae_AB'] is not None else float('nan'):5.2f} "
              f"r {r['r_AB'] if r['r_AB'] is not None else float('nan'):.2f} | prior0.5 MAE {p['mae']:5.2f} r {p['r']:.3f}", flush=True)
    out = REPO / "outputs" / "eval" / f"sweep_{a.condition}{'_' + a.tag if a.tag else ''}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(allrows).to_csv(out, index=False)
    mp = m.pr_bpm
    print(f"\ntrain videos {len(m)}; mean-predictor MAE (in-sample) {np.mean(np.abs(mp - mp.mean())):.2f}; "
          f"N {np.mean(np.abs(mp[m.group == 'N'] - mp.mean())):.2f}; AB {np.mean(np.abs(mp[m.group == 'AB'] - mp.mean())):.2f}")


if __name__ == "__main__":
    main()
