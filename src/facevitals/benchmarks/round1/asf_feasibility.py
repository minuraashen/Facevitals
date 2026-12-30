"""P3-2 feasibility (D65): ASF synthetic checks (F-b) and activity diagnostic on the D41/D52 traces (F-a).

    python -m facevitals.benchmarks.round1.asf_feasibility

F-b (required): pulse preservation and no attraction on synthetic signals, CHROM path with / without
ASF. F-a (descriptive): which R bins ASF would suppress on original / frame-skip / C5 / C5-without-
B-frame F1 traces; reference HR used only after the fact. F-c (UBFC replay) runs in ``hr_asf``.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

from facevitals.rppg.classical.asf import A_MAX, asf
from facevitals.rppg.classical.chrom import chrom
from facevitals.signal.detrend import detrend_signal
from facevitals.signal.filters import HR_BAND_HZ, bandpass
from facevitals.signal.resample import resample_uniform
from facevitals.signal.spectrum import dominant_frequency

DC = np.array([180.0, 120.0, 100.0])
BLOOD = np.array([0.33, 0.77, 0.53]) / 0.77  # G component = 1
HRS = (48.3, 72.4, 97.3, 120.6, 149.6, 170.2)
FS_LIST = (10.0, 20.0, 30.0)
TRACES = Path("outputs/diagnostics/c5_reference/20261202-165118/traces")
OUT_ROOT = Path("outputs/diagnostics/asf_feasibility")


def hr(rgb: np.ndarray, fs: float, use_asf: bool) -> float:
    x = asf(rgb) if use_asf else rgb
    w = bandpass(detrend_signal(chrom(x, fs), fs, "smoothness_priors", 0.5), fs, HR_BAND_HZ, order=2)
    return 60 * dominant_frequency(w, fs, HR_BAND_HZ)


def synth(fs, phase_bpm, g_amp, noise, seed, n_s=10.0, dist=None):
    t = np.arange(int(n_s * fs)) / fs
    ph = 2 * np.pi * np.cumsum(np.full(t.size, 1.0) * np.asarray(phase_bpm)) / 60 / fs
    rgb = DC * (1 + g_amp * np.sin(ph + 0.7)[:, None] * BLOOD)
    rng = np.random.default_rng(seed)
    if dist is not None:
        rgb = rgb + DC * dist(t.size)[:, None] * np.array([1.0, 0.0, -1.0])
    return rgb + rng.normal(0, noise, rgb.shape) * DC


def synthetic() -> tuple[pd.DataFrame, dict]:
    rows = []
    for fs in FS_LIST:
        n = int(10 * fs)
        for g_amp in (1e-3, 2e-3):
            for bpm in HRS:
                for seed in range(5):
                    x = synth(fs, bpm, g_amp, 2e-4, seed)
                    rows.append({"case": "pulse", "fs": fs, "g_amp": g_amp, "true": bpm, "seed": seed,
                                 "chrom": hr(x, fs, False), "asf": hr(x, fs, True)})
            ramp = np.linspace(72, 90, n)
            for seed in range(5):
                x = synth(fs, ramp, g_amp, 2e-4, seed)
                rows.append({"case": "ramp", "fs": fs, "g_amp": g_amp, "true": float(np.median(ramp)), "seed": seed,
                             "chrom": hr(x, fs, False), "asf": hr(x, fs, True)})
        for seed in range(40):
            x = synth(fs, 72.0, 0.0, 1e-3, 100 + seed)
            rows.append({"case": "noise", "fs": fs, "g_amp": 0.0, "true": np.nan, "seed": seed,
                         "chrom": hr(x, fs, False), "asf": hr(x, fs, True)})
    for seed in range(10):  # period-4 R/B disturbance at 10 fps (mechanism, reported)
        x = synth(10.0, 72.4, 1e-3, 2e-4, seed, dist=lambda n: 0.01 * np.tile([1.0, -1 / 3, -1 / 3, -1 / 3],
                                                                               n // 4 + 1)[:n])
        rows.append({"case": "period4", "fs": 10.0, "g_amp": 1e-3, "true": 72.4, "seed": seed,
                     "chrom": hr(x, 10.0, False), "asf": hr(x, 10.0, True)})
    d = pd.DataFrame(rows)
    p = d[d.case.isin(["pulse", "ramp"])]
    agree = float(np.mean(np.abs(p.asf - p.chrom) <= 1.0))
    worse = float(np.max(np.abs(p.asf - p.true) - np.abs(p.chrom - p.true)))
    nz = d[d.case == "noise"]
    conc = max(float(np.max(np.histogram(nz[nz.fs == fs].asf, bins=np.arange(40, 190, 10))[0]) / (nz.fs == fs).sum())
               for fs in FS_LIST)
    conc_chrom = max(float(np.max(np.histogram(nz[nz.fs == fs].chrom, bins=np.arange(40, 190, 10))[0])
                           / (nz.fs == fs).sum()) for fs in FS_LIST)
    p4 = d[d.case == "period4"]
    res = {"agree_within_1bpm_frac": agree, "max_extra_error_bpm": worse,
           "noise_max_10bpm_bin_frac_asf": conc, "noise_max_10bpm_bin_frac_chrom": conc_chrom,
           "period4_chrom_within3_frac": float(np.mean(np.abs(p4.chrom - 72.4) <= 3)),
           "period4_asf_within3_frac": float(np.mean(np.abs(p4.asf - 72.4) <= 3)),
           "period4_chrom_median": float(p4.chrom.median()), "period4_asf_median": float(p4.asf.median())}
    res["F_b_pass"] = bool(agree >= 0.95 and worse <= 1.0 and conc <= 0.25)
    return d, res


def activity() -> pd.DataFrame:
    man = pd.read_csv("datasets/manifests/manifest.csv").set_index("clip_id")
    rows = []
    for f in sorted(TRACES.glob("*.npz")):
        cond, ds, cid = f.stem.split("__")
        d = np.load(f)
        t, face = d["t"], d["face"][:, 1, :]
        ok = np.all(np.isfinite(face), 1)
        if ok.sum() < 20:
            continue
        _g, x, fs = resample_uniform(t[ok], face[ok])
        ref = float(man.loc[cid, "hr_bpm"]) if cid in man.index else np.nan
        n = round(10 * fs)
        for i0 in range(0, x.shape[0] - n + 1, round(5 * fs)):
            w = x[i0:i0 + n]
            if not np.all(w.mean(0) > 0):
                continue
            r = w[:, 0] / w[:, 0].mean() - 1
            amp = np.abs(np.fft.rfft(r)) / n
            fr = np.fft.rfftfreq(n, 1 / fs)
            band = (fr >= HR_BAND_HZ[0]) & (fr <= HR_BAND_HZ[1])

            def supp(f0, tol=0.1, amp=amp, fr=fr):
                m = np.abs(fr - f0) <= tol
                return bool(m.any() and amp[m].max() >= A_MAX)

            rows.append({"condition": cond, "dataset": ds, "clip_id": cid, "fs": fs, "start_s": i0 / fs,
                         "inband_suppressed_frac": float(np.mean(amp[band] >= A_MAX)),
                         "artefact_bin_suppressed": supp(fs / 4) if fs / 4 <= HR_BAND_HZ[1] + 0.1 else None,
                         "pulse_bin_suppressed": supp(ref / 60) if np.isfinite(ref) else None,
                         "max_inband_amp": float(amp[band].max())})
    return pd.DataFrame(rows)


def main() -> int:
    syn, res = synthetic()
    act = activity()
    out = OUT_ROOT / datetime.now().strftime("%Y%m%d-%H%M%S")
    out.mkdir(parents=True)
    syn.to_csv(out / "synthetic.csv", index=False)
    act.to_csv(out / "activity_windows.csv", index=False)
    summ = act.groupby(["condition", "dataset"]).agg(
        windows=("clip_id", "size"), fs=("fs", "median"), inband_supp=("inband_suppressed_frac", "mean"),
        any_inband_supp=("inband_suppressed_frac", lambda v: float(np.mean(v > 0))),
        artefact_supp=("artefact_bin_suppressed", lambda v: float(np.mean(v.dropna().astype(bool)))
                       if v.notna().any() else np.nan),
        pulse_supp=("pulse_bin_suppressed", lambda v: float(np.mean(v.dropna().astype(bool)))),
        max_amp_median=("max_inband_amp", "median")).reset_index()
    c5 = summ[summ.condition == "c5"]
    res["F_a_c5_artefact_suppressed_frac"] = float(np.average(c5.artefact_supp, weights=c5.windows)) if len(c5) else None
    res["F_a_targets_c5"] = bool(res["F_a_c5_artefact_suppressed_frac"] is not None
                                 and res["F_a_c5_artefact_suppressed_frac"] >= 0.5)
    (out / "summary.json").write_text(json.dumps({"synthetic": res, "activity": summ.to_dict("records")}, indent=2,
                                                 default=float))
    pd.set_option("display.width", 200)
    print(json.dumps(res, indent=1, default=float), file=sys.stderr)
    print(summ.round(4).to_string(index=False), file=sys.stderr)
    print(f"wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
