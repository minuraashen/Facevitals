"""Codec frame-type artefact diagnostic on public data (label-free).

Ported and generalised from origin/round1-setup-lahiru `benchmarks/c5_diagnostic.py` (D41, Lahiru Jayaweera):
at 10 fps, x264 with B-frames codes a repeating I/B/B/B/P pattern whose per-frame-type colour offset repeats every
4 frames, i.e. at fs/4 = 2.5 Hz (150 bpm), inside the HR band; chrominance projections amplify it. Our SP Cup work
found the same pumping independently (docs/14 on base_architecture; dsp.detect_gop_period / BackEndConfig.gop_comb).

  python tools/codec_diagnostic.py --dataset ubfc-rppg2 --limit 6
  python tools/codec_diagnostic.py --dataset ubfc-rppg2 --conditions base c5 c5_bf c5_10fps_native

Per recording and condition (cached traces, extracted if missing, same cache as tools/run_benchmark.py):
  - spectral share: fraction of in-band power within art_hz +- 0.1 Hz over 10 s windows (5 s hop), for the
    normalised skin R/G/B, the frame-mean reference G (carries no pulse), and GREEN / POS / CHROM on the skin
    ROI; plus the share of windows whose peak falls there. White noise gives about 0.2 Hz / band width.
  - phase test: frame-level residual (x / 1 s moving mean - 1) averaged by frame index mod 4 and by encoded
    picture type (types recorded at encode time, constraints.frame_types), relative to the residual SD.
  - detected pumping period on the frame reference (dsp.detect_gop_period, in-band periods only; 0 = none).
    Not meaningful for c5_ondevice (no codec; the pipeline skips the check there).
Output: outputs/codec_diag/<dataset>/per_recording.csv and summary.csv (median over recordings).
Labels are not used.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from facevitals import dsp                                    # noqa: E402
from facevitals.config import REPO                            # noqa: E402
from facevitals.datasets import get_recordings                # noqa: E402
from facevitals.extract import load_traces                    # noqa: E402
from facevitals.hr import IDX, prepare                        # noqa: E402
from facevitals.pipeline import load_frozen                   # noqa: E402
from run_benchmark import cache_path, ensure_traces           # noqa: E402

DEFAULT_CONDITIONS = ["base", "c5", "c5_bf"]


def shares(x: np.ndarray, fs: float, band: tuple, art: tuple) -> tuple[float, float]:
    x = x - x.mean()
    f = np.fft.rfftfreq(x.size, 1 / fs)
    p = np.abs(np.fft.rfft(x * np.hanning(x.size))) ** 2
    inb = (f >= band[0]) & (f <= band[1])
    if p[inb].sum() <= 0:
        return np.nan, np.nan
    a = inb & (f >= art[0]) & (f <= art[1])
    peak = f[inb][np.argmax(p[inb])]
    return float(p[a].sum() / p[inb].sum()), float(art[0] <= peak <= art[1])


def spectral(arrays: dict, cfg, art_hz: float, win_s: float = 10.0) -> dict:
    prep = prepare({k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in arrays.items()}, cfg)
    if prep is None:
        return {}
    fs, _, R, _, _, _ = prep
    hi = min(cfg.band_hi_hz, 0.45 * fs)
    band, art = (cfg.band_lo_hz, hi), (art_hz - 0.1, art_hz + 0.1)
    L, out = int(win_s * fs), {}
    acc: dict[str, list] = {}
    for s in range(0, len(R) - L + 1, L // 2):
        seg = R[s:s + L]
        skin, frame = seg[:, IDX["skin"]], seg[:, IDX["frame"]]
        n = skin / skin.mean(0) - 1
        sig = {"skin_R": n[:, 0], "skin_G": n[:, 1], "skin_B": n[:, 2],
               "frame_G": frame[:, 1] / frame[:, 1].mean() - 1,
               "green": dsp.green(skin, fs), "pos": dsp.pos(skin, fs, cfg.proj_win_s),
               "chrom": dsp.chrom(skin, fs, cfg.proj_win_s, band[0], band[1])}
        for k, v in sig.items():
            acc.setdefault(k, []).append(shares(dsp.bandpass(v, fs, band[0], band[1]), fs, band, art))
    for k, v in acc.items():
        out[f"{k}|art_share"] = float(np.nanmean([a for a, _ in v]))
        out[f"{k}|peak_at_art"] = float(np.nanmean([b for _, b in v]))
    out["windows"] = len(next(iter(acc.values()), []))
    out["white_share"] = 0.2 / (band[1] - band[0])
    out["fs"] = fs
    return out


def phase_test(arrays: dict, types: str | None, band: tuple) -> dict:
    t, rgb, ok = arrays["t"], arrays["rgb"], arrays["face_ok"] | np.isfinite(arrays["rgb"][:, IDX["skin"], 0])
    fs = 1.0 / np.median(np.diff(t))
    w = max(3, round(fs))
    idx = np.arange(len(t))
    out = {}
    series = {"skin_R": rgb[:, IDX["skin"], 0], "skin_G": rgb[:, IDX["skin"], 1], "skin_B": rgb[:, IDX["skin"], 2],
              "frame_G": rgb[:, IDX["frame"], 1]}
    for k, x in series.items():
        good = ok & np.isfinite(x)
        if good.sum() < 4 * w:
            continue
        xi = np.interp(idx, idx[good], x[good])
        res = xi / np.convolve(xi, np.ones(w) / w, "same") - 1
        res[: w // 2 + 1] = res[-(w // 2 + 1):] = np.nan
        m = good & np.isfinite(res)
        sd = np.nanstd(res[m])
        ph = [np.nanmean(res[m & (idx % 4 == j)]) for j in range(4)]
        out[f"{k}|phase4_amp_rel"] = float((max(ph) - min(ph)) / sd) if sd > 0 else np.nan
        if types and len(types) == len(t):
            ty = np.array(list(types))
            for tp in "IPB":
                sel = m & (ty == tp)
                out[f"{k}|res_{tp}_rel"] = float(np.nanmean(res[sel]) / sd) if sel.sum() > 5 and sd > 0 else np.nan
    # only periods whose fundamental fs/P lies in the pulse band, as in hr.prepare (otherwise the 2nd harmonic of
    # a period-4 pattern is reported as period 2)
    inband = tuple(P for P in (2, 3, 4, 5, 6, 8) if band[0] <= fs / P <= band[1])
    fg = series["frame_G"]
    gop = dsp.detect_gop_period(np.nan_to_num(fg, nan=np.nanmean(fg)), periods=inband) if inband else None
    out["detected_period"] = gop if gop is not None else 0
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--conditions", nargs="+", default=DEFAULT_CONDITIONS)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--art-hz", type=float, default=0.0, help="artefact frequency (default: C5 fps / 4)")
    ap.add_argument("--no-extract", action="store_true")
    a = ap.parse_args()
    cfg, _, _ = load_frozen()
    art_hz = a.art_hz or cfg.c5.fps / 4
    recs = get_recordings(a.dataset)[: a.limit or None]
    if not recs:
        sys.exit(f"no recordings of {a.dataset} found under the data root (see docs/datasets.md)")
    rows = []
    for i, rec in enumerate(recs, 1):
        if not a.no_extract:
            ensure_traces(rec, a.conditions, cfg)
        for cond in a.conditions:
            p = cache_path(rec.dataset, cond, rec.rec_id)
            if not p.exists():
                continue
            arr = load_traces(str(p))
            c5 = (arr.get("meta") or {}).get("c5") or {}
            types = c5.get("frame_types") if isinstance(c5, dict) else None
            row = dict(rec_id=rec.rec_id, condition=cond, frame_types_head=(types or "")[:17])
            row |= spectral(arr, cfg.back, art_hz) | phase_test(arr, types, (cfg.back.band_lo_hz, cfg.back.band_hi_hz))
            rows.append(row)
        print(f"[{i}/{len(recs)}] {rec.rec_id}", flush=True)
    df = pd.DataFrame(rows)
    out = REPO / "outputs" / "codec_diag" / a.dataset
    out.mkdir(parents=True, exist_ok=True)
    df.to_csv(out / "per_recording.csv", index=False)
    summ = df.drop(columns=["rec_id", "frame_types_head"]).groupby("condition", sort=False).median(numeric_only=True)
    summ.to_csv(out / "summary.csv")
    cols = [c for c in summ.columns if c.endswith("art_share") or c.endswith("phase4_amp_rel")
            or c in ("detected_period", "white_share")]
    with pd.option_context("display.width", 200, "display.max_columns", 50):
        print(summ[cols].round(3).T.to_string())


if __name__ == "__main__":
    np.seterr(all="ignore")
    main()
