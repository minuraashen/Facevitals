#!/usr/bin/env python3
"""PhysRecover B (stable skin sampling) and C (robust / noise-aware pixel aggregation), screened on the cached 36x36 face crops.
Only the full-skin ROI trace is replaced (the repository gives it weight >= 0.7); everything else (other ROIs, references, DSP) is the frozen
repository pipeline. All variants use the SAME crop pixels, so differences are due to the aggregation. Crop-derived traces are coarser than
the full-resolution ones the repository uses, so absolute MAE differs from the 11.93 baseline; compare variants against 'B0 ordinary mean'."""
from __future__ import annotations

import json, sys, time, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from datasets.metadata import build_split_table, load_manifest
from facevitals import hr as H
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from utils.metrics import hr_metrics, paired_mae_difference
RES = REPO / "results" / "PhysRecover"
CACHE = next((REPO / "cache" / "repphys").glob("*/"))


def gate_valid(crops, skin):
    mx, mn = crops.max(-1), crops.min(-1)
    valid = (mx < 250) & (mn > 2)
    R, G, B = crops[..., 0], crops[..., 1], crops[..., 2]
    Cr = 0.5 * R - 0.4187 * G - 0.0813 * B; Cb = -0.1687 * R - 0.3313 * G + 0.5 * B
    sel = skin & valid
    c0 = np.median(Cr[sel]) if sel.sum() > 100 else np.median(Cr); b0 = np.median(Cb[sel]) if sel.sum() > 100 else np.median(Cb)
    gate = (np.abs(Cr - c0) < 12) & (np.abs(Cb - b0) < 12)
    return valid, gate


def wmean(crops, w, min_n=6.0):
    s = w.sum(1)
    m = (w[..., None] * crops).sum(1) / np.maximum(s, 1e-9)[:, None]
    m[s < min_n] = np.nan
    return m


def variants(crops, skin):
    T, P, _ = crops.shape
    valid, gate = gate_valid(crops, skin)
    M0 = (skin & valid & gate).astype(float)
    out = {"B0 ordinary mean (frame-dependent skin mask)": wmean(crops, M0)}
    p = (skin & valid).mean(0)                                                               # per-pixel skin-membership probability over the clip
    st = (p >= 0.8)[None] & valid & gate
    out["B1 temporally stable mask (pixels in the mask >= 80% of frames)"] = wmean(crops, st.astype(float))
    ema = np.zeros((T, P)); a = 1 - np.exp(-1 / 20.0); e = skin[0].astype(float)
    for t in range(T):
        e = e + a * (skin[t] - e); ema[t] = e
    out["B3 soft skin-probability weights (EMA 1 s)"] = wmean(crops, ema * valid * gate)
    out["B4 stable-pixel aggregation (membership >= 95%)"] = wmean(crops, ((p >= 0.95)[None] & valid & gate).astype(float))
    Y = crops @ np.array([0.299, 0.587, 0.114])
    Ym = np.where(M0 > 0, Y, np.nan)
    lo, hi = np.nanpercentile(Ym, 10, axis=1), np.nanpercentile(Ym, 90, axis=1)
    out["C trimmed mean (central 80% by luminance)"] = wmean(crops, M0 * ((Y >= lo[:, None]) & (Y <= hi[:, None])))
    med = np.nanmedian(Ym, axis=1); mad = 1.4826 * np.nanmedian(np.abs(Ym - med[:, None]), axis=1) + 1e-6
    out["C Huber-weighted mean"] = wmean(crops, M0 * np.minimum(1.0, 1.345 * mad[:, None] / (np.abs(Y - med[:, None]) + 1e-9)))
    g = crops.reshape(T, 6, 6, 6, 6, 3); mm = M0.reshape(T, 6, 6, 6, 6)
    pm = np.where(mm[..., None] > 0, g, np.nan).transpose(0, 1, 3, 2, 4, 5).reshape(T, 36, 36, 3)
    cnt = (mm > 0).transpose(0, 1, 3, 2, 4).reshape(T, 36, 36).sum(-1)
    pmed = np.nanmedian(pm, axis=2); pmed[cnt < 3] = np.nan                                  # patch-wise median
    ok = np.isfinite(pmed[..., 0]); m = np.nanmean(pmed, axis=1); m[ok.sum(1) < 2] = np.nan
    out["C patch-wise median (6x6 px patches)"] = m
    hp = np.diff(crops, axis=0)                                                              # temporal high-pass noise proxy per pixel
    s2 = np.maximum((hp ** 2).mean((0, 2)) / 2, 1e-3)
    wn = (st if st.sum() else M0.astype(bool)) / s2[None]
    out["C inverse-noise-variance weights (stable mask)"] = wmean(crops, wn)
    diag = dict(iou_B0=float(np.mean([(M0[t] * M0[t - 1]).sum() / max(((M0[t] + M0[t - 1]) > 0).sum(), 1) for t in range(1, T)])),
                iou_B1=float(np.mean([(st[t] * st[t - 1]).sum() / max(((st[t] | st[t - 1])).sum(), 1) for t in range(1, T)])),
                count_cv_B0=float(M0.sum(1).std() / max(M0.sum(1).mean(), 1)), count_cv_B1=float(st.sum(1).std() / max(st.sum(1).mean(), 1)))
    return out, diag


def jump(trace):
    g = trace[:, 1]; g = g[np.isfinite(g)]
    return float(np.median(np.abs(np.diff(g))) / (np.median(g) + 1e-9)) if len(g) > 3 else np.nan


def job(vid):
    cfg, _, _ = load_frozen(); b = cfg.back
    tr = load_traces(str(REPO / f"cache/traces/base/{vid}.npz")); z = np.load(CACHE / f"{vid}.npz")
    crops = z["crops"].reshape(len(z["t"]), -1, 3).astype(np.float64); skin = z["skin"].reshape(len(z["t"]), -1).astype(bool)
    V, diag = variants(crops, skin); res = {}
    for name, trace in V.items():
        t2 = {k: (v.copy() if isinstance(v, np.ndarray) else v) for k, v in tr.items()}
        t2["rgb"][:, 0] = trace; t2["cnt"][:, 0] = np.where(np.isfinite(trace[:, 0]), 100.0, 0.0)
        try:
            r = H.estimate(t2, b, keep_bvp=False); res[name] = (r.clip_hr_raw, jump(trace)) if r else (np.nan, np.nan)
        except Exception:
            res[name] = (np.nan, np.nan)
    res["REPO full-resolution skin ROI (reference, not crop-derived)"] = (H.estimate(tr, b, keep_bvp=False).clip_hr_raw, jump(tr["rgb"][:, 0]))
    return vid, res, diag


def main():
    t0 = time.time(); t = build_split_table(load_manifest()); t = t[t.split != "test"].reset_index(drop=True)
    vids = t.video_id.tolist(); ref = t.pr_bpm.values.astype(float); groups = t.split_group.values
    with ProcessPoolExecutor(3) as ex:
        out = list(ex.map(job, vids))
    names = list(out[0][1].keys()); rows = []
    base = np.array([o[1]["B0 ordinary mean (frame-dependent skin mask)"][0] for o in out])
    fill = lambda a: np.where(np.isfinite(a), a, np.nanmean(ref))
    for n in names:
        hr = np.array([o[1][n][0] for o in out]); jm = np.nanmedian([o[1][n][1] for o in out]); m = hr_metrics(fill(hr), ref, groups=groups, n_boot=1000)
        d = paired_mae_difference(np.abs(fill(base) - ref), np.abs(fill(hr) - ref), groups, n_boot=1000)
        e = np.abs(fill(hr) - ref)
        rows.append(dict(variant=n, n_failed=int((~np.isfinite(hr)).sum()), raw_mae=m["mae"], lo=m["mae_ci_lo"], hi=m["mae_ci_hi"], pearson=m["pearson"], gain_vs_B0=d["diff"], gain_lo=d["ci_lo"], gain_hi=d["ci_hi"],
                         median_green_jump=jm, mae_lt60=e[ref < 60].mean(), mae_80_100=e[(ref >= 80) & (ref < 100)].mean(), mae_ge100=e[ref >= 100].mean()))
    R = pd.DataFrame(rows).round(3); R.to_csv(RES / "pixel_aggregation_results.csv", index=False)
    D = pd.DataFrame([dict(video_id=o[0], **o[2]) for o in out]); D.to_csv(RES / "mask_stability_diagnostics.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_colwidth", 70)
    print(R.round(2).to_string(index=False)); print("mask diagnostics (median over recordings):", D.drop(columns="video_id").median().round(3).to_dict()); print(f"done in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
