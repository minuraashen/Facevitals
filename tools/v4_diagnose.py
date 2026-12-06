#!/usr/bin/env python3
"""V4 diagnosis: clip-level MAE/bias of each projection method on the full-skin ROI, causal vs offline filtering,
plus the new ClassicalBranch, on the 238 train+validation recordings (test split untouched)."""
from __future__ import annotations

import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from dsp.classical import ClassicalBranch, ROI_ORDER
from dsp.chrom import chrom_offline, green_offline
from dsp.more_methods import windowed
from dsp.nlms import nlms_cancel
from dsp.pos import pos_offline
from facevitals import evaluation as ev

ROIS = ("skin", "lfh", "rmal", "lmal")


def _job(path):
    d = np.load(path)
    cache = {k: d[k] for k in ("t", "rgb", "cnt", "motion")}
    br = ClassicalBranch()
    out = {}
    for causal in (False, True):
        prep = br.prepare(cache, 20.0, causal)
        if prep is None:
            continue
        refs = br.references(prep["rgb"], prep["motion"], 20.0, causal)
        for roi in ROIS:
            x = prep["rgb"][:, ROI_ORDER.index(roi)]
            sig = {"green": green_offline(x, 20.0), "pos": pos_offline(x, 20.0, 1.6, causal=causal),
                   "chrom": chrom_offline(x, 20.0, 1.6, causal=causal)}
            for m in ("omit", "lgi", "pbv"):
                sig[m] = windowed(x, 20.0, m)
            sig["pos_nlms"] = nlms_cancel(sig["pos"], refs, br.cfg.nlms_order, br.cfg.nlms_eta, gate_threshold=br.cfg.nlms_gate_threshold)
            for m, s in sig.items():
                spec, _ = br.window_spectra(br.bandpass(s, 20.0, causal), 20.0, 10.0, 1.0)
                out[f"{m}|{roi}|{'causal' if causal else 'offline'}"] = br.clip_hr(spec) if len(spec) else np.nan
        r = br.process(cache, causal=causal)
        out[f"branch_fused|all|{'causal' if causal else 'offline'}"] = r["clip_hr"]
    return out


def main():
    m = ev.load_table("base", include_test=False)
    with ProcessPoolExecutor(12) as ex:
        outs = list(ex.map(_job, [str(Path(p).resolve()) for p in m.trace]))
    rows = []
    for r, o in zip(m.itertuples(), outs):
        for k, v in o.items():
            meth, roi, mode = k.split("|")
            rows.append(dict(video_id=r.video_id, ref=r.pr_bpm, method=meth, roi=roi, mode=mode, est=v))
    d = pd.DataFrame(rows)
    out = REPO / "results" / "RepPhys_V4"; out.mkdir(parents=True, exist_ok=True)
    d.to_csv(out / "diagnose_methods.csv", index=False)
    d["err"] = d.est - d.ref
    g = d.groupby(["method", "roi", "mode"]).agg(n=("err", "count"), mae=("err", lambda x: x.abs().mean()), bias=("err", "mean"),
                                                   est_median=("est", "median"), r=("est", lambda x: np.nan)).reset_index()
    for i, row in g.iterrows():
        s = d[(d.method == row.method) & (d.roi == row.roi) & (d["mode"] == row["mode"])].dropna(subset=["est"])
        g.loc[i, "r"] = np.corrcoef(s.est, s.ref)[0, 1] if len(s) > 3 else np.nan
    g = g.drop(columns=[]).round(2)
    g.to_csv(out / "diagnose_summary.csv", index=False)
    pd.set_option("display.width", 200); pd.set_option("display.max_rows", 200)
    print(g[g.roi.isin(["skin", "all"])].sort_values(["mode", "mae"]).to_string(index=False))
    print("ref median", d.drop_duplicates("video_id").ref.median())


if __name__ == "__main__":
    main()
