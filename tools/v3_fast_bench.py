import os
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, time, json, glob
from dataclasses import replace
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from facevitals import hr as H
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from spectraphys.fastrepo import estimate_variants
from tools.v4_estimators import ESTIMATORS

cfg, _, _ = load_frozen()
EST = REPO / "cache" / "RepPhys_V4" / "estimators"
files = [f for f in sorted(glob.glob(str(REPO / "cache/traces/base/*.npz"))) if (EST / Path(f).name).exists()]   # recordings with ground truth
maxd, maxr, n_ok, bad = 0.0, 0.0, 0, []
tf = []
for f in files:
    vid = Path(f).stem
    tr = load_traces(f)
    t0 = time.perf_counter(); out = estimate_variants(tr, cfg.back, ESTIMATORS); tf.append((time.perf_counter() - t0) * 1e3)
    z = np.load(EST / f"{vid}.npz")
    for name in ESTIMATORS:
        if f"{name}__spec" not in z.files:
            if name in out: bad.append((vid, name, "fast has variant original lacks"))
            continue
        a, b = out[name]["E"], z[f"{name}__spec"]
        if b.shape[0] != a.shape[0] and b.shape[1] == a.shape[0]: b = b.T
        if a.shape != b.shape: bad.append((vid, name, f"shape {a.shape} vs {b.shape}")); continue
        maxd = max(maxd, float(np.abs(a - b).max())); maxr = max(maxr, abs(out[name]["raw"] - float(z[f"{name}__raw"]))); n_ok += 1
print(f"equivalence over {len(files)} recordings x 10 variants: compared {n_ok}, max |spectrum diff| {maxd:.2e}, max |raw HR diff| {maxr:.2e}, mismatches {len(bad)} {bad[:3]}")
# per-recording timing, single thread: original (10 separate estimates) vs shared graph, on 30 recordings
sel = files[::10][:30]
to, tn = [], []
for f in sel:
    tr = load_traces(f)
    t0 = time.perf_counter()
    for ov in ESTIMATORS.values(): H.estimate(tr, replace(cfg.back, **ov), keep_bvp=False)
    to.append((time.perf_counter() - t0) * 1e3)
    t0 = time.perf_counter(); estimate_variants(tr, cfg.back, ESTIMATORS); tn.append((time.perf_counter() - t0) * 1e3)
s = lambda x: dict(median=float(np.median(x)), mean=float(np.mean(x)), p95=float(np.percentile(x, 95)), std=float(np.std(x)))
R = dict(n_recordings=len(sel), original_10_variants_ms=s(to), shared_graph_10_variants_ms=s(tn), speedup_median=float(np.median(to) / np.median(tn)),
         equivalence=dict(n_compared=n_ok, max_spectrum_diff=maxd, max_raw_hr_diff=maxr, mismatches=len(bad)))
json.dump(R, open(REPO / "results/SpectraPhys_V3/phase3_fast_graph.json", "w"), indent=1)
print(json.dumps(R, indent=1))
