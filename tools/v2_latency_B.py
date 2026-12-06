import os
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, time, glob, json, pickle
from dataclasses import replace
from pathlib import Path
import numpy as np
REPO = Path("/home/sanugi/facevitals/Facevitals"); sys.path.insert(0, str(REPO))
from facevitals import hr as H
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from spectraphys.analysis import analyze
from spectraphys.pipeline import SPConfig
from tools.v2_pool import repo_feats
from tools.v4_estimators import ESTIMATORS
from sklearn.ensemble import HistGradientBoostingRegressor

cfg0, _, _ = load_frozen()
ids = [Path(p).stem for p in sorted(glob.glob(str(REPO / "cache/traces/base/*.npz")))[::14][:20]]
pool = pickle.load(open(REPO / "cache/SpectraPhys_V2/pool.pkl", "rb"))["rec"]
ids = [v for v in ids if v in pool][:16]
trs = {v: load_traces(str(REPO / f"cache/traces/base/{v}.npz")) for v in ids}
regs = {v: {k: np.load(REPO / f"cache/SpectraPhys_Lite/regions/{v}.npz")[k] for k in np.load(REPO / f"cache/SpectraPhys_Lite/regions/{v}.npz").files} for v in ids}
# GBT inference timing: fit once on the whole pool (timing only), then time predict on one recording's candidates
tr = [v for v in pool.values() if v["split"] != "test"]
Xa = np.concatenate([v["X"] for v in tr]); ya = np.concatenate([np.exp(-np.abs(v["freqs"] - v["ref"]) / 4) for v in tr])
g = HistGradientBoostingRegressor(max_depth=3, max_iter=80, learning_rate=0.08, random_state=0).fit(Xa, ya)
def T(fn, reps):
    fn(); t = []
    for _ in range(reps):
        a = time.perf_counter(); fn(); t.append((time.perf_counter() - a) * 1e3)
    return dict(median=float(np.median(t)), mean=float(np.mean(t)), p95=float(np.percentile(t, 95)), std=float(np.std(t)))
R = {}
R["SpectraPhys DSP + features (analyze, with injected repo candidates)"] = T(lambda: [analyze(regs[v], SPConfig(), extra_freqs=pool[v]["freqs"]) for v in ids], 3)
R["repository estimator, HR_base (frozen config, 1 variant)"] = T(lambda: [H.estimate(trs[v], cfg0.back, keep_bvp=False) for v in ids], 3)
def all_variants():
    for v in ids:
        for ov in ESTIMATORS.values():
            H.estimate(trs[v], replace(cfg0.back, **ov), keep_bvp=False)
R["repository estimator, all 10 variants used for the repo features"] = T(all_variants, 2)
Xone = pool[ids[0]]["X"]
R["GBT ranker predict (one recording)"] = T(lambda: g.predict(Xone), 200)
n = len(ids)
for k in list(R):
    if "GBT" in k: continue
    for s in ("median", "mean", "p95", "std"): R[k][s] /= n          # per recording
R["note"] = f"times per 30-second recording, averaged over {n} recordings; repository traces and regional arrays already in RAM; 1 thread"
cpu = [l.split(':')[1].strip() for l in open('/proc/cpuinfo') if l.startswith('model name')][0]
R["cpu"] = cpu
json.dump(R, open(REPO / "results/SpectraPhys_V2/latency_B.json", "w"), indent=1)
print(json.dumps(R, indent=1))
