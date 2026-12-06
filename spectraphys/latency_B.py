#!/usr/bin/env python3
"""Category B latency: regional RGB + motion arrays already in RAM -> HR candidates + ranker forward (single CPU thread)."""
import os
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import json, platform, sys, time
from pathlib import Path
import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from spectraphys.analysis import analyze
from spectraphys.pipeline import SPConfig

def mlp_forward(X, W):                                  # 16-32-16-1, NumPy only (no DL runtime at inference)
    h = np.maximum(X @ W[0] + W[1], 0); h = np.maximum(h @ W[2] + W[3], 0)
    return (h @ W[4] + W[5])[:, 0]

def main():
    import glob
    files = sorted(glob.glob(str(REPO / "cache/SpectraPhys_Lite/regions/*.npz")))[::12][:24]
    recs = []
    for f in files:
        d = np.load(f); recs.append({k: d[k] for k in d.files})
    rng = np.random.default_rng(0)
    W = [rng.standard_normal(s).astype(np.float32) * 0.1 for s in ((16, 32), (32,), (32, 16), (16,), (16, 1), (1,))]
    cfg = SPConfig()
    for r in recs[:4]:
        analyze(r, cfg)                                 # warm-up
    tot, stages, ranker, n_params = [], {}, [], sum(w.size for w in W)
    for rep in range(5):
        for r in recs:
            tm = {}
            t0 = time.perf_counter(); o = analyze(r, cfg, tm=tm)
            t1 = time.perf_counter(); mlp_forward(o["X"], W); t2 = time.perf_counter()
            tot.append((t2 - t0) * 1e3); ranker.append((t2 - t1) * 1e3)
            for k, v in tm.items():
                stages.setdefault(k, []).append(v)
    tot = np.array(tot)
    cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    out = dict(category="B signal-processing (regional arrays in RAM -> HR)", cpu=cpu, threads=1, python=platform.python_version(),
               numpy=np.__version__, n_recordings=len(recs), n_measurements=len(tot), mlp_params=int(n_params),
               total_ms=dict(mean=float(tot.mean()), median=float(np.median(tot)), std=float(tot.std()), p95=float(np.percentile(tot, 95))),
               ranker_forward_ms=float(np.mean(ranker)), stages_ms={k: dict(median=float(np.median(v)), mean=float(np.mean(v))) for k, v in stages.items()})
    (REPO / "results/SpectraPhys_Lite").mkdir(parents=True, exist_ok=True)
    json.dump(out, open(REPO / "results/SpectraPhys_Lite/latency_B.json", "w"), indent=1)
    print(json.dumps(out, indent=1))

if __name__ == "__main__":
    main()
