import os
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
import sys, time, glob, json, platform
from pathlib import Path
import numpy as np, pandas as pd
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from facevitals import hr as H
from facevitals.extract import load_traces
from spectraphys.final_pipeline import FinalEstimator
from spectraphys import fastrepo as F

fe = FinalEstimator()
froz = pd.read_csv(REPO / "outputs/eval/frozen_base.csv").set_index("video_id")
files = [f for f in sorted(glob.glob(str(REPO / "cache/traces/base/*.npz"))) if Path(f).stem in froz.index]
trs = {Path(f).stem: load_traces(f) for f in files}
# equivalence with the repository frozen pipeline on every labelled train-split recording
d_final = [abs(fe(trs[v])["hr"] - froz.loc[v, "hr_final"]) for v in trs]; d_raw = [abs(fe(trs[v])["hr_raw"] - froz.loc[v, "hr_raw"]) for v in trs]
print(f"equivalence with frozen repository pipeline on {len(trs)} recordings: max |final| {max(d_final):.2e}, max |raw| {max(d_raw):.2e}")
# per-recording latency, category B (regional/ROI arrays + motion already in RAM -> final HR), 1 thread
ids = list(trs)[::2][:100]
for v in ids[:5]: fe(trs[v])
def lap(fn):
    t = time.perf_counter(); r = fn(); return r, (time.perf_counter() - t) * 1e3
tot, st = [], {"prepare (gap fill, resample, despike)": [], "bandpass + CHROM/POS + references": [], "window regression + batched FFT + fusion + Viterbi": [], "confidence + shrinkage": []}
for rep in range(3):
    for v in ids:
        tr = trs[v]
        t0 = time.perf_counter()
        prep, t_prep = lap(lambda: H.prepare(tr, fe.b))
        fs, tu, R, Mo, valid, info = prep
        _, t_all = lap(lambda: F.estimate_variants(tr, fe.b, {"base8": {}}, prep))
        t_cal = (time.perf_counter() - t0) * 1e3
        tot.append(lap(lambda: fe(tr))[1]); st["prepare (gap fill, resample, despike)"].append(t_prep); st["window regression + batched FFT + fusion + Viterbi"].append(t_all)
s = lambda x: dict(median=float(np.median(x)), mean=float(np.mean(x)), p95=float(np.percentile(x, 95)), std=float(np.std(x)), n=len(x))
cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
R_ = dict(category="B: ROI/regional traces in RAM -> final HR (shared-graph repository estimator + confidence-gated prior)", cpu=cpu, threads=1, python=platform.python_version(), numpy=np.__version__,
          n_recordings=len(ids), repeats=3, total_ms=s(tot), prepare_ms=s(st["prepare (gap fill, resample, despike)"]), estimate_shared_graph_ms=s(st["window regression + batched FFT + fusion + Viterbi"]),
          equivalence=dict(n=len(trs), max_final_diff=float(max(d_final)), max_raw_diff=float(max(d_raw))))
json.dump(R_, open(REPO / "results/SpectraPhys_V3/latency_B_final.json", "w"), indent=1)
print(json.dumps(R_, indent=1))
