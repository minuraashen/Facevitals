import os
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", GLOG_minloglevel="2")
import sys, time, json, platform
from pathlib import Path
import cv2, numpy as np, pandas as pd
cv2.setNumThreads(1)
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from facevitals.config import Config
from facevitals.extract import _Branch
from facevitals.video import iter_frames
from spectraphys.final_pipeline import FinalEstimator

m = pd.read_csv(REPO / "Dataset/subjects_manifest.csv"); m = m[(m.has_video == 1) & (m.has_gt == 1)]
big = np.maximum(m.width, m.height)
sel = pd.concat([m[(m.codec == "h264") & (big < 1000) & (m.duration_s > 29)].head(2), m[(m.codec == "hevc") & (big >= 1900) & (big < 2000) & (m.duration_s > 29)].head(2)])
fe = FinalEstimator(); cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
# warm-up of the estimator (filter design caches) on a cached trace
from facevitals.extract import load_traces
tw = load_traces(str(REPO / "cache/traces/base/S_N12_Resting.npz")); [fe(tw) for _ in range(3)]
rows = []
for r in sel.itertuples():
    path = str(REPO / "Dataset" / r.path); br = _Branch(r.video_id, "base", Config(), 0)
    gen = iter_frames(path, 30.0); dec, push = [], []; n = 0
    while True:
        a = time.perf_counter()
        try:
            t, f = next(gen)
        except StopIteration:
            break
        dec.append(time.perf_counter() - a)
        a = time.perf_counter(); br.push(t, f); push.append(time.perf_counter() - a); n += 1
    a = time.perf_counter(); tr = br.finish({}, 0.0); fin = time.perf_counter() - a
    arr = tr.arrays() | {"meta": tr.meta}
    est = []
    for _ in range(10):
        a = time.perf_counter(); o = fe(arr); est.append(time.perf_counter() - a)
    dec, push, est = np.array(dec), np.array(push), np.array(est)
    rows.append(dict(video_id=r.video_id, size=f"{int(r.width)}x{int(r.height)}", codec=r.codec, fps=float(r.fps), frames=n, duration_s=float(r.duration_s),
        A_decode_s=dec.sum(), A_frontend_s=push.sum() + fin, A_estimator_ms=float(np.median(est) * 1e3), A_total_s=dec.sum() + push.sum() + fin + float(np.median(est)),
        C_last_frame_decode_ms=float(dec[-1] * 1e3), C_last_frame_frontend_ms_median=float(np.median(push) * 1e3), C_last_frame_frontend_ms_p95=float(np.percentile(push, 95) * 1e3), C_last_frame_frontend_ms_max=float(push.max() * 1e3),
        C_flush_ms=float(fin * 1e3), C_estimator_ms_median=float(np.median(est) * 1e3), C_estimator_ms_p95=float(np.percentile(est, 95) * 1e3),
        C_finalization_ms_median=float((np.median(dec) + np.median(push) + fin + np.median(est)) * 1e3), C_finalization_ms_worst=float((dec.max() + push.max() + fin + np.percentile(est, 95)) * 1e3),
        C_accumulated_streaming_s=dec.sum() + push.sum(), hr_final=o["hr"], hr_raw=o["hr_raw"], ref=r.pr_bpm))
    print(rows[-1], flush=True)
D = pd.DataFrame(rows); out = REPO / "results" / "SpectraPhys_Final"; D.to_csv(out / "latency_A_C_measured.csv", index=False)
json.dump(dict(cpu=cpu, pinned="taskset -c 3 (single core)", python=platform.python_version(), note="decode via facevitals.video.iter_frames (OpenCV); front end = _Branch.push per frame at native resolution; estimator = FinalEstimator on the resulting traces"), open(out / "latency_A_C_env.json", "w"))
print("DONE")
