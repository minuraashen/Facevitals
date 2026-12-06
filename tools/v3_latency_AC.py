import os
os.environ.update(OMP_NUM_THREADS="1", MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", GLOG_minloglevel="2")
import sys, time, json, platform
from dataclasses import replace
from pathlib import Path
import cv2, numpy as np, pandas as pd
cv2.setNumThreads(1)
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from facevitals.config import Config, FrontEndConfig
from facevitals.extract import extract, _Branch
from facevitals.video import iter_frames
from spectraphys.final_pipeline import FinalEstimator

m = pd.read_csv(REPO / "Dataset/subjects_manifest.csv"); m = m[(m.has_video == 1) & (m.has_gt == 1)]
big = np.maximum(m.width, m.height)
sel = pd.concat([m[(m.codec == "h264") & (big < 1000)].head(2), m[(m.codec == "hevc") & (big >= 1900) & (big < 2000)].head(2), m[(m.codec == "hevc") & (big >= 3000)].head(2)])
fe = FinalEstimator()
cpu = [l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
rows = []
for r in sel.itertuples():
    path = str(REPO / "Dataset" / r.path)
    # decode only (OpenCV, all frames)
    t0 = time.perf_counter(); n = 0
    for _t, _f in iter_frames(path, 30.0): n += 1
    t_dec = time.perf_counter() - t0
    ref_hr = None
    for hz in (10.0, 5.0, 2.0, 1.0):
        cfg = Config(); cfg.front = replace(FrontEndConfig(), landmark_hz=hz)
        t0 = time.perf_counter(); tr = extract(path, "base", cfg); t_ext = time.perf_counter() - t0
        arr = tr.arrays() | {"meta": tr.meta}
        t0 = time.perf_counter(); out = fe(arr); t_est = time.perf_counter() - t0
        if hz == 10.0: ref_hr = out["hr_raw"]
        rows.append(dict(video_id=r.video_id, size=f"{r.width}x{r.height}", codec=r.codec, frames=n, landmark_hz=hz, decode_only_s=t_dec, extract_s=t_ext, estimator_ms=t_est * 1e3,
                         end_to_end_s=t_ext + t_est, hr_raw=out["hr_raw"], hr_final=out["hr"], d_raw_vs_10hz=out["hr_raw"] - ref_hr, ref=r.pr_bpm, face_frac=float(np.isfinite(arr["rgb"][:, 0, 0]).mean())))
        print(rows[-1], flush=True)
D = pd.DataFrame(rows); D.to_csv(REPO / "results/SpectraPhys_V3/latency_A_landmark_rate.csv", index=False)
# category C: front-end cost of the LAST frame(s) + flush of interpolation buffer, per frame distribution on one video of each class
res = []
for r in sel.groupby(["width", "height"]).head(1).itertuples():
    path = str(REPO / "Dataset" / r.path); cfg = Config()
    br = _Branch(r.video_id, "base", cfg, 0); lat = []; fin = None
    frames = list(iter_frames(path, 30.0))
    for i, (t, f) in enumerate(frames):
        a = time.perf_counter(); br.push(t, f); lat.append((time.perf_counter() - a) * 1e3)
    a = time.perf_counter(); tr = br.finish({}, 0.0); fin = (time.perf_counter() - a) * 1e3
    lat = np.array(lat)
    arr = tr.arrays() | {"meta": tr.meta}
    b = [ (lambda t0: (fe(arr), (time.perf_counter() - t0) * 1e3)[1])(time.perf_counter()) for _ in range(10)]
    res.append(dict(video_id=r.video_id, size=f"{r.width}x{r.height}", frames=len(frames), frontend_per_frame_ms_median=float(np.median(lat)), frontend_per_frame_ms_mean=float(lat.mean()),
                    frontend_per_frame_ms_p95=float(np.percentile(lat, 95)), frontend_per_frame_ms_max=float(lat.max()), flush_after_last_frame_ms=fin,
                    total_streaming_frontend_s=float(lat.sum() / 1e3), estimator_B_ms_median=float(np.median(b)),
                    finalization_ms_median=float(np.median(b) + fin + np.median(lat)), finalization_ms_worstcase=float(np.median(b) + fin + lat.max())))
    print(res[-1], flush=True)
pd.DataFrame(res).to_csv(REPO / "results/SpectraPhys_V3/latency_C_streaming.csv", index=False)
json.dump(dict(cpu=cpu, pinned="taskset -c 2 (single core)", python=platform.python_version()), open(REPO / "results/SpectraPhys_V3/latency_AC_env.json", "w"))
print("DONE")
