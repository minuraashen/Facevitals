#!/usr/bin/env python3
"""V4: run pretrained rPPG models (Open-rPPG, MIT licence, weights trained on RLAP, zero-shot) locally on every video and
cache the pulse signal. Run inside .venv_orppg. No video or output leaves this machine."""
from __future__ import annotations

import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

os.environ.setdefault("JAX_PLATFORMS", "cpu")
os.environ.setdefault("XLA_FLAGS", "--xla_cpu_multi_thread_eigen=false intra_op_parallelism_threads=1")
REPO = Path("/home/sanugi/facevitals/Facevitals")
OUT = REPO / "cache" / "RepPhys_V4" / "pretrained"
MODELS = ["FacePhys.rlap", "PhysMamba.rlap", "RhythmMamba.rlap", "EfficientPhys.rlap"]
_models = {}


def work(row):
    import rppg
    vid, path = row
    for name in MODELS:
        out = OUT / name / f"{vid}.npz"
        if out.exists():
            continue
        try:
            if name not in _models:
                _models[name] = rppg.Model(name)
            m = _models[name]
            r = m.process_video(path)
            bvp, ts = m.bvp()
            raw, _ = m.bvp(raw=True)
            np.savez_compressed(str(out) + ".tmp.npz", bvp=np.asarray(bvp, np.float32), ts=np.asarray(ts, np.float64), raw=np.asarray(raw, np.float32),
                                hr=np.float32(np.nan if not r or r["hr"] is None else r["hr"]), sqi=np.float32(np.nan if not r or r["sqi"] is None else r["sqi"]) if r and "sqi" in r else np.float32(np.nan))
            os.replace(str(out) + ".tmp.npz", out)
        except Exception as e:
            (OUT / name / f"{vid}.fail").write_text(repr(e)[:300])
    return vid


def main():
    m = pd.read_csv(REPO / "Dataset" / "subjects_manifest.csv")
    m = m[(m.has_video == 1) & (m.has_gt == 1)]
    for n in MODELS:
        (OUT / n).mkdir(parents=True, exist_ok=True)
    rows = [(r.video_id, str(REPO / "Dataset" / r.path)) for r in m.itertuples()]
    with Pool(int(sys.argv[1]) if len(sys.argv) > 1 else 6) as p:
        for i, v in enumerate(p.imap_unordered(work, rows), 1):
            if i % 20 == 0:
                print(i, v, flush=True)


if __name__ == "__main__":
    main()
