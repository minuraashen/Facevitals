#!/usr/bin/env python3
"""Build the SpectraPhys-Lite regional cache from the preprocessing cache (no video decoding, no network)."""
from __future__ import annotations

import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from spectraphys.regions import extract_regions

SRC = REPO / "cache" / "RepPhys_V4" / "traces" / "base"
DST = REPO / "cache" / "SpectraPhys_Lite" / "regions"


def job(p):
    out = DST / p.name
    if out.exists():
        return p.stem, 0.0, "cached"
    t0 = time.perf_counter()
    d = np.load(p)
    r = extract_regions({k: d[k] for k in ("t", "crops", "skin", "box", "rgb", "motion", "kf_t", "kf_pts", "kf_idx", "face_ok", "sat")})
    np.savez_compressed(str(out) + ".tmp.npz", **r)
    Path(str(out) + ".tmp.npz").rename(out)
    return p.stem, time.perf_counter() - t0, "ok"


def main():
    DST.mkdir(parents=True, exist_ok=True)
    files = sorted(SRC.glob("*.npz"))
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(job, files))
    print(len(res), "recordings;", sum(r[2] == "ok" for r in res), "built; mean %.2fs/clip" % np.mean([r[1] for r in res if r[2] == "ok"] or [0]))


if __name__ == "__main__":
    main()
