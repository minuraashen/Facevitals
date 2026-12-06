#!/usr/bin/env python3
"""Build the V3 candidate pool (3 selected variants) for all recordings; cache to cache/SpectraPhys_V3/pool3.pkl."""
import os
os.environ.update(OMP_NUM_THREADS="1")
import pickle, sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from spectraphys.v3 import SUBSET3, candidates_features, feat_names
from datasets.metadata import build_split_table, load_manifest

def job(v):
    cfg, _, _ = load_frozen()
    o = candidates_features(load_traces(str(REPO / f"cache/traces/base/{v}.npz")), cfg.back)
    return v, o

def main():
    meta = build_split_table(load_manifest())
    with ProcessPoolExecutor(12) as ex:
        res = dict(ex.map(job, meta.video_id.tolist()))
    rec, failed = {}, []
    for r in meta.itertuples():
        o = res[r.video_id]
        if o is None:
            failed.append(r.video_id); continue
        o.update(ref=float(r.pr_bpm), split=r.split, fold=int(r.fold) if r.split != "test" else -1, group_id=r.split_group, cohort=r.group, video_id=r.video_id,
                 skin_tone=r.skin_tone, age=r.age, sex=r.sex, light=r.light, condition=r.condition, task=r.task)
        rec[r.video_id] = o
    out = REPO / "cache" / "SpectraPhys_V3"; out.mkdir(parents=True, exist_ok=True)
    pickle.dump(dict(feats=feat_names(SUBSET3), subset=SUBSET3, rec=rec, failed=failed), open(out / "pool3.pkl", "wb"))
    tr = [v for v in rec.values() if v["split"] != "test"]
    orc = np.array([np.abs(v["freqs"] - v["ref"]).min() for v in tr]); base = np.array([abs(v["base_hr"] - v["ref"]) for v in tr])
    print(f"V3 pool: {len(rec)} recordings, failed {len(failed)} {failed}; train-split n={len(tr)}; features {len(feat_names(SUBSET3))}; mean cands {np.mean([len(v['freqs']) for v in tr]):.1f}")
    print(f"baseline MAE {base.mean():.2f}  oracle {orc.mean():.2f}  recall3 {100*(orc<=3).mean():.0f}% recall5 {100*(orc<=5).mean():.0f}% recall10 {100*(orc<=10).mean():.0f}%")

if __name__ == "__main__":
    main()
