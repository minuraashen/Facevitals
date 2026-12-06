#!/usr/bin/env python3
"""Run SpectraPhys-Lite analysis on every recording, cache candidates/features, and run the candidate-oracle experiment
(train + validation recordings only). Label-free until the oracle step."""
from __future__ import annotations

import pickle
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
from spectraphys.analysis import EST_NAMES, FEAT_NAMES, analyze
from spectraphys.pipeline import SPConfig

REG = REPO / "cache" / "SpectraPhys_Lite" / "regions"
RES = REPO / "results" / "SpectraPhys_Lite"


def _job(args):
    vid, cfgd = args
    d = np.load(REG / f"{vid}.npz")
    rec = {k: d[k] for k in d.files}
    o = analyze(rec, SPConfig(**cfgd))
    mo = rec["motion"].astype(float)
    t = rec["t"]
    sc = np.maximum(mo[:, 2], 1.0)
    speed = float(np.nanmedian(np.hypot(np.gradient(mo[:, 0], t), np.gradient(mo[:, 1], t)) / sc))
    return vid, o, speed


def load_meta() -> pd.DataFrame:
    from datasets.metadata import build_split_table, load_manifest
    return build_split_table(load_manifest())


def build(cfgd: dict | None = None, out: Path | None = None) -> dict:
    cfgd = cfgd or {}
    meta = load_meta()
    meta = meta[meta.video_id.map(lambda v: (REG / f"{v}.npz").exists())]
    with ProcessPoolExecutor(12) as ex:
        res = list(ex.map(_job, [(v, cfgd) for v in meta.video_id]))
    rec = {}
    for r, (vid, o, speed) in zip(meta.itertuples(), res):
        if o is None:
            continue
        o.update(ref=float(r.pr_bpm), split=r.split, fold=int(r.fold) if r.split != "test" else -1, group_id=r.split_group, cohort=r.group,
                 video_id=vid, skin_tone=r.skin_tone, age=r.age, sex=r.sex, light=r.light, condition=r.condition, task=r.task, motion_speed=speed)
        rec[vid] = o
    d = dict(feats=FEAT_NAMES, est=EST_NAMES, cfg=cfgd, rec=rec)
    if out:
        pickle.dump(d, open(out, "wb"))
    return d


def oracle_report(d: dict) -> pd.DataFrame:
    tr = [v for v in d["rec"].values() if v["split"] != "test"]
    rows = []
    for v in tr:
        e = np.abs(v["freqs"] - v["ref"])
        rows.append(dict(video_id=v["video_id"], ref=v["ref"], oracle=e.min(), ncand=len(e), light=v["light"], motion=v["motion_speed"],
                         cohort=v["cohort"], skin=v["skin_tone"], **{f"err_{k}": abs(h - v["ref"]) for k, h in v["hr_est"].items()}))
    return pd.DataFrame(rows)


def main():
    out = REPO / "cache" / "SpectraPhys_Lite" / "features.pkl"
    d = build(out=out)
    RES.mkdir(parents=True, exist_ok=True)
    o = oracle_report(d)
    o.to_csv(RES / "candidate_oracle_per_recording.csv", index=False)
    n = len(o)
    summ = [dict(group="all", n=n, oracle_mae=o.oracle.mean(), recall3=(o.oracle <= 3).mean(), recall5=(o.oracle <= 5).mean(), recall10=(o.oracle <= 10).mean(), mean_candidates=o.ncand.mean())]
    for lo, hi in ((0, 70), (70, 85), (85, 100), (100, 120), (120, 200)):
        s = o[(o.ref >= lo) & (o.ref < hi)]
        if len(s):
            summ.append(dict(group=f"ref {lo}-{hi}", n=len(s), oracle_mae=s.oracle.mean(), recall3=(s.oracle <= 3).mean(), recall5=(s.oracle <= 5).mean(), recall10=(s.oracle <= 10).mean()))
    for name, s in (("light=Dim (low light)", o[o.light == "Dim"]), ("light=Bright/Med", o[o.light.isin(["Bright", "Med"])]), ("light untagged", o[o.light.isna()])):
        if len(s):
            summ.append(dict(group=name, n=len(s), oracle_mae=s.oracle.mean(), recall3=(s.oracle <= 3).mean(), recall5=(s.oracle <= 5).mean(), recall10=(s.oracle <= 10).mean()))
    q = o.motion.quantile([1 / 3, 2 / 3]).values
    for name, s in (("motion low", o[o.motion <= q[0]]), ("motion mid", o[(o.motion > q[0]) & (o.motion <= q[1])]), ("motion high", o[o.motion > q[1]])):
        summ.append(dict(group=name, n=len(s), oracle_mae=s.oracle.mean(), recall3=(s.oracle <= 3).mean(), recall5=(s.oracle <= 5).mean(), recall10=(s.oracle <= 10).mean()))
    S = pd.DataFrame(summ).round(3)
    S.to_csv(RES / "candidate_oracle_results.csv", index=False)
    pd.set_option("display.width", 200)
    print(S.to_string(index=False))
    print("\nE2-E5 single-estimator clip MAE (argmax, aggregated regions), 238 recordings:")
    for k in EST_NAMES:
        print(f"  {k:9s} MAE {o['err_'+k].mean():.2f}  within5 {100*(o['err_'+k]<=5).mean():.0f}%")
    print(f"  E0 constant (train mean {o.ref.mean():.1f}) MAE {np.abs(o.ref - o.ref.mean()).mean():.2f}")


if __name__ == "__main__":
    main()
