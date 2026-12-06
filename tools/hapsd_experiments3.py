#!/usr/bin/env python3
"""HAPSD batch 3: E7b GEVD-as-spatial-filter, error breakdown by recording type (item 7), environment reproducibility checks (item 8)."""
from __future__ import annotations

import hashlib, json, sys, warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import numpy as np, pandas as pd
warnings.filterwarnings("ignore")
REPO = Path(__file__).resolve().parent.parent; sys.path.insert(0, str(REPO))
from datasets.metadata import build_split_table, load_manifest
from facevitals.extract import load_traces
from facevitals.pipeline import load_frozen
from spectraphys import hapsd as HP
from tools.hapsd_experiments import BINS, feats_of, final_oof
from utils.metrics import hr_metrics, paired_mae_difference
RES = REPO / "results" / "HAPSD_Final"

def job(vid):
    cfg, _, _ = load_frozen(); S = HP.stack(load_traces(str(REPO / f"cache/traces/base/{vid}.npz")), cfg.back)
    out = {}
    sp = HP.spectra_from_windows(S, HP.regressed(S)); E0 = HP.fuse_geo(S, sp); h, _ = HP.clip_from_E(S, E0); out["V0"] = feats_of(S, E0, h)
    for lam in (0.05, 0.3, 1.0):
        E = HP.gevd_beamformer(S, lam); h, _ = HP.clip_from_E(S, E); out[f"E7b|{lam}"] = feats_of(S, E, h)
    return vid, out

def main():
    t = build_split_table(load_manifest()); t = t[t.split != "test"].reset_index(drop=True)
    vids = t.video_id.tolist(); ref = t.pr_bpm.values.astype(float); fold = t.fold.values; groups = t.split_group.values
    with ProcessPoolExecutor(3) as ex:
        res = dict(ex.map(job, vids))
    arr = {k: np.array([res[v][k] for v in vids]) for k in res[vids[0]]}
    sel = np.full((len(vids), 4), np.nan); ch = {}
    mem = [k for k in arr if k.startswith("E7b|")]
    for of in sorted(set(fold)):
        tr, te = np.where(fold != of)[0], np.where(fold == of)[0]
        b = min(mem, key=lambda m: np.mean(np.abs(arr[m][tr, 0] - ref[tr]))); sel[te] = arr[b][te]; ch[int(of)] = b
    rows = []
    base = final_oof(arr["V0"][:, 0], arr["V0"][:, 1], arr["V0"][:, 2], arr["V0"][:, 3], ref, fold, None)
    for name, a in (("V0 baseline", arr["V0"]), ("E7b GEVD spatial filter (lambda from training folds)", sel)):
        fin = final_oof(a[:, 0], a[:, 1], a[:, 2], a[:, 3], ref, fold, None)
        d = paired_mae_difference(np.abs(base - ref), np.abs(fin - ref), groups, n_boot=1500)
        r = dict(variant=name, mae_raw=np.abs(a[:, 0] - ref).mean(), pearson_raw=np.corrcoef(a[:, 0], ref)[0, 1], mae_final=np.abs(fin - ref).mean(), final_gain_vs_V0=d["diff"], gain_lo=d["ci_lo"], gain_hi=d["ci_hi"])
        for lab, lo, hi in BINS: s = (ref >= lo) & (ref < hi); r[f"raw_{lab}"] = np.abs(a[:, 0] - ref)[s].mean()
        rows.append(r)
    S = pd.DataFrame(rows).round(2); S.to_csv(RES / "ablation_results_batch3.csv", index=False); print(S.to_string(index=False)); print(ch)
    # ---------------- item 7: where does the remaining error come from? (final baseline, out-of-fold)
    c = pd.read_csv(REPO / "outputs/eval/cv_round1_clips.csv"); c = c[c.video_id.isin(vids)].reset_index(drop=True)
    c["abs_final"] = (c.hr_final_oof - c.pr_bpm).abs(); c["abs_raw"] = (c.hr_raw - c.pr_bpm).abs(); tot = c.abs_final.sum()
    c["hr_bin"] = pd.cut(c.pr_bpm, [0, 60, 80, 100, 120, 999], labels=[b[0] for b in BINS], right=False)
    c["exercise"] = np.where(c.task == "Resting", "Resting", "Exercise")
    c["tracking_quality"] = pd.qcut(c.face_frac.rank(method="first"), 3, labels=["low", "mid", "high"]); c["motion_level"] = pd.qcut(c.motion_s.rank(method="first"), 3, labels=["low", "mid", "high"])
    c["codec"] = c.codec.str.upper().replace({"H264": "H.264"})
    out = []
    for col in ("device", "codec", "exercise", "tracking_quality", "motion_level", "hr_bin", "group"):
        for lvl, g in c.groupby(col):
            out.append(dict(variable=col, level=str(lvl), n=len(g), raw_mae=g.abs_raw.mean(), final_mae=g.abs_final.mean(), share_of_total_abs_error_pct=100 * g.abs_final.sum() / tot, share_of_recordings_pct=100 * len(g) / len(c)))
    B = pd.DataFrame(out).round(2); B.to_csv(RES / "error_breakdown_final_baseline.csv", index=False); print(B.to_string(index=False))
    # ---------------- item 8: reproducibility checks
    import platform, importlib
    ver = {m: getattr(importlib.import_module(m), "__version__", "?") for m in ("numpy", "scipy", "pandas", "cv2", "mediapipe", "sklearn")}
    task = REPO / "models" / "face_landmarker.task"
    sha = hashlib.sha256(open(task, "rb").read()).hexdigest()
    fro = json.load(open(REPO / "config/round1_frozen.json"))
    sp = pd.read_csv(REPO / "config/splits_round1.csv")
    chk = dict(python=platform.python_version(), versions=ver, landmarker_sha256=sha[:8] + "..." + sha[-6:], landmarker_sha_matches_readme=bool(sha.startswith("64184e22") and sha.endswith("0bc9ff")),
               frozen_calibrator_weights=[round(x, 3) for x in fro["calibrator"]["w"]], frozen_calibrator_intercept=round(fro["calibrator"]["b"], 3), frozen_prior_mu=round(fro["backend"]["prior_mu"], 2),
               paper_weights=[0.32, 0.49, -0.66], paper_mu=86.7, split_counts=sp.split.value_counts().to_dict(), n_train_groups=int(sp[sp.split == "train"].shape[0]), folds=sp[sp.split == "train"].fold.value_counts().sort_index().to_dict(),
               recordings_evaluated=len(vids), raw_mae_here=float(c.abs_raw.mean()), final_oof_mae_here=float(c.abs_final.mean()), paper_raw_mae=11.68, paper_final_oof_mae=9.78)
    json.dump(chk, open(RES / "reproducibility_checks.json", "w"), indent=1); print(json.dumps(chk, indent=1))

if __name__ == "__main__":
    main()
