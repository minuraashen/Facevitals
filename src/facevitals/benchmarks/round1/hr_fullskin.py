"""Experiment P2-2 (D50): full-face geometric skin region F1 vs R0 (reference) and V4, CHROM unchanged.

    python -m facevitals.benchmarks.round1.hr_fullskin --dataset srmc --split train
    python -m facevitals.benchmarks.round1.hr_fullskin --dataset srmc --split val
    python -m facevitals.benchmarks.round1.hr_fullskin --dataset ubfc

One all-region frontend pass per clip and condition (forehead, cheeks, glabella, nasal dorsum,
21 patches, ``full_skin``; its own cache key), conditions baseline / C4 VGA / C4 QVGA / C5 with
the D40 recipes (``constraints.collect``; SRMC C5 encodes reused, UBFC C5 encodes in
``datasets/processed/ubfc_c5/``). Candidates replayed from that cache:
- ``R0``: forehead + both cheeks, r1-classical-0.8 (reference);
- ``V4``: 21 patches pooled, r1-classical-v4-1.0 (secondary);
- ``F1``: ``full_skin`` as the single ROI, everything else R0.
Adoption rule (D50, fixed before results): (a) D27 on SRMC train baseline CHROM chooses F1
over R0; (b) val: same MAE direction, r not significantly lower; (c) F1 clip coverage >= R0 - 1
pp at baseline and C4 VGA; (d) F1 not significantly worse than R0 at C4 VGA, C4 QVGA or C5;
(e) gated POS on F1 not significantly worse than on R0 (baseline). Paired group bootstrap on
``group_id``; constant = SRMC training median on each exact population (MAE only). UBFC is
descriptive (19 clips, few identity groups). Development evidence only; the spent SRMC test split
is never used. Labels are used for scoring only.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1.constraints import CANDIDATES, CONDITIONS, collect
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS, DATA_ROOTS
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.datasets.records import read_manifest
from facevitals.evaluation import bootstrap_diff_ci, paired_metrics
from facevitals.runtime import apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import write_key_description

IDS = [*ALL_IDS, "full_skin"]
CANDS = dict(CANDIDATES) | {"F1": (CANDIDATES["R0"][0], [("full_skin", ["full_skin"])], ["roi.ids=['full_skin']"])}
UBFC_C5_ROOT = Path("datasets/processed/ubfc_c5")


def evaluate(per: pd.DataFrame, const: float, n_boot: int, seed: int
             ) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, comps, dec = [], [], {}
    for out in ("chrom", "pos_gated"):
        for cond in CONDITIONS:
            d = per[per.condition == cond]
            if d.empty:
                continue
            y, g = d.ref.to_numpy(float), d.group_id.to_numpy()
            P = {c: d[f"{c}|{out}"].to_numpy(float) for c in CANDS}
            common = np.all([np.isfinite(P[c]) for c in CANDS], axis=0)
            for c in CANDS:
                ok = np.isfinite(P[c])
                own, com = paired_metrics(P[c][ok], y[ok]), paired_metrics(P[c][common], y[common])
                vu, ru = d[f"{c}|valid_updates"].sum(), d[f"{c}|ready_updates"].sum()
                rows.append({"output": out, "condition": cond, "candidate": c, "eligible": len(d),
                             "own_clips": int(ok.sum()), "clip_coverage_pct": 100 * ok.mean(),
                             "valid_update_pct": 100 * vu / ru if ru else np.nan,
                             "own_mae": own["mae"], "own_r": own["pearson_r"],
                             "common_clips": int(common.sum()), "groups": len(set(g[common])),
                             "mae": com["mae"], "rmse": com["rmse"], "pearson_r": com["pearson_r"],
                             "within5_pct": com["acc_5bpm_pct"], "bias": com["bias"],
                             "const_mae_same_clips": float(np.mean(np.abs(const - y[common])))})
            drows = []
            for a, b in (("F1", "R0"), ("V4", "R0"), ("F1", "V4")):
                r = {"output": out, "condition": cond, "comparison": f"{a} - {b}", "clips": int(common.sum()),
                     "groups": len(set(g[common]))}
                for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r"), ("acc_5bpm_pct", "d_within5")):
                    v, lo, hi = bootstrap_diff_ci(g[common], P[a][common], P[b][common], y[common], metric,
                                                  n_boot, seed)
                    r |= {key: v, f"{key}_lo": lo, f"{key}_hi": hi}
                r["significantly_worse"] = bool(r["d_mae_lo"] > 0 or r["d_r_hi"] < 0)
                r["significantly_better_mae"] = bool(r["d_mae_hi"] < 0)
                comps.append(r)
                if b == "R0":
                    m = paired_metrics(P[a][common], y[common])
                    drows.append({"method": out, "value": a, "scoring": "common_all", "mae": m["mae"],
                                  "pearson_r": m["pearson_r"], "diff_mae_ci_low": r["d_mae_lo"],
                                  "diff_mae_ci_high": r["d_mae_hi"], "diff_pearson_r_ci_low": r["d_r_lo"],
                                  "diff_pearson_r_ci_high": r["d_r_hi"]})
            m0 = paired_metrics(P["R0"][common], y[common])
            drows.insert(0, {"method": out, "value": "R0", "scoring": "common_all", "mae": m0["mae"],
                             "pearson_r": m0["pearson_r"]})
            dec[f"{out}@{cond}"] = decide([x for x in drows if x["value"] != "V4"], ["R0", "F1"], [out])[out]
    return pd.DataFrame(rows), pd.DataFrame(comps), dec


def pairwise(per: pd.DataFrame, const: float, n_boot: int, seed: int) -> pd.DataFrame:
    """Direct F1 - R0 on the clips valid for both (not restricted by V4's coverage); added after the
    D51 review as a complement to ``evaluate`` (whose common population includes V4)."""
    rows = []
    for out in ("chrom", "pos_gated"):
        for cond in CONDITIONS:
            d = per[per.condition == cond]
            if d.empty:
                continue
            y, g = d.ref.to_numpy(float), d.group_id.to_numpy()
            a, b = d[f"F1|{out}"].to_numpy(float), d[f"R0|{out}"].to_numpy(float)
            ok = np.isfinite(a) & np.isfinite(b)
            ma, mb = paired_metrics(a[ok], y[ok]), paired_metrics(b[ok], y[ok])
            r = {"output": out, "condition": cond, "comparison": "F1 - R0 (shared F1/R0 clips)", "eligible": len(d),
                 "clips": int(ok.sum()), "groups": len(set(g[ok])), "mae_F1": ma["mae"], "mae_R0": mb["mae"],
                 "r_F1": ma["pearson_r"], "r_R0": mb["pearson_r"], "within5_F1": ma["acc_5bpm_pct"],
                 "within5_R0": mb["acc_5bpm_pct"], "const_mae_same_clips": float(np.mean(np.abs(const - y[ok])))}
            for metric, key in (("mae", "d_mae"), ("pearson_r", "d_r"), ("acc_5bpm_pct", "d_within5")):
                v, lo, hi = bootstrap_diff_ci(g[ok], a[ok], b[ok], y[ok], metric, n_boot, seed)
                r |= {key: v, f"{key}_lo": lo, f"{key}_hi": hi}
            r["status"] = ("F1 significantly better (MAE)" if r["d_mae_hi"] < 0 else
                           "F1 significantly worse" if (r["d_mae_lo"] > 0 or r["d_r_hi"] < 0) else "inconclusive")
            rows.append(r)
    return pd.DataFrame(rows)


def rule(metrics: pd.DataFrame, comps: pd.DataFrame, dec: dict) -> dict:
    """D50 criteria (a), (c), (d), (e) on one split; (b) is read across train / val by the analyst."""
    cov = metrics[metrics.output == "chrom"].set_index(["condition", "candidate"]).clip_coverage_pct
    f1 = comps[comps.comparison == "F1 - R0"].set_index(["output", "condition"])
    a = dec.get("chrom@baseline", {}).get("chosen") == "F1"
    c = all(cov.get((k, "F1"), np.nan) >= cov.get((k, "R0"), np.nan) - 1 for k in ("baseline", "c4_vga"))
    d = not any(bool(f1.loc[("chrom", k), "significantly_worse"]) for k in ("c4_vga", "c4_qvga", "c5")
                if ("chrom", k) in f1.index)
    e = not bool(f1.loc[("pos_gated", "baseline"), "significantly_worse"])
    return {"a_d27_chooses_F1": a, "c_coverage_ok": bool(c), "d_not_worse_under_constraints": d,
            "e_pos_gated_not_worse": e, "all_split_criteria": bool(a and c and d and e),
            "chrom_baseline_why": dec.get("chrom@baseline", {}).get("why")}


def mask_cost_ms(n: int = 50) -> float:
    """Mac single-thread ms for the full_skin mask + stats on a synthetic 1080p frame (not a Pi number)."""
    import cv2

    from facevitals.roi.full_skin import (
        FACE_OVAL,
        LEFT_EYE_BROW,
        LIPS,
        RIGHT_EYE_BROW,
        full_skin_stats,
    )

    cv2.setNumThreads(1)

    def ring(cx, cy, rx, ry, k):
        t = np.linspace(0, 2 * np.pi, k, endpoint=False)
        return np.c_[cx + rx * np.cos(t), cy + ry * np.sin(t)]

    pts = np.full((478, 2), 960.0)
    pts[list(FACE_OVAL)] = ring(960, 540, 250, 330, len(FACE_OVAL))
    pts[list(RIGHT_EYE_BROW)] = ring(860, 440, 60, 40, len(RIGHT_EYE_BROW))
    pts[list(LEFT_EYE_BROW)] = ring(1060, 440, 60, 40, len(LEFT_EYE_BROW))
    pts[list(LIPS)] = ring(960, 700, 80, 30, len(LIPS))
    img = np.random.default_rng(0).integers(20, 230, (1080, 1920, 3), dtype=np.uint8)
    full_skin_stats(img, pts, "mediapipe_478")
    t0 = time.perf_counter()
    for _ in range(n):
        full_skin_stats(img, pts, "mediapipe_478")
    return 1e3 * (time.perf_counter() - t0) / n


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="P2-2 full-face geometric region (D50).")
    p.add_argument("--dataset", choices=["srmc", "ubfc"], default="srmc")
    p.add_argument("--split", choices=["train", "val"], default="train")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/benchmarks/hr_fullskin"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    p.add_argument("--pairwise", type=Path, default=None,
                   help="add comparisons_pairwise.csv to an existing run (saved estimates only; no replay)")
    a = p.parse_args(argv)
    if a.pairwise is not None:
        per = pd.read_csv(a.pairwise / "per_clip.csv")
        const = json.loads((a.pairwise / "run_meta.json").read_text())["constant_bpm"]
        pw = pairwise(per, const, a.n_boot, a.seed)
        pw.to_csv(a.pairwise / "comparisons_pairwise.csv", index=False)
        pd.set_option("display.width", 250)
        print(pw[["output", "condition", "clips", "groups", "mae_F1", "mae_R0", "r_F1", "r_R0", "d_mae", "d_mae_lo",
                  "d_mae_hi", "d_r", "d_r_lo", "d_r_hi", "const_mae_same_clips", "status"]].round(2).to_string(
                      index=False), file=sys.stderr)
        return 0
    if a.dataset == "srmc" and a.split not in ("train", "val"):
        raise SystemExit("only development splits")
    t0 = time.time()
    cfg = apply_overrides(load_config(CANDIDATES["R0"][0]), [f"roi.ids={IDS}"])
    key, desc = frontend_key(cfg)
    write_key_description(a.cache_root, key, desc)
    ns = SimpleNamespace(splits=a.splits, manifest=a.manifest, clips=None, limit=None)
    const = float(np.median([float(c["hr_bpm"]) for c in _clips(SimpleNamespace(**vars(ns), split="train"))]))
    if a.dataset == "srmc":
        clips = _clips(SimpleNamespace(**vars(ns), split=a.split))
        per, enc, fe = collect(clips, cfg, key, a.cache_root, a.workers, CANDS)
        tag = f"srmc-{a.split}"
    else:
        clips = sorted((r for r in read_manifest(a.manifest) if r["dataset"] == "ubfc" and r["included"] == "True"),
                       key=lambda r: r["clip_id"])
        per, enc, fe = collect(clips, cfg, key, a.cache_root, a.workers, CANDS, DATA_ROOTS["ubfc"], UBFC_C5_ROOT)
        tag = "ubfc"
    metrics, comps, dec = evaluate(per, const, a.n_boot, a.seed)
    verdict = rule(metrics, comps, dec)
    pw = pairwise(per, const, a.n_boot, a.seed)
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + f"-{tag}")
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    pw.to_csv(out / "comparisons_pairwise.csv", index=False)
    enc.to_csv(out / "c5_encodes.csv", index=False)
    if len(fe):
        fe.to_csv(out / "frontend.csv", index=False)
    errors = [] if fe.empty else fe[fe.error != ""][["clip_id", "condition", "error"]].to_dict("records")
    (out / "decision.json").write_text(json.dumps({"d27": dec, "d50_split_criteria": verdict}, indent=2,
                                                  default=str))
    (out / "run_meta.json").write_text(json.dumps(
        {"experiment": "P2-2 (D50)", "dataset": a.dataset, "split": a.split if a.dataset == "srmc" else "",
         "frontend_key": key, "constant_bpm": const, "conditions": CONDITIONS,
         "candidates": {k: [str(v[0]), *v[1:]] for k, v in CANDS.items()},
         "versions": {k: load_config(v[0])["config_version"] for k, v in CANDS.items()},
         "full_skin_mask_ms_mac_1080p": round(mask_cost_ms(), 2), "frontend_errors": errors,
         "c5_encode_errors": int((enc.error != "").sum()), "criteria": __doc__,
         "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    pd.set_option("display.width", 250)
    ch = metrics[metrics.output == "chrom"]
    print(ch[["condition", "candidate", "own_clips", "clip_coverage_pct", "common_clips", "mae", "pearson_r",
              "within5_pct", "bias", "const_mae_same_clips"]].round(2).to_string(index=False), file=sys.stderr)
    print(comps[["output", "condition", "comparison", "clips", "d_mae", "d_mae_lo", "d_mae_hi", "d_r", "d_r_lo",
                 "d_r_hi"]].round(2).to_string(index=False), file=sys.stderr)
    print(json.dumps(verdict, indent=2, default=str), file=sys.stderr)
    print(f"frontend errors: {len(errors)}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
