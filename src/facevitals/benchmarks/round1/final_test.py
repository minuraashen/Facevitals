"""D39: the single held-out SRMC test evaluation of the frozen candidates (run once).

    python -m facevitals.benchmarks.round1.final_test --i-confirm-single-test-run

Pre-registered in D39 (interpretation fixed there); configuration recorded in D46. Refuses to run
unless both deployment configs are byte-identical to the frozen ones (SHA-256), and refuses if a
completed test result already exists (``outputs/final_test/*/RESULTS_WRITTEN``). Results are
written only at the end; a crash leaves no result and no marker.

Predictors, evaluated together: V4-CHROM (candidate), R0-CHROM (fallback / comparator), the
training-median constant (84 bpm); each config's gated POS as secondary. Conditions: baseline
(primary), C4 VGA, C4 QVGA, C5 (secondary; C5 is a known failure, D40-D41; V4 at QVGA has a known
coverage limitation, D40). Per predictor and condition, on its own valid clips: MAE, RMSE,
Pearson r, within +-5 bpm, bias, clip coverage, valid-update coverage, each with a group-bootstrap
95 % CI (2000 resamples, seed 2027, unit group_id); the constant on the same clips. Paired on
common clips: V4 - R0 (MAE, r, within +-5) with the D27 rule; V4 - constant and R0 - constant
(MAE only). Labels are used for scoring only.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1.constraints import (
    C5_KBPS,
    C5_MAX_FPS,
    CANDIDATES,
    CONDITIONS,
    collect,
)
from facevitals.benchmarks.round1.hr_baseline import _clips
from facevitals.benchmarks.round1.hr_spatial import ALL_IDS
from facevitals.benchmarks.round1.hr_sweep import decide
from facevitals.evaluation import bootstrap_ci, bootstrap_diff_ci, paired_metrics
from facevitals.runtime import apply_overrides, frontend_key, load_config
from facevitals.runtime.roi_cache import write_key_description

FROZEN_SHA256 = {  # D38 / D46
    "configs/deployment/round1_classical_v4.yaml": "1f8abda9ea9de3782574f290d67ddba1e1ff11ad22cd3959d0e1a6c2c656f940",
    "configs/deployment/round1_classical.yaml": "353141eca72eb8ca583a7cc7a39674dc19eee0036bba3c7a1062042c8a2d5447",
}
MARKER = "RESULTS_WRITTEN"
METRICS = (("mae", "mae"), ("rmse", "rmse"), ("pearson_r", "pearson_r"), ("acc_5bpm_pct", "within5_pct"),
           ("bias", "bias"))


def check_frozen() -> None:
    for path, want in FROZEN_SHA256.items():
        got = hashlib.sha256(Path(path).read_bytes()).hexdigest()
        if got != want:
            raise SystemExit(f"{path} differs from the frozen configuration (D38/D46); refusing to run")


def check_not_run(out_root: Path) -> None:
    done = sorted(out_root.glob(f"*/{MARKER}")) if out_root.exists() else []
    if done:
        raise SystemExit(f"a completed test evaluation already exists ({done[0].parent}); D39 allows one run")


def _coverage_ci(groups: np.ndarray, ok: np.ndarray, n_boot: int, seed: int) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    ug = np.unique(groups)
    idx = {g: np.flatnonzero(groups == g) for g in ug}
    vals = [100 * ok[np.concatenate([idx[g] for g in rng.choice(ug, ug.size)])].mean() for _ in range(n_boot)]
    return float(np.quantile(vals, 0.025)), float(np.quantile(vals, 0.975))


def evaluate(per: pd.DataFrame, const: float, n_boot: int, seed: int) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    rows, comps, dec = [], [], {}
    for out in ("chrom", "pos_gated"):
        for cond in CONDITIONS:
            d = per[per.condition == cond].reset_index(drop=True)
            if d.empty:
                continue
            y, g = d.ref.to_numpy(float), d.group_id.to_numpy()
            P = {c: d[f"{c}|{out}"].to_numpy(float) for c in CANDIDATES}
            for name in [*CANDIDATES, "constant"]:
                p = np.full(len(d), const) if name == "constant" else P[name]
                ok = np.isfinite(p)
                m = paired_metrics(p[ok], y[ok])
                r = {"output": out, "condition": cond, "predictor": name, "eligible": len(d), "clips": int(ok.sum()),
                     "groups": len(set(g[ok]))}
                for key, col in METRICS:
                    if name == "constant" and key == "pearson_r":
                        continue
                    lo, hi = bootstrap_ci(g[ok], p[ok], y[ok], key, n_boot, seed)
                    r |= {col: m[key], f"{col}_lo": lo, f"{col}_hi": hi}
                r["clip_coverage_pct"] = 100 * ok.mean()
                r["clip_coverage_lo"], r["clip_coverage_hi"] = _coverage_ci(g, ok, n_boot, seed)
                if name != "constant":
                    vu, ru = d[f"{name}|valid_updates"].sum(), d[f"{name}|ready_updates"].sum()
                    r["valid_update_pct"] = 100 * vu / ru if ru else np.nan
                    r["const_mae_same_clips"] = float(np.mean(np.abs(const - y[ok])))
                rows.append(r)
            common = np.isfinite(P["V4"]) & np.isfinite(P["R0"])
            cst = np.full(len(d), const)
            drows = []
            for a, b, pa, pb, mets in (("V4", "R0", P["V4"], P["R0"], ("mae", "pearson_r", "acc_5bpm_pct")),
                                       ("V4", "constant", P["V4"], cst, ("mae",)),
                                       ("R0", "constant", P["R0"], cst, ("mae",))):
                sel = common if b == "R0" else np.isfinite(pa)
                r = {"output": out, "condition": cond, "comparison": f"{a} - {b}", "clips": int(sel.sum()),
                     "groups": len(set(g[sel]))}
                for key in mets:
                    v, lo, hi = bootstrap_diff_ci(g[sel], pa[sel], pb[sel], y[sel], key, n_boot, seed)
                    r |= {f"d_{key}": v, f"d_{key}_lo": lo, f"d_{key}_hi": hi}
                comps.append(r)
                if b == "R0":
                    mv4, mr0 = paired_metrics(pa[sel], y[sel]), paired_metrics(pb[sel], y[sel])
                    drows = [{"method": out, "value": "R0", "scoring": "common_all", "mae": mr0["mae"],
                              "pearson_r": mr0["pearson_r"]},
                             {"method": out, "value": "V4", "scoring": "common_all", "mae": mv4["mae"],
                              "pearson_r": mv4["pearson_r"], "diff_mae_ci_low": r["d_mae_lo"],
                              "diff_mae_ci_high": r["d_mae_hi"], "diff_pearson_r_ci_low": r["d_pearson_r_lo"],
                              "diff_pearson_r_ci_high": r["d_pearson_r_hi"]}]
            dec[f"{out}|{cond}"] = decide([x for x in drows if x["value"] == "V4"], ["R0", "V4"], [out])[out]
    cp = pd.DataFrame(comps)
    base = cp[(cp.output == "chrom") & (cp.condition == "baseline")].set_index("comparison")
    dec["interpretation_D39"] = {
        "V4_generalises_better_than_R0": dec["chrom|baseline"]["chosen"] == "V4",
        "V4_beats_constant_MAE": bool(base.loc["V4 - constant", "d_mae_hi"] < 0),
        "R0_beats_constant_MAE": bool(base.loc["R0 - constant", "d_mae_hi"] < 0),
    }
    return pd.DataFrame(rows), cp, dec


def reinterpret(run: Path) -> dict:
    """Corrected D27 wording from the saved comparisons / metrics of a finished run (no inference).

    Writes ``decision_corrected.json``; the original ``decision.json`` is left unchanged.
    """
    cp, mt = pd.read_csv(run / "comparisons.csv"), pd.read_csv(run / "metrics.csv")
    out = {}
    for (o, cond), c in cp.groupby(["output", "condition"], sort=False):
        x = c.set_index("comparison").loc["V4 - R0"]
        m = mt[(mt.output == o) & (mt.condition == cond)].set_index("predictor")
        drows = [{"method": o, "value": "R0", "scoring": "common_all", "mae": m.loc["R0", "mae"],
                  "pearson_r": m.loc["R0", "pearson_r"]},
                 {"method": o, "value": "V4", "scoring": "common_all", "mae": m.loc["V4", "mae"],
                  "pearson_r": m.loc["V4", "pearson_r"], "diff_mae_ci_low": x.d_mae_lo, "diff_mae_ci_high": x.d_mae_hi,
                  "diff_pearson_r_ci_low": x.d_pearson_r_lo, "diff_pearson_r_ci_high": x.d_pearson_r_hi}]
        d = decide(drows, ["R0", "V4"], [o])[o]
        vc = c.set_index("comparison")

        def vs_const(name, vc=vc):
            lo, hi = vc.loc[f"{name} - constant", ["d_mae_lo", "d_mae_hi"]]
            return "lower MAE" if hi < 0 else "higher MAE" if lo > 0 else "inconclusive"

        out[f"{o}|{cond}"] = d | {"V4_vs_R0": d["status"]["V4"], "V4_vs_constant_MAE": vs_const("V4"),
                                  "R0_vs_constant_MAE": vs_const("R0"),
                                  "paired_clips": int(x.clips), "paired_groups": int(x.groups)}
    out["note"] = ("Status from the paired group-bootstrap CIs: 'significantly worse' / 'better' when the CI "
                   "excludes 0 in that direction (MAE or r), otherwise 'inconclusive'. Constant comparisons are "
                   "MAE only, on each predictor's own valid clips; an 'inconclusive' result does not mean the "
                   "predictor equals the constant. Original decision.json (whose 'why' text described every "
                   "non-improvement as 'no significant difference') is preserved unchanged.")
    (run / "decision_corrected.json").write_text(json.dumps(out, indent=2, default=str))
    return out


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="D39 single held-out test evaluation.")
    p.add_argument("--i-confirm-single-test-run", action="store_true")
    p.add_argument("--reinterpret", type=Path, default=None,
                   help="finished run folder: write decision_corrected.json from saved comparisons (no inference)")
    p.add_argument("--manifest", type=Path, default=Path("datasets/manifests/manifest.csv"))
    p.add_argument("--splits", type=Path, default=Path("datasets/splits/srmc_v1.csv"))
    p.add_argument("--cache-root", type=Path, default=Path("outputs/roi_cache"))
    p.add_argument("--out-root", type=Path, default=Path("outputs/final_test"))
    p.add_argument("--workers", type=int, default=12)
    p.add_argument("--n-boot", type=int, default=2000)
    p.add_argument("--seed", type=int, default=2027)
    a = p.parse_args(argv)
    if a.reinterpret:
        print(json.dumps(reinterpret(a.reinterpret), indent=1, default=str), file=sys.stderr)
        return 0
    if not a.i_confirm_single_test_run:
        p.error("--i-confirm-single-test-run is required for the test evaluation")
    check_frozen()
    check_not_run(a.out_root)
    t0 = time.time()
    cfg = apply_overrides(load_config(CANDIDATES["R0"][0]), [f"roi.ids={ALL_IDS}"])
    key, desc = frontend_key(cfg)
    write_key_description(a.cache_root, key, desc)
    ns = SimpleNamespace(splits=a.splits, manifest=a.manifest, clips=None, limit=None)
    const = float(np.median([float(c["hr_bpm"]) for c in _clips(SimpleNamespace(**vars(ns), split="train"))]))
    clips = _clips(SimpleNamespace(**vars(ns), split="test"))
    per, enc, fe = collect(clips, cfg, key, a.cache_root, a.workers)
    metrics, comps, dec = evaluate(per, const, a.n_boot, a.seed)
    errors = [] if fe.empty else fe[fe.error != ""][["clip_id", "condition", "error"]].to_dict("records")
    out = a.out_root / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-srmc-test")
    out.mkdir(parents=True)
    per.to_csv(out / "per_clip.csv", index=False)
    metrics.to_csv(out / "metrics.csv", index=False)
    comps.to_csv(out / "comparisons.csv", index=False)
    enc.to_csv(out / "c5_encodes.csv", index=False)
    if len(fe):
        fe.to_csv(out / "frontend.csv", index=False)
    (out / "decision.json").write_text(json.dumps(dec, indent=2, default=str))
    (out / "run_meta.json").write_text(json.dumps(
        {"split": "test", "clips": len(clips), "groups": len({c["group_id"] for c in clips}), "frontend_key": key,
         "constant_bpm": const, "conditions": CONDITIONS, "frozen_sha256": FROZEN_SHA256,
         "versions": {k: load_config(v[0])["config_version"] for k, v in CANDIDATES.items()},
         "c5": {"kbps_target": C5_KBPS, "max_fps": C5_MAX_FPS, "kbps_max_measured": float(enc.kbps.max()),
                "fps_max_measured": float(enc.fps.max()), "encode_errors": int((enc.error != "").sum())},
         "frontend_errors": errors, "criteria": __doc__, "elapsed_s": round(time.time() - t0, 1)}, indent=2))
    (out / MARKER).write_text(datetime.now().isoformat())
    pd.set_option("display.width", 250)
    print(f"frontend errors: {len(errors)}; wrote {out}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
