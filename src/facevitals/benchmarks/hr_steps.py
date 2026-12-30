"""HR improvement steps on top of F1+ v1.0 (docs/HR_IMPROVEMENT_STEPS.md), tested on the 59 development videos.

    python -m facevitals.benchmarks.hr_steps spectra --workers 5   # blended spectra of F1+ v1.0, once
    python -m facevitals.benchmarks.hr_steps step1                 # D98: divide out the usual background pattern
    python -m facevitals.benchmarks.hr_steps step2                 # D99: trust unclear windows less while tracking
    python -m facevitals.benchmarks.hr_steps step3                 # D100: no clear result when HR v3 disagrees (after step1)
"""

from __future__ import annotations

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context
from pathlib import Path

import numpy as np

from facevitals.benchmarks.mcd_pilot import LAYOUT, OUT, SEGMENT_S, compare, subset, summary
from facevitals.methods.f1_plus import core as fp
from facevitals.methods.f1_plus.step1 import flatten
from facevitals.runtime.roi_cache import load_records
from facevitals.signal.tracking import viterbi

STEPS = OUT.parent / "hr_steps"
PUBLIC = Path("outputs/benchmarks/public_compare/20261229-203226")  # HR v3 on UBFC (D90)
BETAS = (0.25, 0.5, 1.0)
BETA = 0.25  # kept from step 1
S0 = (0.5, 1.0, 2.0)
VARIANTS = {"step1": tuple(f"b{x:g}" for x in BETAS), "step2": tuple(f"s{x:g}" for x in S0)}


class _Keep(fp._Spectra):
    """F1+ v1.0 spectra, kept as they are made."""

    def __init__(self, cfg: dict, move=None):
        super().__init__(cfg, move)
        self.kept = []

    def estimate(self, bw, t, face="tracking"):
        r = super().estimate(bw, t, face)
        if r is not None:
            self.kept.append(r)
        return r


def spectra(records: list) -> tuple[np.ndarray, np.ndarray]:
    cfg = fp.f1_config()
    keep = _Keep(cfg)
    stage = fp.SignalStage(fp.SignalBuffer.from_config(cfg["buffer"], cfg["roi"]["ids"]), keep,
                           float(cfg["hr"]["update_interval_s"]))
    list(stage.replay(records))
    return np.array([k[0] for k in keep.kept]), np.array([k[1] for k in keep.kept]).reshape(-1, fp.GRID.size)


def spectra_job(a: tuple[str, str]) -> str:
    sub, name = a
    rec = subset(load_records(OUT / f"{sub}/{name}.npz")[0], LAYOUT["F1"])
    out = dict(zip(("whole_t", "whole_s"), spectra(rec)))
    if sub == "chrom":
        rows = [r for r in json.loads((OUT / "rows.json").read_text())
                if r["kind"] == "30s" and f"{r['pid']}_FullHDwebcam_{r['step']}" == name]
        for r in rows:
            s = r["start"]
            t, p = spectra([x for x in rec if s <= x.timestamp_s < s + SEGMENT_S + 1e-6])
            out |= {f"{s:g}_t": t, f"{s:g}_s": p}
    np.savez_compressed(STEPS / f"{sub}_{name}.npz", **out)
    return name


def background(per_person: dict[str, list[np.ndarray]]) -> np.ndarray:
    """Average spectrum with equal weight per person."""
    b = np.mean([np.concatenate(v).mean(0) for v in per_person.values()], axis=0)
    return b / b.sum()


def entropy(s: np.ndarray) -> np.ndarray:
    return -(s * np.log(s + 1e-12)).sum(1)


def gain(s: np.ndarray, q: tuple[float, float], s0: float) -> np.ndarray:
    """1 = clear window, towards 0 = unclear; ``q`` = 10th and 50th percentile of the training entropies."""
    x = np.maximum(entropy(s) - q[0], 0) / (q[1] - q[0])
    return 1 / (1 + (x / s0) ** 2)


def track_hr(t: np.ndarray, s: np.ndarray, g: np.ndarray | None = None) -> float:
    """F1+ v1.0 from spectra to final HR; ``g`` = weight of each window in the track."""
    if not len(t):
        return float("nan")
    log_e = np.log(s + 1e-12) * (1.0 if g is None else g[:, None])
    runs = np.split(np.arange(t.size), np.flatnonzero(np.diff(t) > 1.5) + 1)
    return float(np.median(np.concatenate(
        [viterbi(fp.GRID, log_e[r], fp.TRACK_SIGMA_BPM, fp.TRACK_JUMP) for r in runs])))


def balanced(rows: list[dict], key: str) -> float:
    e = np.array([[abs(r[key] - r["ref"]), r["ref"] >= 90] for r in rows if np.isfinite([r[key], r["ref"]]).all()])
    return float(np.mean([e[e[:, 1] == h, 0].mean() for h in (0, 1)]))


def _load() -> tuple[list[dict], list[dict]]:
    mcd, ubfc = [], []
    for r in json.loads((OUT / "rows.json").read_text()):
        z = np.load(STEPS / f"chrom_{r['pid']}_FullHDwebcam_{r['step']}.npz")
        k = "whole" if r["kind"] == "whole" else f"{r['start']:g}"
        mcd.append({**r, "t": z[k + "_t"], "s": z[k + "_s"]})
    for r in json.loads((OUT / "rows_ubfc.json").read_text()):
        z = np.load(STEPS / f"ubfc_{r['clip']}.npz")
        ubfc.append({"pid": r["pid"], "clip": r["clip"], "kind": "ubfc", "ref": r["ref"], "F1+": r["v1.0"], "t": z["whole_t"], "s": z["whole_s"]})
    return mcd, ubfc


def _fold(a: tuple) -> list[dict]:
    """Rows of the held-out person (or UBFC), with everything fitted on ``train`` only."""
    step, test, train = a
    b = background(train)
    if step == "step1":
        hr = {f"b{x:g}": lambda t, s, x=x: track_hr(t, flatten(s, b, x)) for x in (0.0, *BETAS)}
    else:
        q = tuple(np.percentile(np.concatenate([entropy(flatten(s, b, BETA)) for v in train.values() for s in v]), (10, 50)))

        def tempered(t: np.ndarray, s: np.ndarray, x: float) -> float:
            f = flatten(s, b, BETA)
            return track_hr(t, f, gain(f, q, x) if len(t) else None)

        hr = {"step1": lambda t, s: track_hr(t, flatten(s, b, BETA))} | {f"s{x:g}": lambda t, s, x=x: tempered(t, s, x) for x in S0}
    return [{k: v for k, v in r.items() if k not in ("t", "s")} | {k: f(r["t"], r["s"]) for k, f in hr.items()} for r in test]


def nested(step: str, workers: int) -> tuple[list[dict], dict[str, str], str]:
    """Leave one person out; the setting used for a person is chosen on the others. (rows, setting per person, for UBFC)."""
    mcd, ubfc = _load()
    pids = sorted({r["pid"] for r in mcd})
    whole = {p: [r["s"] for r in mcd if r["pid"] == p and r["kind"] == "whole"] for p in pids}
    # outer: fitted without the person; inner (to choose the setting): also without the inner test person
    jobs = [(step, [r for r in mcd if r["pid"] == p], {q: whole[q] for q in pids if q != p}) for p in pids] + [(step, ubfc, whole)]
    inner = [(p, q) for p in pids for q in pids if p < q]
    jobs += [(step, [r for r in mcd if r["pid"] == x and r["kind"] == "30s"], {o: whole[o] for o in pids if o not in (p, q)})
             for p, q in inner for x in (p, q)]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        res = list(pool.map(_fold, jobs, chunksize=4))
    outer, u = dict(zip(pids, res)), res[len(pids)]
    rest = iter(res[len(pids) + 1:])
    val: dict[str, list] = {p: [] for p in pids}
    for p, q in inner:
        val[q] += next(rest)  # p scored without p and q -> chooses the setting for q
        val[p] += next(rest)
    chosen = {p: min(VARIANTS[step], key=lambda x: balanced(val[p], x)) for p in pids}
    final = min(VARIANTS[step], key=lambda x: balanced([r for p in pids for r in outer[p] if r["kind"] == "30s"], x))
    for p in pids:
        for r in outer[p]:
            r[step] = r[chosen[p]]
    for r in u:
        r[step] = r[final]
    return [r for p in pids for r in outer[p]] + u, chosen, final


def report(step: str, workers: int) -> dict:
    rows, chosen, final = nested(step, workers)
    (STEPS / f"{step}_rows.json").write_text(json.dumps(rows))
    seg, u = ([r for r in rows if r["kind"] == k] for k in ("30s", "ubfc"))
    groups = {"pieces": seg, "pieces_below90": [r for r in seg if r["ref"] < 90], "pieces_90up": [r for r in seg if r["ref"] >= 90],
              "whole": [r for r in rows if r["kind"] == "whole"], "ubfc": u, "ubfc_90up": [r for r in u if r["ref"] >= 90]}
    base = ["F1+"] + (["step1"] if step == "step2" else [])
    out = {"setting_per_person": chosen, "setting_ubfc": final}
    if step == "step1":
        out["max_gap_to_saved_v1.0"] = max(abs(r["b0"] - r["F1+"]) for r in rows if np.isfinite(r["F1+"]))
    for g, d in groups.items():
        cols = list(dict.fromkeys([*base, step, *VARIANTS[step], *(("v3",) if "v3" in d[0] else ())]))
        out[g] = {"n": len(d), "people": len({r["pid"] for r in d})} | {f"{step} - {m}": compare(d, step, m) for m in base}
        out[g]["mae"] = {m: round(float(np.nanmean([abs(r[m] - r["ref"]) for r in d])), 2) for m in cols}
    out["pieces"]["summary"] = {m: summary(seg, m) for m in (*base, step)}
    (STEPS / f"{step}.json").write_text(json.dumps(out, indent=1))
    return out


def ubfc_v3(table: list[dict]) -> dict[str, float]:
    return {r["clip_id"]: float(r["T3-raw"]) for r in table if (r["dataset"], r["condition"]) == ("ubfc", "baseline")}


def is_good(hr: float, ref: float) -> bool:
    return abs(hr - ref) <= max(5.0, 0.1 * hr)


def limit(rows: list[dict]) -> float:
    """Largest accepted difference to HR v3: 90th percentile over the good results of the training people."""
    return float(np.percentile([abs(r["step1"] - r["v3"]) for r in rows if is_good(r["step1"], r["ref"])], 90))


def refusal(d: list[dict]) -> dict:
    """What refusing does to one group: errors before and after, and which results are lost."""
    err = np.array([abs(r["step1"] - r["ref"]) for r in d])
    good, bad = np.array([is_good(r["step1"], r["ref"]) for r in d]), err > 10
    show = np.array([r["shown"] for r in d])
    return {"n": len(d), "refused": int((~show).sum()), "wrong10_all": int(bad.sum()), "wrong10_shown": int((bad & show).sum()),
            "wrong10_pct_all": 100 * float(bad.mean()), "wrong10_pct_shown": 100 * float(bad[show].mean()),
            "good": int(good.sum()), "good_refused": int((good & ~show).sum()), "good_refused_pct": 100 * float((good & ~show).sum() / good.sum()),
            "mae_all": float(err.mean()), "mae_shown": float(err[show].mean()), "mae_refused": float(err[~show].mean()) if (~show).any() else None}


def step3() -> dict:
    rows = json.loads((STEPS / "step1_rows.json").read_text())
    with (PUBLIC / "per_clip.csv").open() as fh:
        v3 = ubfc_v3(list(csv.DictReader(fh)))
    for r in rows:
        if r["kind"] == "ubfc":
            r["v3"] = v3[r["clip"]]
    assert all(np.isfinite([r["step1"], r["v3"], r["ref"]]).all() for r in rows)
    seg = [r for r in rows if r["kind"] == "30s"]
    lim = {p: limit([r for r in seg if r["pid"] != p]) for p in {r["pid"] for r in seg}}
    final = limit(seg)
    for r in rows:
        r["shown"] = bool(abs(r["step1"] - r["v3"]) <= lim.get(r["pid"], final))
    u = [r for r in rows if r["kind"] == "ubfc"]
    out = {"limit_per_person": lim, "limit_ubfc": final, "pieces": refusal(seg), "pieces_below90": refusal([r for r in seg if r["ref"] < 90]),
           "pieces_90up": refusal([r for r in seg if r["ref"] >= 90]), "whole": refusal([r for r in rows if r["kind"] == "whole"]), "ubfc": refusal(u)}
    a, b, c = (out["pieces"]["wrong10_pct_shown"] <= out["pieces"]["wrong10_pct_all"] / 2, out["pieces"]["good_refused_pct"] <= 15,
               out["ubfc"]["refused"] <= 2)
    out["rule"] = {"a_half_the_wrong_share": a, "b_good_refused_max15": b, "c_ubfc_max2": c, "keep": a and b and c}
    (STEPS / "step3_rows.json").write_text(json.dumps(rows))
    (STEPS / "step3.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("spectra", *VARIANTS, "step3"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    STEPS.mkdir(parents=True, exist_ok=True)
    if a.stage == "step3":
        print(json.dumps(step3(), indent=1))
        return 0
    if a.stage in VARIANTS:
        print(json.dumps(report(a.stage, a.workers), indent=1))
        return 0
    jobs = [(sub, p.stem) for sub in ("chrom", "ubfc") for p in sorted((OUT / sub).glob("*.npz"))]
    jobs = [j for j in jobs if not (STEPS / f"{j[0]}_{j[1]}.npz").exists()]
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        for n in pool.map(spectra_job, jobs):
            print(n, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
