"""HR step 8 (D108): how much CHROM and how much POS should F1+ use? No training, one number is chosen.

    python -m facevitals.benchmarks.mcd_weights spectra train --workers 5   # CHROM and POS spectra, once
    python -m facevitals.benchmarks.mcd_weights tune                        # choose on the 150 training people
    python -m facevitals.benchmarks.mcd_weights check                       # only if another mix won: 50 validation people + UBFC

Needs the face pass of ``mcd_faces``. UBFC and pilot spectra come from ``hr_check``. Saves numbers only.
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from facevitals.benchmarks.hr_check import DIR as DEV
from facevitals.benchmarks.hr_check import PARTS, _Parts
from facevitals.benchmarks.hr_steps import STEPS, balanced, track_hr
from facevitals.benchmarks.hr_table import clip, key
from facevitals.benchmarks.mcd_faces import OUT as FACES
from facevitals.benchmarks.mcd_faces import names
from facevitals.benchmarks.mcd_pilot import compare, subset, summary
from facevitals.benchmarks.mcd_val import spans
from facevitals.buffer import BufferState
from facevitals.methods.f1_plus import core as fp
from facevitals.runtime.roi_cache import load_records

OUT = FACES.parent / "mcd_weights"
CHROM = (0.5, 0.6, 0.7, 0.8)  # share of CHROM; POS gets the rest
NOW = 0.7
LIMIT = 0.3


def col(w: float) -> str:
    return f"{w:.1f}/{1 - w:.1f}"


class _Pair(_Parts):
    """Keeps the CHROM and the POS spectrum of every window F1+ uses."""

    def estimate(self, bw, t, face="tracking"):
        if face != "tracking" or bw.window is None or bw.state is not BufferState.READY or not bw.roi_ready[0]:
            return
        p = self._pair(bw.window, "full_skin")
        if p is not None:
            self.kept.append((float(t), np.stack([p["chrom"], p["pos"]])))


def pair_spectra(records: list) -> tuple[np.ndarray, np.ndarray]:
    """(window times, windows x [CHROM, POS] x heart-rate grid); ``records``: full face only."""
    cfg = fp.f1_config()
    keep = _Pair(cfg)
    stage = fp.SignalStage(fp.SignalBuffer.from_config(cfg["buffer"], cfg["roi"]["ids"]), keep, float(cfg["hr"]["update_interval_s"]))
    list(stage.replay(records))
    return np.array([k[0] for k in keep.kept]), np.array([k[1] for k in keep.kept]).reshape(-1, 2, fp.GRID.size)


def spectra_job(name: str) -> str:
    rec = subset(load_records(FACES / f"{name}.npz")[0], ("full_skin",))
    rows, out = spans(name, rec[-1].timestamp_s), {}
    for i, r in enumerate(rows):
        out[f"{i}|t"], out[f"{i}|s"] = pair_spectra([x for x in rec if r["start"] <= x.timestamp_s < r["end"] + 1e-6])
    part = OUT / f"part_{name}.npz"
    np.savez_compressed(part, rows=json.dumps(rows), **out)
    part.rename(OUT / f"{name}.npz")
    return name


def hr_of(t: np.ndarray, s: np.ndarray, mixes: tuple[float, ...] = CHROM) -> dict[str, float]:
    """Final F1+ heart rate for every mix (share of CHROM)."""
    return {col(w): track_hr(t, np.array([fp.blend({"chrom": c, "pos": p}, {"chrom": w, "pos": 1 - w}) for c, p in s]).reshape(-1, fp.GRID.size))
            for w in mixes}


def clip_job(name: str) -> list[dict]:
    z = np.load(OUT / f"{name}.npz")
    return [r | hr_of(z[f"{i}|t"], z[f"{i}|s"]) for i, r in enumerate(json.loads(str(z["rows"])))]


def dev_spectra(r: dict) -> tuple[np.ndarray, np.ndarray]:
    """One of the 59 development videos (or a piece of it), from the spectra saved for D102."""
    z = np.load(DEV / f"{clip(r)}.npz")
    t, s = z[key(r) + "|t"], z[key(r) + "|s"][:, [PARTS.index("chrom"), PARTS.index("pos")]]
    ok = np.isfinite(s).all((1, 2))
    return t[ok], s[ok]


def dev_job(r: dict) -> dict:
    return r | hr_of(*dev_spectra(r))


def dev_rows(kind: str) -> list[dict]:
    return [{k: r[k] for k in ("kind", "clip", "pid", "step", "start", "ref", "F1+") if k in r}
            for r in json.loads((STEPS / "step3_rows.json").read_text()) if r["kind"] == kind]


def choose(rows: list[dict]) -> tuple[float, dict[str, float]]:
    """Lowest mean of the errors below 90 bpm and at 90 or more; on a tie the mix nearest to the present one."""
    score = {w: balanced(rows, col(w)) for w in CHROM}
    return min(CHROM, key=lambda w: (round(score[w], 6), abs(w - NOW))), {col(w): score[w] for w in CHROM}


def groups(rows: list[dict]) -> dict[str, list[dict]]:
    d = [r for r in rows if r["kind"] == "30s" and np.isfinite(r["ref"])]
    return {"pieces": d, "pieces_below90": [r for r in d if r["ref"] < 90], "pieces_90up": [r for r in d if r["ref"] >= 90],
            "pieces_rest": [r for r in d if r["step"] == "before"], "pieces_after": [r for r in d if r["step"] == "after"],
            "pieces_reference_sure": [r for r in d if abs(r["ref"] - r["ref_peaks"]) <= 5],
            "whole": [r for r in rows if r["kind"] == "whole" and np.isfinite(r["ref"])]}


def describe(rows: list[dict], others: list[float]) -> dict:
    return {g: {"n": len(d)} | {col(w): summary(d, col(w)) for w in dict.fromkeys([NOW, *others])}
            | {f"{col(w)} - {col(NOW)}": compare(d, col(w), col(NOW)) for w in others if w != NOW} for g, d in groups(rows).items()}


def rule(val: dict, ubfc: dict, new: str) -> dict[str, bool]:
    """D108: the new mix replaces the present one only if all hold."""
    d = f"{new} - {col(NOW)}"
    gap = {g: val[g][d]["diff"][0] for g in ("pieces_90up", "pieces_below90")}
    return {"better_at_90_or_more": gap["pieces_90up"] < 0, "below_90_not_worse": gap["pieces_below90"] <= LIMIT,
            "ubfc_not_worse": ubfc["diff"][0] <= LIMIT, "clearly_better_overall": val["pieces"][d]["diff"][2] < 0}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("spectra", "tune", "check"))
    ap.add_argument("group", nargs="?", choices=("train", "val", "fresh"), default="train")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    OUT.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        if a.stage == "spectra":
            todo = [n for n in names(a.group) if not (OUT / f"{n}.npz").exists()]
            for i, _ in enumerate(pool.map(spectra_job, todo), 1):
                if i % 25 == 0 or i == len(todo):
                    print(f"{i}/{len(todo)}", flush=True)
            return 0
        if a.stage == "tune":
            same = [r for k in ("30s", "whole", "ubfc") for r in pool.map(dev_job, dev_rows(k), chunksize=8)]
            gap = max(abs(r[col(NOW)] - r["F1+"]) for r in same)
            rows = [r for rs in pool.map(clip_job, names("train"), chunksize=4) for r in rs]
            best, score = choose(groups(rows)["pieces"])
            out = {"same_as_F1+_on_development_videos_max_gap": gap, "chosen": best, "mean_of_both_errors": score} | describe(rows, list(CHROM))
        else:
            best = json.loads((OUT / "tune.json").read_text())["chosen"]
            if best == NOW:
                raise SystemExit("the present mix won on the training people: nothing to check (D108)")
            rows = [r for rs in pool.map(clip_job, names("val"), chunksize=4) for r in rs]
            u = list(pool.map(dev_job, dev_rows("ubfc")))
            out = describe(rows, [best]) | {"ubfc": compare(u, col(best), col(NOW))}
            out["rule"] = rule(out, out["ubfc"], col(best))
            out["keep"] = all(out["rule"].values())
    (OUT / f"{a.stage}_rows.json").write_text(json.dumps(rows))
    (OUT / f"{a.stage}.json").write_text(json.dumps(out, indent=1))
    print("saved", OUT / f"{a.stage}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
