"""Step 3 built into F1+ (D102): can F1+ check itself from its own face pass, without HR v3?

    python -m facevitals.benchmarks.hr_check spectra --workers 5
    python -m facevitals.benchmarks.hr_check score
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from multiprocessing import get_context

import numpy as np

from facevitals.benchmarks.hr_steps import (
    BETA,
    STEPS,
    background,
    flatten,
    is_good,
    refusal,
    track_hr,
)
from facevitals.benchmarks.hr_table import clip, key
from facevitals.benchmarks.mcd_pilot import OUT, SEGMENT_S, subset
from facevitals.benchmarks.public_compare import CACHE
from facevitals.buffer import BufferState
from facevitals.methods.f1_plus import core as fp
from facevitals.rppg.classical import extract_waveform
from facevitals.runtime.pipeline import apply_overrides, load_config
from facevitals.runtime.roi_cache import load_records
from facevitals.signal.tracking import window_spectrum

DIR = OUT.parent / "hr_check"
IDS = ("full_skin", "forehead", "left_cheek", "right_cheek")
PARTS = ("chrom", "pos", "blend", "regions")


class _Parts(fp._Spectra):
    """Per window: CHROM, POS and blended spectrum of the full face, and the joined spectrum of the three regions."""

    def __init__(self, cfg: dict):
        super().__init__(cfg)
        self.kept: list[tuple[float, np.ndarray]] = []

    def _pair(self, window, roi: str) -> dict[str, np.ndarray] | None:
        w = {m: extract_waveform(window, m, roi, **self.kw, **self.extra[m]) for m in fp.WEIGHTS}
        if any(not x.valid.all() or x.metadata.get("flat") for x in w.values()):
            return None
        return {m: window_spectrum(x.values, x.metadata["fs_hz"], fp.GRID) for m, x in w.items()}

    def estimate(self, bw, t, face="tracking"):
        if face != "tracking" or bw.window is None or bw.state is not BufferState.READY:
            return
        pairs = [self._pair(bw.window, r) if bw.roi_ready[k] else None for k, r in enumerate(IDS)]
        out = np.full((len(PARTS), fp.GRID.size), np.nan)
        if pairs[0] is not None:
            out[0], out[1], out[2] = pairs[0]["chrom"], pairs[0]["pos"], fp.blend(pairs[0])
        if all(p is not None for p in pairs[1:]):
            g = np.exp(np.mean([np.log(fp.blend(p) + fp.FLOOR / fp.GRID.size) for p in pairs[1:]], axis=0))
            out[3] = g / g.sum()
        self.kept.append((float(t), out))
        return


def parts(records: list) -> tuple[np.ndarray, np.ndarray]:
    cfg = apply_overrides(load_config(), [f"roi.ids={list(IDS)}"])
    keep = _Parts(cfg)
    stage = fp.SignalStage(fp.SignalBuffer.from_config(cfg["buffer"], cfg["roi"]["ids"]), keep, float(cfg["hr"]["update_interval_s"]))
    list(stage.replay(subset(records, IDS)))
    return (np.array([k[0] for k in keep.kept]),
            np.array([k[1] for k in keep.kept]).reshape(-1, len(PARTS), fp.GRID.size))


def job(a: tuple[str, list[dict]]) -> str:
    name, rows = a
    rec = load_records((CACHE if rows[0]["kind"] == "ubfc" else OUT / "chrom") / f"{name}.npz")[0]
    out = {}
    for r in rows:
        s = r.get("start", 0.0)
        t, p = parts([x for x in rec if s <= x.timestamp_s < s + SEGMENT_S + 1e-6] if r["kind"] == "30s" else rec)
        out |= {key(r) + "|t": t, key(r) + "|s": p}
    np.savez_compressed(DIR / f"{name}.npz", **out)
    return name


def take(t: np.ndarray, s: np.ndarray, part: str) -> tuple[np.ndarray, np.ndarray]:
    x = s[:, PARTS.index(part)]
    ok = np.isfinite(x).all(1)
    return t[ok], x[ok]


def fold(a: tuple) -> list[dict]:
    test, train = a
    b = {p: background(v) for p, v in train.items()}
    out = []
    for r in test:
        hr = {}
        for p in PARTS:
            t, x = take(r["t"], r["s"], p)
            hr[p] = track_hr(t, flatten(x, b[p], BETA)) if len(t) else float("nan")
        out.append({k: v for k, v in r.items() if k not in ("t", "s")} | hr
                   | {"A": abs(hr["chrom"] - hr["pos"]), "B": abs(hr["blend"] - hr["regions"])})
    return out


def limit(rows: list[dict], check: str) -> float:
    d = [r[check] for r in rows if is_good(r["step1"], r["ref"]) and np.isfinite(r[check])]
    return float(np.percentile(d, 90))


def score(workers: int) -> dict:
    rows = json.loads((STEPS / "step1_rows.json").read_text())
    z = {n: np.load(DIR / f"{n}.npz") for n in {clip(r) for r in rows}}
    rows = [r | {"t": z[clip(r)][key(r) + "|t"], "s": z[clip(r)][key(r) + "|s"]} for r in rows]
    mcd, ubfc = ([r for r in rows if (r["kind"] == "ubfc") == u] for u in (False, True))
    pids = sorted({r["pid"] for r in mcd})
    whole = {p: {q: [take(r["t"], r["s"], p)[1] for r in mcd if r["pid"] == q and r["kind"] == "whole"] for q in pids} for p in PARTS}
    jobs = [([r for r in mcd if r["pid"] == q], {p: {o: v for o, v in whole[p].items() if o != q} for p in PARTS}) for q in pids]
    with ProcessPoolExecutor(workers, mp_context=get_context("spawn")) as pool:
        done = [r for x in pool.map(fold, [*jobs, (ubfc, whole)]) for r in x]
    out: dict = {"max_gap_to_step1": max(abs(r["blend"] - r["step1"]) for r in done)}
    seg = [r for r in done if r["kind"] == "30s"]
    for c in ("A", "B"):
        lim = {q: limit([r for r in seg if r["pid"] != q], c) for q in pids}
        final = limit(seg, c)
        d = [r | {"shown": bool(r[c] <= lim.get(r["pid"], final))} for r in done]
        g = {"pieces": [r for r in d if r["kind"] == "30s"], "whole": [r for r in d if r["kind"] == "whole"], "ubfc": [r for r in d if r["kind"] == "ubfc"]}
        g |= {"pieces_90up": [r for r in g["pieces"] if r["ref"] >= 90], "pieces_below90": [r for r in g["pieces"] if r["ref"] < 90]}
        res = {k: refusal(v) for k, v in g.items()}
        rule = (res["pieces"]["wrong10_pct_shown"] <= 5.95, res["pieces"]["good_refused_pct"] <= 15, res["ubfc"]["refused"] <= 2)
        out[c] = {"limits": [min(lim.values()), max(lim.values()), final], "rule_a_b_c": rule, "qualifies": all(rule)} | res
        (DIR / f"rows_{c}.json").write_text(json.dumps(d))
    (DIR / "score.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("spectra", "score"))
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    DIR.mkdir(parents=True, exist_ok=True)
    if a.stage == "score":
        print(json.dumps(score(a.workers), indent=1))
        return 0
    by: dict[str, list] = {}
    for r in json.loads((STEPS / "step1_rows.json").read_text()):
        by.setdefault(clip(r), []).append({k: r[k] for k in ("kind", "clip", "pid", "step", "start") if k in r})
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        for n in pool.map(job, [(n, v) for n, v in by.items() if not (DIR / f"{n}.npz").exists()]):
            print(n, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
