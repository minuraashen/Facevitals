"""HR step 7a (D110, D111): train and test the small MLP that replaces the fixed CHROM / POS mix of F1+.

    python -m facevitals.benchmarks.mcd_mlp data                  # windows and finger-pulse answers of the training people
    python -m facevitals.benchmarks.mcd_mlp cv --test D111        # versions x 5 groups of people x 3 seeds; chooses one
    python -m facevitals.benchmarks.mcd_mlp shuffled --test D111  # the chosen version trained on wrong answers
    python -m facevitals.benchmarks.mcd_mlp check --test D111     # once: final model on the 50 validation people and UBFC
    python -m facevitals.benchmarks.mcd_mlp export --test D111    # the final model as the text file of the app's checker (D112)

Needs the spectra of ``mcd_weights``. The finger pulse is the answer for training and scoring, never an input.
"""

from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
from itertools import pairwise
from multiprocessing import get_context

import numpy as np

from facevitals.benchmarks import mcd_weights as mw
from facevitals.benchmarks.hr_steps import balanced, track_hr
from facevitals.benchmarks.mcd_faces import names
from facevitals.benchmarks.mcd_pilot import ROOT, compare, ppg_ref, stamps, subset, summary
from facevitals.benchmarks.round1.hr_diagnostic import _ppg_hr
from facevitals.datasets.mcd import make_split, read_split, stratum
from facevitals.methods.f1_plus import mlp
from facevitals.methods.f1_plus.checker import FILE
from facevitals.methods.f1_plus.core import FLOOR, GRID, blend
from facevitals.runtime.roi_cache import load_records

OUT = mw.OUT.parent / "mcd_mlp"
FAST, BOTH = (1.0, 1.2, 1.4), (0.8, 1.0, 1.2, 1.4)  # 1.0 = the real recording; the others are copies, sped up or slowed down
TEST_SPEED = 1.5  # only for the safety test of D111, never for training
SPEEDS = (FAST, (0.8, TEST_SPEED))  # the second group came with D111


@dataclass(frozen=True)
class Version:
    speeds: tuple[float, ...] = (1.0,)  # recordings it is trained on
    bpm: bool = False  # the network is told which rate it scores
    edges: tuple[float, ...] = (90,)  # limits (bpm) of the heart-rate ranges that are drawn equally often


VERSIONS = {"plain": Version(), "bpm": Version(bpm=True), "copies": Version(FAST), "copies+bpm": Version(FAST, bpm=True),
            "A": Version(BOTH), "B": Version(BOTH, edges=(60, 75, 90, 105, 120, 140))}
TESTS = {"D110": ("plain", "bpm", "copies", "copies+bpm"), "D111": ("A", "B")}
FOLDS, SEEDS, SEED = 5, (0, 1, 2), 2027
HIDDEN, STEPS, BATCH, RATE, DECAY = (32, 16), 2000, 256, 3e-3, 1e-3
WIDTH = 3.0  # bpm, of the Gaussian answer
MAX_REF_GAP = 5.0  # bpm between the two finger-pulse calculations, for training windows
NEAR_HR = 5.0  # bpm, for "how sure"
PIECE, RANGES = 20, (75, 90, 105, 120, 140)  # safety test: windows in a piece (about 30 s); limits of the ranges in bpm
RIGHT, MAX_LOST, MIN_RIGHT = 5.0, 5.0, 50  # a right reading (bpm); allowed share lost (%); fewest right readings of F1+ in a range


def key(r: dict) -> tuple:
    return r["pid"], r["step"], r["kind"], round(r["start"])


def faster(records: list, speed: float) -> list:
    """The same recording played ``speed`` times faster, or slower below 1 (colours unchanged, times divided)."""
    return [replace(r, timestamp_s=r.timestamp_s / speed, obs=None if r.obs is None else replace(r.obs, timestamp_s=r.timestamp_s / speed))
            for r in records]


def answers(name: str, t: np.ndarray, speed: float) -> np.ndarray:
    """(windows, 2): finger-pulse HR of the 10 s before each time, by spectrum and by beats; NaN where it is missing."""
    pid, _, step = name.split("_")
    x, pt = stamps(ROOT / f"ppg/{pid}_{step}.PW")
    pt = pt - stamps(ROOT / f"meta/{name}.txt")[1][0]
    out = np.full((t.size, 2), np.nan)
    for i, b in enumerate(t * speed):
        a = b - 10 * speed
        if a >= pt[0] and b <= pt[-1]:
            spectrum, beats = ppg_ref(pt, x, a, b) if speed >= 1 else (_ppg_hr(pt, x, a, b), ppg_ref(pt, x, b - 10, b)[1])
            out[i] = np.array([spectrum, beats]) * speed
    return out


def data_job(a: tuple[str, tuple[float, ...]]) -> dict[str, np.ndarray]:
    name, speeds = a
    out = defaultdict(list)
    for speed in speeds:
        if speed == 1.0:
            z = np.load(mw.OUT / f"{name}.npz")
            t, s = z["0|t"], z["0|s"]
        else:
            t, s = mw.pair_spectra(faster(subset(load_records(mw.FACES / f"{name}.npz")[0], ("full_skin",)), speed))
        if len(t):
            out["wide"].append(mlp.wide(s).astype(np.float32))
            out["ref"].append(answers(name, t, speed))
            out["speed"].append(np.full(t.size, speed))
            out["window"].append(np.arange(t.size))
    return {k: np.concatenate(v) for k, v in out.items()}


def groups_of_people() -> dict[str, int]:
    """Five groups of 30 training people with the same mix of heart rates at rest and after exercise."""
    hr: dict[str, dict[str, float]] = defaultdict(dict)
    with (ROOT / "db.csv").open() as fh:
        for r in csv.DictReader(fh):
            hr[r["patient_id"]][r["step"]] = float(r["pulse"])
    people = [p for p, g in read_split().items() if g == "train"]
    return {p: int(k) for p, k in make_split({p: stratum(hr[p]["before"], hr[p]["after"]) for p in people},
                                            {str(k): len(people) // FOLDS for k in range(FOLDS)}, SEED).items()}


def prepare(pool: ProcessPoolExecutor) -> None:
    """Adds the speeds that are not there yet. Older rows keep their place, so that D110 can be repeated exactly."""
    clips, fold = names("train"), groups_of_people()
    person = np.array([int(c.split("_")[0]) for c in clips])
    group = np.array([fold[c.split("_")[0]] for c in clips])
    done = (OUT / "windows.npz").exists()
    rows, wide = [dict(np.load(OUT / "windows.npz"))] if done else [], [np.load(OUT / "wide.npy")] if done else []
    for speeds in SPEEDS:
        if done and np.isin(speeds, rows[0]["speed"]).all():
            continue
        parts = list(pool.map(data_job, [(c, speeds) for c in clips], chunksize=2))
        clip = np.repeat(np.arange(len(clips)), [len(p["window"]) for p in parts])
        ref = np.concatenate([p["ref"] for p in parts])
        wide.append(np.concatenate([p["wide"] for p in parts]))
        rows.append({"clip": clip, "person": person[clip], "fold": group[clip], "ref": ref[:, 0], "sure": np.abs(ref[:, 0] - ref[:, 1]) <= MAX_REF_GAP}
                    | {k: np.concatenate([p[k] for p in parts]) for k in ("speed", "window")})
    np.save(OUT / "part_wide.npy", np.concatenate(wide))
    np.savez(OUT / "part_windows.npz", clips=np.array(clips), **{k: np.concatenate([r[k] for r in rows]) for k in rows[-1] if k != "clips"})
    (OUT / "part_wide.npy").rename(OUT / "wide.npy")
    (OUT / "part_windows.npz").rename(OUT / "windows.npz")


def shares(person: np.ndarray, ref: np.ndarray, edges: tuple[float, ...] = (90,)) -> np.ndarray:
    """Chance of each window to be drawn: every heart-rate range equally, and every person equally within each."""
    w, part = np.zeros(ref.size), np.digitize(ref, edges)
    for r in np.unique(part):
        k = np.flatnonzero(part == r)
        _, who, count = np.unique(person[k], return_inverse=True, return_counts=True)
        w[k] = 1 / (count[who] * count.size)
    return w / w.sum()


def shuffle_answers(z: dict, seed: int) -> np.ndarray:
    """Every video gets the answers of a video of another person (same speed, same place in the video)."""
    who, rng = np.array([c.split("_")[0] for c in z["clips"]]), np.random.default_rng(seed)
    while True:
        order = rng.permutation(len(who))
        other = np.empty_like(order)
        other[order] = np.roll(order, 1)
        if (who[other] != who).all():
            break
    ref = np.full(z["ref"].size, np.nan)
    place = {(c, s): np.flatnonzero((z["clip"] == c) & (z["speed"] == s)) for c in range(len(other)) for s in np.unique(z["speed"])}
    for (c, s), k in place.items():
        src = place[other[c], s]
        if k.size and src.size:
            ref[k] = z["ref"][src[np.arange(k.size) % src.size]]
    return ref


def train(people: np.ndarray, version: str, seed: int, shuffled: bool = False) -> tuple[list[tuple[np.ndarray, np.ndarray]], float]:
    """Train one network on ``people`` (ID numbers); returns its layers and the last training loss."""
    import torch

    torch.set_num_threads(1)
    v = VERSIONS[version]
    z = dict(np.load(OUT / "windows.npz"))
    w = np.load(OUT / "wide.npy", mmap_mode="r")
    ref = shuffle_answers(z, SEED) if shuffled else z["ref"]
    use = np.flatnonzero(np.isin(z["person"], people) & z["sure"] & np.isfinite(ref) & (ref >= GRID[0]) & (ref <= GRID[-1])
                         & np.isin(z["speed"], v.speeds))
    torch.manual_seed(seed)
    draw = np.random.default_rng(seed).choice(use, size=(STEPS, BATCH), p=shares(z["person"][use], ref[use], v.edges))
    index, rate = torch.from_numpy(mlp.INDEX), torch.tensor((GRID - 100) / 40, dtype=torch.float32)[None, :, None]
    sizes = [2 * mlp.INDEX.shape[1] + v.bpm, *HIDDEN, 1]
    net = torch.nn.Sequential(*[m for a, b in pairwise(sizes) for m in (torch.nn.Linear(a, b), torch.nn.ReLU())][:-1])
    opt = torch.optim.AdamW(net.parameters(), lr=RATE, weight_decay=DECAY)
    plan = torch.optim.lr_scheduler.CosineAnnealingLR(opt, STEPS)
    grid, seen = torch.tensor(GRID, dtype=torch.float32), []
    for k in draw:
        x = torch.from_numpy(np.asarray(w[np.sort(k)]))[:, :, index].movedim(1, 2).flatten(2)
        if v.bpm:
            x = torch.cat([x, rate.expand(BATCH, -1, 1)], -1)
        y = torch.softmax(-0.5 * ((grid - torch.tensor(ref[np.sort(k)], dtype=torch.float32)[:, None]) / WIDTH) ** 2, 1)
        loss = -(y * torch.log_softmax(net(x)[..., 0], 1)).sum(1).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        plan.step()
        seen.append(float(loss.detach()))
    layers = [(m.weight.detach().numpy().T.astype(float), m.bias.detach().numpy().astype(float)) for m in net if hasattr(m, "weight")]
    return layers, float(np.mean(seen[-100:]))


def read_out(t: np.ndarray, s: np.ndarray, layers: list) -> tuple[float, float]:
    """(final HR, how sure) of one piece or video."""
    if not len(t):
        return float("nan"), float("nan")
    p = mlp.posterior(s, layers)
    hr = track_hr(t, p)
    return hr, float(p[:, np.abs(GRID - hr) <= NEAR_HR].sum(1).mean())


def f1_job(clip: str) -> list[dict]:
    """The pieces of one video with their finger-pulse HR and the result of F1+ v1.0."""
    z = np.load(mw.OUT / f"{clip}.npz")
    return [r | {"F1+": mw.hr_of(z[f"{i}|t"], z[f"{i}|s"], (mw.NOW,))[mw.col(mw.NOW)]} for i, r in enumerate(json.loads(str(z["rows"])))]


def score(clips: list[str], layers: list) -> dict[tuple, tuple[float, float]]:
    """(final HR, how sure) of the network for every piece and whole video."""
    out = {}
    for c in clips:
        z = np.load(mw.OUT / f"{c}.npz")
        for i, r in enumerate(json.loads(str(z["rows"]))):
            out[key(r)] = read_out(z[f"{i}|t"], z[f"{i}|s"], layers)
    return out


def spectra(wide: np.ndarray) -> np.ndarray:
    """(windows, 2, 277) unit-sum CHROM and POS spectra again, from what ``mlp.wide`` made of them."""
    e = np.exp(3 * (wide[..., : GRID.size].astype(float) - 1))
    return e * (1 + FLOOR) / e.sum(-1, keepdims=True) - FLOOR / GRID.size


def safety(fold: int, layers: list) -> dict[tuple, dict]:
    """Real and sped-up recordings of the people left out, in pieces of ``PIECE`` windows: result of F1+ and of the network."""
    z, w, out = dict(np.load(OUT / "windows.npz")), np.load(OUT / "wide.npy", mmap_mode="r"), {}
    t = np.arange(PIECE, dtype=float)
    for speed in (1.0, TEST_SPEED):
        rows = np.flatnonzero((z["fold"] == fold) & (z["speed"] == speed))
        for c in np.unique(z["clip"][rows]):
            k = rows[z["clip"][rows] == c]
            for i in range(0, k.size - PIECE + 1, PIECE):
                q = k[i : i + PIECE]
                if (np.isfinite(z["ref"][q]) & z["sure"][q]).mean() < 0.8:
                    continue
                s = spectra(np.asarray(w[q]))
                out[speed, int(c), i] = {"speed": speed, "ref": float(np.median(z["ref"][q])), "mlp": track_hr(t, mlp.posterior(s, layers)),
                                         "F1+": track_hr(t, np.array([blend({"chrom": a, "pos": b}) for a, b in s]))}
    return out


def readings_lost(pieces: list[dict], version: str) -> dict[str, dict]:
    """Per speed and heart-rate range: share (%) of the pieces F1+ read right that the network reads wrong, mean of the seeds."""
    names_ = [f"below {RANGES[0]}", *(f"{a}-{b}" for a, b in pairwise(RANGES)), f"{RANGES[-1]} or more"]
    out = {}
    for speed in (1.0, TEST_SPEED):
        for k, name in enumerate(names_):
            d = [p for p in pieces if p["speed"] == speed and np.digitize(p["ref"], RANGES) == k]
            if not d:
                continue
            ref = np.array([p["ref"] for p in d])
            f1 = np.abs(np.array([p["F1+"] for p in d]) - ref)
            net = np.abs(np.array([[p[f"{version}|{s}"] for s in SEEDS] for p in d]) - ref[:, None])
            right = f1 <= RIGHT
            if right.sum() >= MIN_RIGHT:
                out[f"{'real' if speed == 1 else 'sped-up'} {name}"] = {
                    "pieces": len(d), "lost_pct": 100 * float((net[right] > RIGHT).mean()), "right_pct": [100 * float((net <= RIGHT).mean()), 100 * float(right.mean())],
                    "mae": [float(net.mean()), float(f1.mean())]}
    return out


def fold_job(a: tuple[str, int, int, bool]) -> tuple[tuple, float, dict, dict]:
    version, fold, seed, shuffled = a
    z = np.load(OUT / "windows.npz")
    person, where = z["person"], z["fold"]
    layers, loss = train(np.unique(person[where != fold]), version, seed, shuffled)
    held = {int(p) for p in np.unique(person[where == fold])}
    return a, loss, score([c for c in names("train") if int(c.split("_")[0]) in held], layers), {} if shuffled else safety(fold, layers)


def by_hr(rows: list[dict], cols: tuple[str, ...]) -> dict:
    """Metrics of each method, and the first one minus each other one."""
    d = [r for r in rows if np.isfinite(r["ref"])]
    parts = {"pieces": [r for r in d if r["kind"] == "30s"], "whole": [r for r in d if r["kind"] == "whole"]}
    for k in ("pieces", "whole"):
        parts |= {f"{k}_below90": [r for r in parts[k] if r["ref"] < 90], f"{k}_90up": [r for r in parts[k] if r["ref"] >= 90]}
    parts["pieces_105up"] = [r for r in parts["pieces"] if r["ref"] >= 105]
    return {g: {c: summary(v, c) for c in cols} | {f"{cols[0]} - {c}": compare(v, cols[0], c) for c in cols[1:]} for g, v in parts.items()}


def cv(pool: ProcessPoolExecutor, test: str) -> dict:
    jobs = [(v, f, s, False) for s in SEEDS for v in TESTS[test] for f in range(FOLDS)]
    rows, loss = {key(r): r for part in pool.map(f1_job, names("train"), chunksize=4) for r in part}, defaultdict(list)
    safe: dict[tuple, dict] = defaultdict(dict)
    for (v, f, s, _), last, part, pieces in pool.map(fold_job, jobs):
        loss[v].append(last)
        for k, (hr, sure) in part.items():
            rows[k] |= {f"{v}|{s}": hr, f"{v}|{s}|sure": sure}
        for k, p in pieces.items():
            safe[k] |= {"speed": p["speed"], "ref": p["ref"], "F1+": p["F1+"], f"{v}|{s}": p["mlp"]}
        print(f"{v:11s} group {f} seed {s}: training loss {last:.3f}", flush=True)
    rows = list(rows.values())
    pieces = [r for r in rows if r["kind"] == "30s"]
    err = {v: [balanced(pieces, f"{v}|{s}") for s in SEEDS] for v in TESTS[test]}
    now, mean = balanced(pieces, "F1+"), {v: float(np.mean(e)) for v, e in err.items()}
    lost = {v: readings_lost(list(safe.values()), v) for v in TESTS[test]}
    passed = [v for v in TESTS[test] if test == "D110" or all(x["lost_pct"] <= MAX_LOST for x in lost[v].values())]
    best = min(passed, key=mean.get) if passed else None
    (OUT / test / "cv_rows.json").write_text(json.dumps(rows))
    return {"F1+": now, "mean_of_both_errors": mean, "per_seed": err, "training_loss": {v: float(np.mean(x)) for v, x in loss.items()},
            "safety": lost, "passed_safety": passed, "chosen": best, "better_than_F1+": best is not None and mean[best] < now,
            } | {v: by_hr(rows, (f"{v}|0", "F1+")) for v in TESTS[test]}


def refuse_least_sure(rows: list[dict], limit: float) -> dict:
    d = [r for r in rows if r["kind"] == "30s" and np.isfinite([r["mlp"], r["ref"]]).all()]
    bad, show = np.array([abs(r["mlp"] - r["ref"]) > 10 for r in d]), np.array([r["sure"] >= limit for r in d])
    return {"limit": limit, "pieces": len(d), "refused_pct": 100 * float((~show).mean()), "wrong10_pct_all": 100 * float(bad.mean()),
            "wrong10_pct_shown": 100 * float(bad[show].mean()), "right_but_refused_pct": 100 * float((~show & ~bad).sum() / (~bad).sum())}


def check(pool: ProcessPoolExecutor, test: str) -> dict:
    out_dir = OUT / test
    chosen = json.loads((out_dir / "cv.json").read_text())
    if not chosen["better_than_F1+"]:
        raise SystemExit(f"no version passed on the training people: stop ({test})")
    if (out_dir / "check.json").exists():
        raise SystemExit(f"the validation check was already made once ({test})")
    version = chosen["chosen"]
    layers, loss = train(np.unique(np.load(OUT / "windows.npz")["person"]), version, 0)
    (out_dir / "model.json").write_text(json.dumps({"version": version, "decision": test, "layers": [{"weights": w.tolist(), "bias": b.tolist()} for w, b in layers]}))
    rows, got = [r for part in pool.map(f1_job, names("val"), chunksize=4) for r in part], score(names("val"), layers)
    for r in rows:
        r["mlp"], r["sure"] = got[key(r)]
    dev = {}
    for kind in ("ubfc", "30s", "whole"):
        dev[kind] = []
        for r in mw.dev_rows(kind):
            hr, sure = read_out(*mw.dev_spectra(r), layers)
            dev[kind].append(r | {"mlp": hr, "sure": sure})
    out = by_hr(rows, ("mlp", "F1+"))
    ubfc = {"mlp": summary(dev["ubfc"], "mlp"), "F1+": summary(dev["ubfc"], "F1+"), "mlp - F1+": compare(dev["ubfc"], "mlp", "F1+")}
    d = "mlp - F1+"
    shuffled = json.loads((out_dir / "shuffled.json").read_text())["pieces"]["real - shuffled"]["diff"]
    rule = {"better_at_90_or_more": out["pieces_90up"][d]["diff"][0] < 0, "below_90_not_worse": out["pieces_below90"][d]["diff"][0] <= mw.LIMIT,
            "ubfc_not_worse": ubfc[d]["diff"][0] <= mw.LIMIT, "clearly_better_overall": out["pieces"][d]["diff"][2] < 0,
            "beats_shuffled_answers": shuffled[2] < 0}
    if test != "D110":
        rule["105_or_more_not_worse"] = out["pieces_105up"][d]["diff"][0] <= mw.LIMIT
    cvr = [{"kind": r["kind"], "ref": r["ref"], "mlp": r[f"{version}|0"], "sure": r[f"{version}|0|sure"]} for r in json.loads((out_dir / "cv_rows.json").read_text())]
    tenth = float(np.nanpercentile([r["sure"] for r in cvr if r["kind"] == "30s"], 10))
    (out_dir / "check_rows.json").write_text(json.dumps({"val": rows, "dev": dev}))
    return {"version": version, "training_loss": loss, "numbers": int(sum(w.size + b.size for w, b in layers)), "rule": rule, "keep": all(rule.values()),
            "ubfc": ubfc, "pilot_pieces": {c: summary(dev["30s"], c) for c in ("mlp", "F1+")}, "unsure_training": refuse_least_sure(cvr, tenth),
            "unsure_validation": refuse_least_sure(rows, tenth)} | out


def shuffled(pool: ProcessPoolExecutor, test: str) -> dict:
    version = json.loads((OUT / test / "cv.json").read_text())["chosen"]
    wrong = {k: hr for _, _, part, _ in pool.map(fold_job, [(version, f, 0, True) for f in range(FOLDS)]) for k, (hr, _) in part.items()}
    rows = [{k: r[k] for k in ("pid", "step", "kind", "start", "ref")} | {"real": r[f"{version}|0"], "shuffled": wrong[key(r)]}
            for r in json.loads((OUT / test / "cv_rows.json").read_text())]
    return {"version": version} | by_hr(rows, ("real", "shuffled"))


def export(test: str) -> None:
    """The final model and its limits as ``checker.json``; short numbers that give back exactly the trained float32 values."""
    model, done = (json.loads((OUT / test / f"{k}.json").read_text()) for k in ("model", "check"))
    layers = [{k: np.vectorize(lambda v: float(str(np.float32(v))))(np.array(x[k])).tolist() for k in ("weights", "bias")} for x in model["layers"]]
    d = {"about": f"Checker of F1+ (D112): small MLP of {test}, version {model['version']}, trained on the 150 training people of datasets/splits/mcd_v1.csv",
         "near_bpm": NEAR_HR, "min_sure": done["unsure_training"]["limit"], "layers": layers}
    FILE.write_text("{\n" + ",\n".join(f"{json.dumps(k)}: {json.dumps(v)}" for k, v in d.items()) + "\n}\n")
    print("saved", FILE)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("data", "cv", "shuffled", "check", "export"))
    ap.add_argument("--test", choices=tuple(TESTS), default="D111")
    ap.add_argument("--workers", type=int, default=5)
    a = ap.parse_args(argv)
    if a.stage == "export":
        export(a.test)
        return 0
    (OUT / a.test).mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        if a.stage == "data":
            prepare(pool)
            return 0
        out = {"cv": cv, "shuffled": shuffled, "check": check}[a.stage](pool, a.test)
    (OUT / a.test / f"{a.stage}.json").write_text(json.dumps(out, indent=1))
    print("saved", OUT / a.test / f"{a.stage}.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
