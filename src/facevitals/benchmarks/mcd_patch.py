"""HR step 7b (D113): train and test the patch network (``methods/patch_net``) on the MCD-rPPG training people.

    python -m facevitals.benchmarks.mcd_patch data                       # even samples, pulse rhythm and answers
    python -m facevitals.benchmarks.mcd_patch try base --set steps=3000  # settings; judged on the 20 pilot people only
    python -m facevitals.benchmarks.mcd_patch cv                         # both versions x 5 groups of people x 3 runs
    python -m facevitals.benchmarks.mcd_patch more                       # wrong answers; half of the people
    python -m facevitals.benchmarks.mcd_patch report

Step 2 (D114), after the face pass of the new people and ``mcd_weights spectra fresh``:

    python -m facevitals.benchmarks.mcd_patch empty                      # does it help to also learn from recordings without a pulse?
    python -m facevitals.benchmarks.mcd_patch data val extra fresh ubfc
    python -m facevitals.benchmarks.mcd_patch final                      # trained on everybody except the fresh and final test people
    python -m facevitals.benchmarks.mcd_patch check                      # once: 50 fresh people and UBFC
    python -m facevitals.benchmarks.mcd_patch export                     # the kept network as the app's model file (D115)

Needs the face pass of ``mcd_faces`` and the spectra of ``mcd_weights``. The finger pulse is used for training and
scoring, never as an input. ``cv`` and ``more`` continue where they stopped.
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass, replace
from multiprocessing import get_context

import numpy as np

from facevitals.benchmarks import mcd_mlp as mm
from facevitals.benchmarks import mcd_weights as mw
from facevitals.benchmarks.hr_steps import track_hr
from facevitals.benchmarks.mcd_faces import names
from facevitals.benchmarks.mcd_pilot import ROOT, stamps, subset
from facevitals.datasets.mcd import FRONT
from facevitals.methods.f1_plus.checker import Checker
from facevitals.methods.f1_plus.core import GRID
from facevitals.methods.patch_net.core import FILE
from facevitals.methods.patch_net.net import (
    COLUMNS,
    FS,
    PATCHES,
    RAW,
    SECONDS,
    WINDOW,
    WINDOWS,
    PatchNet,
    T,
    around,
    cut,
    even,
    swap_pulse,
)
from facevitals.runtime.roi_cache import load_records

OUT = mw.OUT.parent / "mcd_patch"
SPEEDS = (0.7, 0.8, 0.9, 1.1, 1.2, 1.3, 1.4)  # copies for training; 1.5 is kept for the safety test
COPY_RANGES = (60, 75, 90, 105, 120, 140)  # limits (bpm) of the ranges the copies are drawn from equally often
NEW_HR = (45.0, 175.0)  # bpm of the artificial pulses
NEW_SIZE = (0.4, 1.2)  # strength of an artificial pulse against the real one
MIN_SURE, MIN_SEEN = 0.8, 0.9  # a training piece needs this share of trusted answers and of frames with a face
VERSIONS = ("real", "artificial")
LEARN = ("train", "val", "extra")  # people of the final training (D114)


@dataclass(frozen=True)
class Setting:
    steps: int = 6000  # in total
    before: float = 0.0  # share of the steps on artificial pulses, at the start
    batch: int = 32
    rate: float = 2e-3
    decay: float = 1e-2
    drop: float = 0.1
    wave: float = 1.0  # weight of the pulse-signal part of the loss
    empty: int = 0  # pieces without a pulse in every batch (D114)


# ---------------------------------------------------------------- data


def pulse_phase(pt: np.ndarray, v: np.ndarray, hr: np.ndarray, n: int) -> np.ndarray:
    """Phase (rad, always growing) of the finger pulse at ``RAW`` even samples per second; ``hr``: its trusted rates."""
    from scipy.signal import butter, hilbert, sosfiltfilt

    if hr.size < 10:
        return np.zeros(n)
    fs, lo, hi = 2 * RAW, *np.percentile(hr, [5, 95]) / 60
    y = np.interp(np.arange(2 * n) / fs, pt, v)
    y = sosfiltfilt(butter(2, [0.7 * lo, 1.4 * hi], "band", fs=fs, output="sos"), y - y.mean())
    return np.unwrap(np.angle(hilbert(y)))[::2]


def data_job(name: str) -> dict:
    """Even samples, pulse phase and one answer per second of a video, and F1+ on its pieces played 1.5 times as fast.

    UBFC clips get no answers here: they are only scored, with the heart rate of the dataset.
    """
    rec = load_records(mw.FACES / f"{name}.npz")[0]
    t = np.array([r.timestamp_s for r in rec])
    v = np.concatenate([np.load(mw.FACES / f"{name}.grid.npy").reshape(t.size, -1), np.load(mw.FACES / f"{name}.move.npy")], 1)
    x, seen = even(t, v, t[-1])
    if f"_{FRONT}_" not in name:
        none = np.full(1, np.nan)
        return {"x": np.column_stack([x, np.zeros(len(x))]).astype(np.float32), "seen": seen, "ref": none, "sure": none > 0, "fast": []}
    two = mm.answers(name, np.arange(int(t[-1]) - WINDOW + 1) + float(WINDOW), 1.0)
    sure = np.isfinite(two).all(1) & (np.abs(two[:, 0] - two[:, 1]) <= mm.MAX_REF_GAP)
    pid, _, step = name.split("_")
    pulse, pt = stamps(ROOT / f"ppg/{pid}_{step}.PW")
    phase = pulse_phase(pt - stamps(ROOT / f"meta/{name}.txt")[1][0], pulse, two[sure, 0], len(x))
    skin, long, fast = subset(rec, ("full_skin",)), SECONDS * mm.TEST_SPEED, []
    for a in np.arange(0, t[-1] - long + 0.5, long):
        ft, s = mw.pair_spectra(mm.faster([r for r in skin if a <= r.timestamp_s < a + long + 1e-6], mm.TEST_SPEED))
        ans = mm.answers(name, ft, mm.TEST_SPEED)
        ok = np.isfinite(ans).all(1) & (np.abs(ans[:, 0] - ans[:, 1]) <= mm.MAX_REF_GAP)
        if ok.size and ok.mean() >= MIN_SURE:
            fast.append({"pid": pid, "step": step, "kind": "fast", "start": float(a), "ref": float(np.median(ans[:, 0])),
                         "F1+": mw.hr_of(ft, s, (mw.NOW,))[mw.col(mw.NOW)]})
    return {"x": np.column_stack([x, phase]).astype(np.float32), "seen": seen, "ref": two[:, 0], "sure": sure, "fast": fast}


def prepare(pool: ProcessPoolExecutor, group: str) -> None:
    clips = names(group)
    parts = list(pool.map(data_job, clips, chunksize=2))
    fold = mm.groups_of_people() if group == "train" else {}
    size = np.array([len(p["x"]) for p in parts])
    x = np.zeros((len(parts), size.max(), COLUMNS + 1), np.float32)
    seen = np.zeros(x.shape[:2], bool)
    ref = np.full((len(parts), max(len(p["ref"]) for p in parts)), np.nan)
    sure = np.zeros(ref.shape, bool)
    for i, p in enumerate(parts):
        x[i, : size[i]], seen[i, : size[i]] = p["x"], p["seen"]
        ref[i, : len(p["ref"])], sure[i, : len(p["ref"])] = p["ref"], p["sure"]
    np.save(OUT / f"{group}_x.npy", x)
    (OUT / f"{group}_fast.json").write_text(json.dumps([r for p in parts for r in p["fast"]]))
    np.savez(OUT / f"{group}.npz", clips=np.array(clips), size=size, seen=seen, ref=ref, sure=sure,
             person=np.array([int(c.split("_")[0]) if f"_{FRONT}_" in c else -1 - i for i, c in enumerate(clips)]), fold=np.array([fold.get(c.split("_")[0], -1) for c in clips]))
    print(f"{group}: {len(clips)} videos, {100 * sure.mean():.0f} % of the seconds with a trusted answer", flush=True)


# ---------------------------------------------------------------- training


def answers_at(z: dict, video: np.ndarray, start: np.ndarray, speed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(pieces, windows): finger-pulse HR of every 10 s window of the pieces as they are played, and whether to trust it."""
    p = start[:, None] + (np.arange(WINDOWS) + WINDOW / 2) * speed[:, None] - WINDOW / 2
    p = np.clip(p, 0, z["ref"].shape[1] - 1.001)
    i, v = p.astype(int), video[:, None]
    hr = ((1 - p + i) * z["ref"][v, i] + (p - i) * z["ref"][v, i + 1]) * speed[:, None]
    return hr, z["sure"][v, i] & z["sure"][v, i + 1]


def pieces_of(z: dict, videos: np.ndarray, speeds: tuple[float, ...]) -> dict[str, np.ndarray]:
    """All 30 s training pieces, one per second and speed, that have a face, trusted answers and a rate in range."""
    v, a, s = [], [], []
    for speed in speeds:
        for i in videos:
            k = np.arange(int((z["size"][i] - 1) / RAW - SECONDS * speed) + 1)
            v.append(np.full(k.size, i))
            a.append(k)
            s.append(np.full(k.size, speed))
    v, a, s = np.concatenate(v), np.concatenate(a).astype(float), np.concatenate(s)
    hr, ok = answers_at(z, v, a, s)
    seen = np.pad(np.cumsum(z["seen"], 1), ((0, 0), (1, 0)))
    b = np.minimum(np.rint((a + SECONDS * s) * RAW).astype(int), z["size"][v])
    k = np.rint(a * RAW).astype(int)
    rate = np.nanmedian(np.where(ok, hr, np.nan)[ok.any(1)], 1)
    full = np.full(v.size, np.nan)
    full[ok.any(1)] = rate
    use = (ok.mean(1) >= MIN_SURE) & ((seen[v, b] - seen[v, k]) / (b - k) >= MIN_SEEN) & (full >= GRID[0]) & (full <= GRID[-1])
    return {"video": v[use], "start": a[use], "speed": s[use], "hr": full[use]}


def chances(person: np.ndarray, d: dict[str, np.ndarray]) -> np.ndarray:
    """Half real recordings (below 90 and 90 or more equally often), half copies (seven ranges equally often)."""
    p = np.zeros(d["hr"].size)
    for copies, edges in ((False, (90,)), (True, COPY_RANGES)):
        k = np.flatnonzero((d["speed"] != 1) == copies)
        if k.size:
            p[k] = mm.shares(person[d["video"][k]], d["hr"][k], edges) / 2
    return p / p.sum()


def other_people(person: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """For every video, a video of another person, each used once."""
    while True:
        order = rng.permutation(person.size)
        if (person[order] != person).all():
            return order


MIX = 10  # frequency steps of 2 bpm: how far apart frequencies are mixed to destroy a rhythm


def without_pulse(x, phase, rng):
    """(pieces, columns, T): the same recordings without a steady beat. ``rng``: torch generator of the processor.

    The finger's rhythm is taken out of the patches; then frequencies up to 20 bpm apart are mixed at random, in the same
    way in all patches and in the movement. So the noise keeps its size, colours and place on the face.
    """
    import torch

    x, phase = x.cpu(), phase.cpu()
    k, u = 3 * PATCHES, torch.linspace(-0.5, 0.5, T)
    gone = swap_pulse(PatchNet.changes(x)[0], phase, phase, torch.zeros(len(x)))
    y = torch.cat([around(x)[:, :k] * (1 + gone / 100), x[:, k:]], 1)
    m = y.mean(-1, keepdim=True)
    r = y - m
    f = torch.fft.rfft(r - (r * u).mean(-1, keepdim=True) / (u**2).mean() * u)
    n = f.shape[-1]
    size = torch.arange(n).clamp(min=1).float()  # slow changes are much larger; even out before mixing
    f, out = torch.nn.functional.pad(f * size, (MIX, MIX)), torch.zeros_like(f)
    for j in range(2 * MIX + 1):
        out = out + torch.randn(len(x), 1, n, dtype=torch.cfloat, generator=rng) * f[:, :, j : j + n]
    return m + torch.fft.irfft(out / (2 * MIX + 1) ** 0.5 / size, n=T)


def camera_noise(x, rng):
    """(pieces, columns, T): a still picture, only the noise of the camera (up to 0.5 percent)."""
    import torch

    x = x.cpu()
    m, k = x.mean(-1, keepdim=True), 3 * PATCHES + 9
    level = torch.exp(torch.rand(len(x), 1, 1, generator=rng) * np.log(25) + np.log(2e-4))
    noise = torch.randn(x.shape, generator=rng)
    return torch.cat([m[:, :k] * (1 + level * noise[:, :k]), m[:, k:] + 0.01 * noise[:, k:]], 1)


def loss_of(w, scores, hr, ok, phase, wave: float, empty: int = 0):
    """Cross-entropy to the Gaussian answers, and how badly the first pulse signal follows the finger rhythm (any delay).

    The first ``empty`` pieces have no pulse: there every rate should get the same score.
    """
    import torch

    if empty:
        loss, ce, follow = loss_of(w[empty:], scores[empty:], hr[empty:], ok[empty:], phase[empty:], wave)
        return loss + empty / len(w) * -torch.log_softmax(scores[:empty], -1).mean(), ce, follow

    grid = torch.tensor(GRID, dtype=torch.float32, device=w.device)
    y = torch.softmax(-0.5 * ((grid - hr[..., None]) / mm.WIDTH) ** 2, -1)
    ce = (-(y * torch.log_softmax(scores, -1)).sum(-1) * ok).sum() / ok.sum().clamp_min(1)
    u = w[:, 0] - w[:, 0].mean(1, keepdim=True)
    c, s = (u * torch.cos(phase)).sum(1), (u * torch.sin(phase)).sum(1)
    follow = torch.sqrt(c**2 + s**2 + 1e-9) / (u.norm(dim=1) * (T / 2) ** 0.5 + 1e-6)
    return ce + wave * (1 - follow).mean(), ce, follow.mean()


def new_rhythm(phase, hr):
    """Phase of an artificial pulse with mean rate ``hr`` and the small changes of another recording, and its window rates."""
    import torch

    other = phase.roll(1, 0)
    mean = (other[:, -1] - other[:, 0]) * 60 * FS / (2 * torch.pi * (T - 1))
    new = (other - other[:, :1]) * (hr / mean)[:, None] + 2 * torch.pi * torch.rand(len(hr), 1, device=hr.device)
    n, first = WINDOW * FS - 1, torch.arange(WINDOWS, device=hr.device) * FS
    return new, (new[:, first + n] - new[:, first]) * 60 * FS / (2 * torch.pi * n)


class Videos:
    """Even samples of one or more people groups on the graphics chip, and everything needed to draw pieces from them."""

    def __init__(self, groups: str | tuple[str, ...], device: str):
        import torch

        groups = (groups,) if isinstance(groups, str) else groups
        z = [dict(np.load(OUT / f"{g}.npz")) for g in groups]
        x = [np.load(OUT / f"{g}_x.npy", mmap_mode="r") for g in groups]
        long = {"seen": max(v.shape[1] for v in x), "ref": max(v["ref"].shape[1] for v in z)}
        long["sure"] = long["ref"]
        self.z = {k: np.concatenate([np.pad(v[k], ((0, 0), (0, long[k] - v[k].shape[1])), constant_values=np.nan if k == "ref" else False)
                                     if k in long else v[k] for v in z]) for k in z[0]}
        self.x, n = torch.zeros((len(self.z["size"]), long["seen"], COLUMNS + 1), device=device), 0
        for v in x:
            self.x[n : n + len(v), : v.shape[1]] = torch.from_numpy(np.array(v)).to(device)
            n += len(v)
        self.size, self.device = torch.from_numpy(self.z["size"]).to(device), device

    def cut(self, video: np.ndarray, start: np.ndarray, speed: np.ndarray):
        import torch

        y = cut(self.x, self.size, torch.from_numpy(video).to(self.device), *(torch.tensor(v, dtype=torch.float32, device=self.device) for v in (start, speed)))
        return y[:, :COLUMNS], y[:, COLUMNS]


def fit(d: Videos, videos: np.ndarray, s: Setting, seed: int, wrong: bool = False):
    """Train one network on ``videos`` (row numbers); returns it and the mean of the last losses."""
    import torch

    z, rng = d.z, np.random.default_rng(seed)
    source = np.arange(len(z["person"]))  # the video whose finger pulse is the answer
    if wrong:
        source[videos] = videos[other_people(z["person"][videos], np.random.default_rng(mm.SEED))]
        z = z | {"ref": z["ref"][source], "sure": z["sure"][source]}
    first = int(s.steps * s.before)
    plan = []  # steps on artificial pulses use real recordings only; then real recordings and copies
    for steps, speeds in ((first, (1.0,)), (s.steps - first, (1.0, *SPEEDS))):
        if steps:
            p = pieces_of(z, videos, speeds)
            i = rng.choice(p["hr"].size, size=(steps, s.batch), p=chances(z["person"], p))
            last = (z["size"][p["video"][i]] - 1) / RAW - SECONDS * p["speed"][i]
            plan.append((p["video"][i], np.minimum(p["start"][i] + rng.random(i.shape), last), p["speed"][i]))
    torch.manual_seed(seed)
    net = PatchNet(drop=s.drop).to(d.device).train()
    opt = torch.optim.AdamW(net.parameters(), lr=s.rate, weight_decay=s.decay)
    warm, noise = 200, torch.Generator().manual_seed(seed)
    step, seen = 0, []
    for part, (v, a, q) in enumerate(plan):
        artificial, n = bool(first) and part == 0, len(v)
        for k in range(n):
            for g in opt.param_groups:
                g["lr"] = s.rate * min(1, (k + 1) / warm) * 0.5 * (1 + np.cos(np.pi * k / n))
            x, phase = d.cut(v[k], a[k], q[k])
            swap = None
            if artificial:
                hr = torch.tensor(rng.uniform(*NEW_HR, s.batch), dtype=torch.float32, device=d.device)
                size = torch.tensor(np.exp(rng.uniform(*np.log(NEW_SIZE), s.batch)), dtype=torch.float32, device=d.device)
                new, hr = new_rhythm(phase, hr)
                swap, phase, ok = (phase, new, size), new, torch.ones_like(hr)
            else:
                if wrong:
                    phase = d.cut(source[v[k]], a[k], q[k])[1]
                hr, ok = answers_at(z, v[k], a[k], q[k])
                hr = torch.tensor(np.where(ok, hr, 100), dtype=torch.float32, device=d.device)
                ok = torch.tensor(ok, dtype=torch.float32, device=d.device)
            if s.empty:
                still = without_pulse(x[1 : s.empty], phase[1 : s.empty], noise), camera_noise(x[:1], noise)
                x = torch.cat([still[1].to(d.device), still[0].to(d.device), x[s.empty :]])
            loss, ce, follow = loss_of(*net(x, swap), hr, ok, phase, s.wave, s.empty)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            step += 1
            if n - k <= 200:
                seen.append(torch.stack([ce.detach(), follow.detach()]))
    return net.eval(), torch.stack(seen[-200:]).mean(0).tolist()


# ---------------------------------------------------------------- scoring


def posterior(net, d: Videos, video: np.ndarray, start: np.ndarray, speed: float) -> np.ndarray:
    """(pieces, windows, rates): share of every heart rate."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(video), 64):
            x = d.cut(video[i : i + 64], start[i : i + 64], np.full(len(video[i : i + 64]), speed))[0]
            out.append(torch.softmax(net(x)[1], -1).cpu().numpy().astype(float))
    return np.concatenate(out)


def read(t: np.ndarray, p: np.ndarray) -> tuple[float, float]:
    """(final HR, how sure) with the tracking and median of F1+."""
    hr = track_hr(t, p)
    return hr, float(p[:, np.abs(GRID - hr) <= mm.NEAR_HR].sum(1).mean())


def nothing(net, d: Videos, rows: list[dict]) -> dict[tuple, dict[str, float]]:
    """How sure the network is on 30 s pieces whose pulse was destroyed, and on camera noise; always the same pieces."""
    import torch

    row, t, out = {tuple(c.split("_")[::2]): i for i, c in enumerate(d.z["clips"])}, np.arange(float(WINDOWS)), {}
    part, rng = [r for r in rows if r["kind"] == "30s"], torch.Generator().manual_seed(mm.SEED)
    for i in range(0, len(part), 64):
        b = part[i : i + 64]
        x, phase = d.cut(np.array([row[r["pid"], r["step"]] for r in b]), np.array([r["start"] for r in b]), np.ones(len(b)))
        for name, y in (("no_beat", without_pulse(x, phase, rng)), ("camera", camera_noise(x, rng))):
            with torch.no_grad():
                p = torch.softmax(net(y.to(d.device))[1], -1).cpu().numpy().astype(float)
            for r, q in zip(b, p):
                out.setdefault(mm.key(r), {})[name] = read(t, q)[1]
    return out


def whole(net, d: Videos, video: int) -> tuple[float, float]:
    """Result for a whole video: pieces of 30 s every 10 s, the average score of every second, then tracking."""
    a = np.arange(0, max((d.z["size"][video] - 1) / RAW - SECONDS, 0) + 1e-6, 10)
    p, when = posterior(net, d, np.full(a.size, video), a, 1.0), (a[:, None] + np.arange(WINDOWS)).astype(int)
    seconds = np.unique(when)
    return read(seconds.astype(float), np.array([p[when == k].mean(0) for k in seconds]))


def score(net, d: Videos, rows: list[dict]) -> dict[tuple, tuple[float, float]]:
    """Result of the network for 30 s pieces (``30s``), pieces played faster (``fast``) and whole videos (``whole``)."""
    row = {tuple(c.split("_")[::2]): i for i, c in enumerate(d.z["clips"])}
    at, t, out = lambda r: row[r["pid"], r["step"]], np.arange(float(WINDOWS)), {}
    for kind, speed in (("30s", 1.0), ("fast", mm.TEST_SPEED)):
        part = [r for r in rows if r["kind"] == kind]
        if part:
            p = posterior(net, d, np.array([at(r) for r in part]), np.array([r["start"] for r in part]), speed)
            out |= {mm.key(r): read(t, q) for r, q in zip(part, p)}
    return out | {mm.key(r): whole(net, d, at(r)) for r in rows if r["kind"] == "whole"}


def error(rows: list[dict], cols: list[str]) -> np.ndarray:
    """Absolute error of every row, averaged over the runs in ``cols``."""
    return np.mean([[abs(r[c] - r["ref"]) for r in rows] for c in cols], axis=0)


def gap(rows: list[dict], a: list[str], b: list[str], what: str = "mae", n: int = 4000) -> dict:
    """Mean error (``mae``) or share wrong by more than 10 bpm (``wrong10``) of a and b, and a - b with its 95 % interval by person."""
    rows = [r for r in rows if np.isfinite([r["ref"], *(r[c] for c in (*a, *b))]).all()]
    if what == "mae":
        x, y = error(rows, a), error(rows, b)
    else:
        x, y = (100 * np.mean([[abs(r[c] - r["ref"]) > 10 for r in rows] for c in k], axis=0) for k in (a, b))
    _, who = np.unique([r["pid"] for r in rows], return_inverse=True)
    total, count = np.bincount(who, x - y), np.bincount(who)
    i = np.random.default_rng(mm.SEED).integers(0, count.size, (n, count.size))
    ci = np.percentile(total[i].sum(1) / count[i].sum(1), [2.5, 97.5])
    return {"n": len(rows), "people": int(count.size), "a": float(x.mean()), "b": float(y.mean()), "diff": [float((x - y).mean()), *map(float, ci)]}


def both(rows: list[dict], cols: list[str]) -> float:
    """Mean of the errors below 90 and at 90 or more."""
    rows = [r for r in rows if np.isfinite([r["ref"], *(r[c] for c in cols)]).all()]
    e, high = error(rows, cols), np.array([r["ref"] >= 90 for r in rows])
    return float((e[~high].mean() + e[high].mean()) / 2)


def table(rows: list[dict], a: list[str], b: list[str]) -> dict:
    parts = {"pieces": [r for r in rows if r["kind"] == "30s"], "whole": [r for r in rows if r["kind"] == "whole"]}
    parts |= {"below90": [r for r in parts["pieces"] if r["ref"] < 90], "90up": [r for r in parts["pieces"] if r["ref"] >= 90],
              "105up": [r for r in parts["pieces"] if r["ref"] >= 105], "fast": [r for r in rows if r["kind"] == "fast"]}
    return {k: {m: gap(v, a, b, m) for m in ("mae", "wrong10")} | {"without_result": sum(not np.isfinite([r[c] for c in a]).all() for r in v)}
            for k, v in parts.items() if v}


def lost(rows: list[dict], cols: list[str]) -> dict[str, dict]:
    """Safety test: per speed and heart-rate range, the share (%) of the pieces F1+ read right that the network reads wrong."""
    edge = ["below 75", "75-90", "90-105", "105-120", "120-140", "140 or more"]
    out = {}
    for kind, label in (("30s", "real"), ("fast", "sped-up")):
        for k, name in enumerate(edge):
            d = [r for r in rows if r["kind"] == kind and r.get("sure_ref", True) and np.isfinite([r["ref"], r["F1+"]]).all() and np.digitize(r["ref"], mm.RANGES) == k]
            right = [r for r in d if abs(r["F1+"] - r["ref"]) <= mm.RIGHT]
            if len(right) >= mm.MIN_RIGHT:
                wrong = [[not abs(r[c] - r["ref"]) <= mm.RIGHT for r in right] for c in cols]
                out[f"{label} {name}"] = {"pieces": len(d), "F1+_right": len(right), "lost_pct": 100 * float(np.mean(wrong)),
                                          "mae": [float(np.nanmean(error(d, cols))), float(error(d, ["F1+"]).mean())]}
    return out


def start_rows(group: str, pool: ProcessPoolExecutor | None = None) -> list[dict]:
    """Every 30 s piece, sped-up piece and whole video with its reference and the result of F1+."""
    z = np.load(OUT / f"{group}.npz")
    if group == "pilot":
        rows = mw.dev_rows("30s") + mw.dev_rows("whole")
    else:
        rows = [r for part in pool.map(mm.f1_job, names(group), chunksize=4) for r in part]
    row = {tuple(c.split("_")[::2]): i for i, c in enumerate(z["clips"])}
    for r in rows:  # the safety test uses real pieces only if most of their finger pulse can be trusted, as in D111
        k = int(r["start"])
        r["sure_ref"] = r["kind"] == "whole" or bool(z["sure"][row[r["pid"], r["step"]]][k : k + WINDOWS].mean() >= MIN_SURE)
    return rows + json.loads((OUT / f"{group}_fast.json").read_text())


# ---------------------------------------------------------------- stages


def try_job(a: tuple[str, Setting, int]) -> dict:
    """One trial: trained on all 150 training people, judged on the 20 pilot people."""
    import torch

    name, s, seed = a
    t0 = time.time()
    d = Videos("train", "mps")
    net, last = fit(d, np.arange(len(d.z["person"])), s, seed)
    got, rows = score(net, Videos("pilot", "mps"), start_rows("pilot")), start_rows("pilot")
    for r in rows:
        r["net"], r["sure"] = got[mm.key(r)]
    (OUT / f"try_{name}_{seed}.json").write_text(json.dumps(rows))
    torch.save(net.cpu().state_dict(), OUT / f"try_{name}_{seed}.pt")
    pieces = [r for r in rows if r["kind"] == "30s"]
    return {"name": name, "seed": seed, "setting": asdict(s), "minutes": round((time.time() - t0) / 60, 1), "loss": last, "both": [both(pieces, ["net"]), both(pieces, ["F1+"])],
            "table": table(rows, ["net"], ["F1+"]), "lost": {k: v["lost_pct"] for k, v in lost(rows, ["net"]).items()}}


def cv_job(a: tuple[str, int, int, str, dict]) -> str:
    """One network of the five-group test; ``how``: all people, half of them, or wrong answers."""
    import torch

    version, fold, seed, how, setting = a
    file = OUT / f"cv/{version}_{how}_{fold}_{seed}.json"
    if file.exists():
        return f"{file.stem}: done before"
    t0, d = time.time(), Videos("train", "mps")
    use = d.z["fold"] != fold if how != "half" else np.isin(d.z["fold"], [(fold + 1) % mm.FOLDS, (fold + 2) % mm.FOLDS])
    s = Setting(**setting)
    net, last = fit(d, np.flatnonzero(use), s if version == "artificial" else replace(s, before=0.0), seed, wrong=how == "wrong")
    held = {str(p) for p in d.z["person"][d.z["fold"] == fold]}
    got = score(net, d, [r for r in json.loads((OUT / "rows.json").read_text()) if r["pid"] in held])
    torch.save(net.cpu().state_dict(), file.with_suffix(".pt"))
    file.write_text(json.dumps({"loss": last, "got": [[*k, *v] for k, v in got.items()]}))
    return f"{file.stem}: {(time.time() - t0) / 60:.1f} min, last loss {last[0]:.3f}, follows the finger rhythm {last[1]:.2f}"


def empty_job(a: tuple[int, int, dict]) -> str:
    """Version (real), also trained on pieces without a pulse; and how sure it and the network of ``cv`` are on such pieces."""
    import torch

    fold, seed, setting = a
    file = OUT / f"cv/real_empty_{fold}_{seed}.json"
    if file.exists():
        return f"{file.stem}: done before"
    t0, d = time.time(), Videos("train", "mps")
    net, last = fit(d, np.flatnonzero(d.z["fold"] != fold), Setting(**setting), seed)
    held = {str(p) for p in d.z["person"][d.z["fold"] == fold]}
    rows, old = [r for r in json.loads((OUT / "rows.json").read_text()) if r["pid"] in held], PatchNet()
    old.load_state_dict(torch.load(OUT / f"cv/real_all_{fold}_{seed}.pt"))
    got, (new_sure, old_sure) = score(net, d, rows), (nothing(n.to("mps").eval(), d, rows) for n in (net, old))
    torch.save(net.cpu().state_dict(), file.with_suffix(".pt"))
    file.write_text(json.dumps({"loss": last, "got": [[*k, *v] for k, v in got.items()], "nothing": [[*k, v, old_sure[k]] for k, v in new_sure.items()]}))
    return f"{file.stem}: {(time.time() - t0) / 60:.1f} min, last loss {last[0]:.3f}, follows the finger rhythm {last[1]:.2f}"


def empty_report(hide: float = 3.0) -> dict:
    """D114: real pieces with and without that training, and what each would show of pieces without a pulse if it hides ``hide`` % of the real ones."""
    (a, ca), (b, cb) = collect("real", "empty", mm.SEEDS), collect("real", "all", mm.SEEDS)
    rows = [x | {c: y[c] for c in (*cb, *(f"{c}|sure" for c in cb))} for x, y in zip(a, b)]
    pieces, out = [r for r in rows if r["kind"] == "30s" and np.isfinite(r["ref"])], {}
    for how, cols, place in (("with", ca, 0), ("without", cb, 1)):
        runs = []
        for seed, c in zip(mm.SEEDS, cols):
            still = [v[4 + place] for f in range(mm.FOLDS) for v in json.loads((OUT / f"cv/real_empty_{f}_{seed}.json").read_text())["nothing"]]
            sure, e = np.array([r[f"{c}|sure"] for r in pieces]), np.array([abs(r[c] - r["ref"]) for r in pieces])
            limit = float(np.percentile(sure, hide))
            runs.append({"limit": limit, "wrong10": [100 * float((e > 10).mean()), 100 * float((e[sure >= limit] > 10).mean())]}
                        | {k: 100 * float(np.mean([v[k] >= limit for v in still])) for k in ("no_beat", "camera")})
        out[how] = {"runs": runs, "both": both(pieces, cols), "safety": lost(rows, cols)}
    out["with - without"] = table(rows, ca, cb)
    (OUT / "empty.json").write_text(json.dumps(out, indent=1))
    return out


def collect(version: str, how: str, seeds: tuple[int, ...]) -> tuple[list[dict], list[str]]:
    rows = {mm.key(r): dict(r) for r in json.loads((OUT / "rows.json").read_text())}
    for seed in seeds:
        for fold in range(mm.FOLDS):
            for *k, hr, sure in json.loads((OUT / f"cv/{version}_{how}_{fold}_{seed}.json").read_text())["got"]:
                rows[tuple(k)] |= {f"{how}|{seed}": hr, f"{how}|{seed}|sure": sure}
    return list(rows.values()), [f"{how}|{s}" for s in seeds]


def choose() -> tuple[str | None, dict]:
    out = {}
    for v in VERSIONS:
        rows, cols = collect(v, "all", mm.SEEDS)
        pieces = [r for r in rows if r["kind"] == "30s"]
        safe = lost(rows, cols)
        out[v] = {"both": both(pieces, cols), "per_run": [both(pieces, [c]) for c in cols], "F1+": both(pieces, ["F1+"]), "safety": safe,
                  "passed": all(x["lost_pct"] <= mm.MAX_LOST for x in safe.values())} | table(rows, cols, ["F1+"])
    ok = [v for v in VERSIONS if out[v]["passed"]]
    return min(ok, key=lambda v: out[v]["both"]) if ok else None, out


def report() -> dict:
    best, out = choose()
    out = {"chosen": best, **out}
    for how, version in (("wrong", "real"), ("half", best or min(VERSIONS, key=lambda v: out[v]["both"]))):
        if (OUT / f"cv/{version}_{how}_0_0.json").exists():
            seeds = tuple(s for s in mm.SEEDS if (OUT / f"cv/{version}_{how}_4_{s}.json").exists())
            (a, ca), (b, cb) = collect(version, "all", seeds), collect(version, how, seeds)
            rows = [x | {c: y[c] for c in cb} for x, y in zip(a, b)]
            out[f"{version}: all - {how}"] = {"runs": len(seeds), "both": [both([r for r in rows if r["kind"] == "30s"], c) for c in (ca, cb)]} | table(rows, ca, cb)
    (OUT / "report.json").write_text(json.dumps(out, indent=1))
    return out


def final_job(a: tuple[str, int, dict]) -> str:
    """One of the networks trained on everybody except the fresh and the final test people."""
    import torch

    version, seed, setting = a
    file = OUT / f"final_{version}_{seed}.pt"
    if file.exists():
        return f"{file.stem}: done before"
    t0, d, s = time.time(), Videos(LEARN, "mps"), Setting(**setting)
    net, last = fit(d, np.arange(len(d.z["person"])), s if version == "artificial" else replace(s, before=0.0), seed)
    torch.save(net.cpu().state_dict(), file)
    return f"{file.stem}: {len(np.unique(d.z['person']))} people, {(time.time() - t0) / 60:.1f} min, last loss {last[0]:.3f}"


def f1_check_job(clip: str) -> dict[tuple, bool]:
    """Does the checker of F1+ (D112) show the F1+ result of these pieces?"""
    z, c, out = np.load(mw.OUT / f"{clip}.npz"), Checker(), {}
    for i, r in enumerate(json.loads(str(z["rows"]))):
        hr = mw.hr_of(z[f"{i}|t"], z[f"{i}|s"], (mw.NOW,))[mw.col(mw.NOW)]
        out[mm.key(r)] = bool(np.isfinite(hr) and c(z[f"{i}|t"], z[f"{i}|s"], hr).ok)
    return out


def shown(rows: list[dict], hr: str, ok: str) -> dict[str, float]:
    """What a check does to the 30 s pieces: hidden share, share wrong by more than 10 bpm and error before and after."""
    d = [r for r in rows if r["kind"] == "30s" and np.isfinite([r[hr], r["ref"]]).all()]
    e, k = np.array([abs(r[hr] - r["ref"]) for r in d]), np.array([bool(r[ok]) for r in d])
    return {"pieces": len(d), "hidden_pct": 100 * float((~k).mean()), "wrong10_pct": [100 * float((e > 10).mean()), 100 * float((e[k] > 10).mean())],
            "mae": [float(e.mean()), float(e[k].mean())], "good_hidden_pct": 100 * float((~k & (e <= 5)).sum() / (e <= 5).sum())}


def check(version: str, limit: float, pool: ProcessPoolExecutor) -> dict:
    """The one-time test of step 2 (D114): 50 fresh people and the 19 UBFC clips. ``limit``: of the network's own check."""
    import torch

    if (OUT / "check.json").exists():
        raise SystemExit("the check on the fresh people was already made once (D114)")
    rows, ubfc = start_rows("fresh", pool), mw.dev_rows("ubfc")
    d, u = Videos("fresh", "mps"), Videos("ubfc", "mps")
    place, cols = {c: i for i, c in enumerate(u.z["clips"])}, [f"net|{s}" for s in mm.SEEDS]
    for seed, c in zip(mm.SEEDS, cols):
        net = PatchNet()
        net.load_state_dict(torch.load(OUT / f"final_{version}_{seed}.pt"))
        net = net.to("mps").eval()
        got = score(net, d, rows)
        if seed == mm.SEEDS[0]:
            still = list(nothing(net, d, rows).values())
        for r in rows:
            r[c], r[f"{c}|sure"] = got[mm.key(r)]
        for r in ubfc:
            r[c], r[f"{c}|sure"] = whole(net, u, place[r["clip"]])
    f1_ok = {k: v for part in pool.map(f1_check_job, names("fresh")) for k, v in part.items()}
    for r in rows + ubfc:
        r["three"] = float(np.median([r[c] for c in cols]))
        r["shown"], r["F1+ shown"] = r[f"{cols[0]}|sure"] >= limit, f1_ok.get(mm.key(r)) if r["kind"] != "ubfc" else None
    (OUT / "check_rows.json").write_text(json.dumps({"fresh": rows, "ubfc": ubfc}))
    out = {name: table(rows, k, ["F1+"]) | {"ubfc": gap(ubfc, k, ["F1+"]), "safety": lost(rows, k)}
           for name, k in (("method", cols[:1]), ("mean of the runs", cols), ("three together", ["three"]))}
    m = out["method"]
    rule = {"clearly_better_overall": m["pieces"]["mae"]["diff"][2] < 0, "below_90_not_worse": m["below90"]["mae"]["diff"][0] <= mw.LIMIT,
            "105_or_more_not_worse": m["105up"]["mae"]["diff"][0] <= mw.LIMIT, "ubfc_not_worse": m["ubfc"]["diff"][0] <= mw.LIMIT,
            "safety": all(x["lost_pct"] <= mm.MAX_LOST for x in m["safety"].values())}
    return {"version": version, "rule": rule, "keep": all(rule.values()), "limit": limit, "own check": shown(rows, cols[0], "shown"),
            "F1+ with its checker": shown(rows, "F1+", "F1+ shown"), "ubfc_hidden": sum(not r["shown"] for r in ubfc),
            "runs_mae": [gap([r for r in rows if r["kind"] == "30s"], [c], ["F1+"])["a"] for c in cols],
            "without_a_pulse_shown_pct": {k: 100 * float(np.mean([v[k] >= limit for v in still])) for k in ("no_beat", "camera")}} | out


def export() -> None:
    """The kept network (run 0) with the limit of its own check as one NumPy file for the app (D115)."""
    import hashlib

    import torch

    done = json.loads((OUT / "check.json").read_text())
    if not done["keep"]:
        raise SystemExit("the network did not pass its test (D114)")
    w = torch.load(OUT / f"final_{done['version']}_{mm.SEEDS[0]}.pt")
    FILE.parent.mkdir(parents=True, exist_ok=True)
    np.savez(FILE, min_sure=np.float64(done["limit"]), **{k: v.numpy() for k, v in w.items()})
    print("saved", FILE, FILE.stat().st_size, "bytes, SHA-256", hashlib.sha256(FILE.read_bytes()).hexdigest())


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("data", "try", "cv", "more", "empty", "report", "final", "check", "export"))
    ap.add_argument("name", nargs="*", help="try: name of the trial; data: people groups")
    ap.add_argument("--set", nargs="*", default=[], help="settings, e.g. steps=3000 rate=1e-3")
    ap.add_argument("--workers", type=int, default=2, help="networks trained at the same time (data: processes)")
    a = ap.parse_args(argv)
    (OUT / "cv").mkdir(parents=True, exist_ok=True)
    given = {k: type(getattr(Setting(), k))(float(v)) for k, v in (x.split("=") for x in a.set)}
    if a.stage == "export":
        export()
        return 0
    if a.stage == "report":
        print(json.dumps(report(), indent=1))
        return 0
    with ProcessPoolExecutor(a.workers, mp_context=get_context("spawn")) as pool:
        if a.stage == "data":
            for g in a.name or ("train", "pilot"):
                prepare(pool, g)
                if g == "train":
                    (OUT / "rows.json").write_text(json.dumps(start_rows("train", pool)))
        elif a.stage == "try":
            r = pool.submit(try_job, (*a.name, Setting(**given), 0)).result()
            with (OUT / "tries.jsonl").open("a") as fh:
                print(json.dumps(r), file=fh)
            print(json.dumps(r))
        elif a.stage == "empty":
            fixed = json.loads((OUT / "setting.json").read_text()) | {"before": 0.0, "empty": 4}
            for line in pool.map(empty_job, [(f, s, fixed) for s in mm.SEEDS for f in range(mm.FOLDS)]):
                print(line, flush=True)
            empty_report()
        elif a.stage == "check":
            fixed = json.loads((OUT / "setting_final.json").read_text())
            limit = json.loads((OUT / "empty.json").read_text())["with" if fixed["empty"] else "without"]["runs"][0]["limit"]
            out = check(json.loads((OUT / "report.json").read_text())["chosen"], limit, pool)
            (OUT / "check.json").write_text(json.dumps(out, indent=1))
            print("saved", OUT / "check.json")
        elif a.stage == "final":
            fixed, best = json.loads((OUT / "setting_final.json").read_text()), json.loads((OUT / "report.json").read_text())["chosen"]
            for line in pool.map(final_job, [(best, s, fixed) for s in mm.SEEDS]):
                print(line, flush=True)
        else:
            fixed = json.loads((OUT / "setting.json").read_text())
            if a.stage == "cv":
                jobs = [(v, f, s, "all", fixed) for s in mm.SEEDS for f in range(mm.FOLDS) for v in VERSIONS]
            else:
                best = choose()[0]
                jobs = [("real", f, 0, "wrong", fixed) for f in range(mm.FOLDS)]
                jobs += [(best, f, s, "half", fixed) for s in mm.SEEDS for f in range(mm.FOLDS)] if best else []
            for line in pool.map(cv_job, jobs):
                print(line, flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
