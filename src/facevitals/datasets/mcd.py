"""MCD-rPPG (public, CC BY 4.0): fixed people groups for training, validation and the final test, and their download.

    python -m facevitals.datasets.mcd split                   # made once; refuses to overwrite (D105)
    python -m facevitals.datasets.mcd more                    # made once: two more groups from the people left over (D114)
    python -m facevitals.datasets.mcd download --workers 4    # continues where it stopped; every file is checked

Groups: ``datasets/splits/mcd_v1.csv`` and ``mcd_v2.csv`` (ID numbers only). Front videos for everyone, phone videos for
the test group.
The finger pulse is for training and scoring only, never an input of the heart-rate method.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import socket
import sys
import threading
import time
import urllib.error
import urllib.request
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path("datasets/raw/MCD_rPPG")
SPLIT = Path("datasets/splits/mcd_v1.csv")
REVISION = "bf59b3cd1414c2a510d83c3125f16bb87d469ebb"  # dataset version on Hugging Face
URL = f"https://huggingface.co/datasets/kyegorov/mcd_rppg/resolve/{REVISION}/"
SIZES = {"train": 150, "val": 50, "test": 50}
MORE = Path("datasets/splits/mcd_v2.csv")
MORE_SIZES = {"fresh": 50, "extra": 45}  # new validation people with the usual mix; training people with the highest heart rates
SEED = 2027
FRONT, PHONE = "FullHDwebcam", "IriunWebcam"


def stratum(rest: float, after: float) -> str:
    """Heart-rate mix, from the dataset's own device readings: at rest and after exercise."""
    return ("rest90+" if rest >= 90 else "rest<90") + ("|after<90" if after < 90 else "|after90-110" if after < 110 else "|after110+")


def make_split(people: dict[str, str], sizes: dict[str, int], seed: int) -> dict[str, str]:
    """Random groups with the same mix of strata: sort each stratum at random, then deal people out evenly."""
    rng, by = random.Random(seed), defaultdict(list)
    for p in sorted(people):
        by[people[p]].append(p)
    place = []
    for s in sorted(by):
        rng.shuffle(by[s])
        shift = rng.random()
        place += [((i + shift) / len(by[s]), s, p) for i, p in enumerate(by[s])]
    order = [p for _, _, p in sorted(place)]
    step = len(order) / sum(sizes.values())
    chosen = [order[int(i * step)] for i in range(sum(sizes.values()))] if step >= 1 else order
    # consecutive places have a balanced mix, so give out each run of places in the wanted proportions
    want = [g for g, n in sizes.items() for _ in range(n)]
    unit = min(sizes.values())
    block = [g for g, n in sizes.items() for _ in range(n // unit)]
    if len(block) * unit != len(want):
        raise ValueError("group sizes must be multiples of the smallest")
    out = {}
    for k in range(unit):
        rng.shuffle(block)
        out |= dict(zip(chosen[k * len(block):(k + 1) * len(block)], block, strict=True))
    return out


def readings() -> dict[str, dict[str, float]]:
    """The dataset's own pulse reading of every person at rest (``before``) and after exercise (``after``)."""
    hr: dict[str, dict[str, float]] = defaultdict(dict)
    with (ROOT / "db.csv").open() as fh:
        for r in csv.DictReader(fh):
            hr[r["patient_id"]][r["step"]] = float(r["pulse"])
    return hr


def same_mix(people: dict[str, str], n: int, seed: int) -> list[str]:
    """``n`` people drawn at random, every stratum with its share of all ``people`` (rounded by largest remainder)."""
    by = defaultdict(list)
    for p in sorted(people):
        by[people[p]].append(p)
    want = {s: n * len(v) / len(people) for s, v in by.items()}
    take = {s: int(w) for s, w in want.items()}
    for s in sorted(want, key=lambda s: (take[s] - want[s], s))[: n - sum(take.values())]:
        take[s] += 1
    rng = random.Random(seed)
    return [p for s in sorted(by) for p in rng.sample(by[s], take[s])]


def more_people(hr: dict[str, dict[str, float]], used: set[str]) -> dict[str, str]:
    """From the people in no group: ``fresh`` at random with the same mix of heart rates, then ``extra`` from the highest down."""
    left = {p: h for p, h in hr.items() if p not in used}
    out = dict.fromkeys(same_mix({p: stratum(h["before"], h["after"]) for p, h in left.items()}, MORE_SIZES["fresh"], SEED), "fresh")
    high = sorted((p for p in left if p not in out), key=lambda p: (-max(left[p].values()), p))
    return out | dict.fromkeys(high[: MORE_SIZES["extra"]], "extra")


def save(path: Path, head: dict, groups: dict[str, str]) -> None:
    with path.open("w", newline="") as fh:
        fh.write("# " + json.dumps(head, sort_keys=True) + "\n")
        w = csv.writer(fh)
        w.writerow(["group_id", "subject_ids", "split"])
        w.writerows([f"mcd:{p}", p, groups[p]] for p in sorted(groups))


def more(path: Path = MORE) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists and is locked; a new choice needs a new file name and decision")
    used = set(read_split()) | set(json.loads((ROOT / "pilot20.json").read_text())["patient_ids"])
    save(path, {"dataset": "mcd_rppg", "revision": REVISION, "seed": SEED, "groups_per_split": MORE_SIZES,
                "from": "people in no group of mcd_v1.csv and not in the D94 pilot", "extra": "highest device reading of the two"}, more_people(readings(), used))


def split(path: Path = SPLIT) -> None:
    if path.exists():
        raise SystemExit(f"{path} exists and is locked; a new choice needs a new file name and decision")
    pilot = set(json.loads((ROOT / "pilot20.json").read_text())["patient_ids"])
    st = {p: stratum(h["before"], h["after"]) for p, h in readings().items() if p not in pilot}
    groups = make_split(st, SIZES, SEED)
    count: dict[str, dict[str, int]] = defaultdict(lambda: dict.fromkeys(SIZES, 0))
    for p, g in groups.items():
        count[st[p]][g] += 1
    head = {"dataset": "mcd_rppg", "revision": REVISION, "seed": SEED, "groups_per_split": SIZES,
            "groups_per_stratum_and_split": dict(sorted(count.items())), "pilot": "the 20 D94 people: development only, in no group"}
    save(path, head, groups)


def read_split(path: Path = SPLIT) -> dict[str, str]:
    with path.open() as fh:
        return {r["subject_ids"]: r["split"] for r in csv.DictReader(x for x in fh if not x.startswith("#"))}


def wanted(groups: dict[str, str]) -> list[str]:
    """Files to fetch: validation people first, then training, then test, then the groups of D114; small files before videos."""
    order = sorted(groups, key=lambda p: (("val", "train", "test", "fresh", "extra").index(groups[p]), p))
    small, big = [], []
    for p in order:
        for s in ("before", "after"):
            small += [f"ppg/{p}_{s}.PW", f"ppg_sync/{p}_{FRONT}_{s}.txt", f"meta/{p}_{FRONT}_{s}.txt"]
            big.append(f"video/{p}_{FRONT}_{s}.avi")
    for p in (q for q in order if groups[q] == "test"):
        for s in ("before", "after"):
            small.append(f"meta/{p}_{PHONE}_{s}.txt")
            big.append(f"video/{p}_{PHONE}_{s}.avi")
    return small + big


class _Stay(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None


def use_ipv4() -> None:
    """Some networks announce IPv6 that does not work; Python then waits a long time on every connection."""
    find = socket.getaddrinfo
    socket.getaddrinfo = lambda host, port, family=0, *a, **k: find(host, port, socket.AF_INET, *a, **k)


def remote(name: str) -> tuple[int, str]:
    """(size, checksum) of a file: SHA-256 for large files, git blob SHA-1 for small text files."""
    req = urllib.request.Request(URL + name, method="HEAD")
    try:
        h = urllib.request.build_opener(_Stay).open(req, timeout=30).headers
    except urllib.error.HTTPError as e:
        if e.code not in (301, 302, 307, 308):
            raise
        h = e.headers
    return int(h.get("X-Linked-Size") or h["Content-Length"]), (h.get("X-Linked-Etag") or h["ETag"]).removeprefix("W/").strip('"')


def checksum(path: Path, kind: int) -> str:
    h = hashlib.sha256() if kind == 64 else hashlib.sha1(f"blob {path.stat().st_size}\0".encode(), usedforsecurity=False)
    with path.open("rb") as fh:
        while b := fh.read(1 << 20):
            h.update(b)
    return h.hexdigest()


def fetch(name: str, stop: threading.Event, done: list[int], tries: int = 8) -> str:
    """Download one file to ``name.part``, check it, then give it its real name. Returns '' or the problem."""
    dst = ROOT / name
    if dst.exists():
        return ""
    part, why = dst.with_name(dst.name + ".part"), ""
    for k in range(tries):
        if stop.is_set():
            return "stopped"
        try:
            size, want = remote(name)
            have = part.stat().st_size if part.exists() else 0
            if have > size:
                part.unlink()
                have = 0
            if have < size:
                req = urllib.request.Request(URL + name, headers={"Range": f"bytes={have}-"} if have else {})
                with urllib.request.urlopen(req, timeout=60) as r, part.open("ab" if have and r.status == 206 else "wb") as fh:
                    while (b := r.read(1 << 18)) and not stop.is_set():
                        fh.write(b)
                        done[0] += len(b)
            if part.stat().st_size == size:
                if checksum(part, len(want)) == want:
                    part.rename(dst)
                    return ""
                part.unlink()
                why = "checksum did not match"
        except urllib.error.HTTPError as e:
            why = f"HTTP {e.code}"
            if e.code == 404:
                return why
        except OSError as e:
            why = str(e)
        stop.wait(min(5 * 2**k, 120))
    return why or "incomplete"


def download(workers: int) -> int:
    names = [n for n in wanted(read_split() | (read_split(MORE) if MORE.exists() else {})) if not (ROOT / n).exists()]
    for n in names:
        (ROOT / n).parent.mkdir(parents=True, exist_ok=True)
    print(f"{len(names)} files to fetch", flush=True)
    stop, done, bad, ok, t0, last = threading.Event(), [0], {}, 0, time.time(), 0.0
    with ThreadPoolExecutor(workers) as ex:
        jobs = {ex.submit(fetch, n, stop, done): n for n in names}
        try:
            for j in as_completed(jobs):
                if why := j.result():
                    bad[jobs[j]] = why
                else:
                    ok += 1
                if time.time() - last > 60:
                    last = time.time()
                    print(f"{ok}/{len(names)} files, {done[0] / 1e9:.2f} GB, {done[0] / 1e6 / (last - t0):.1f} MB/s, problems {len(bad)}", flush=True)
        except KeyboardInterrupt:
            stop.set()
            ex.shutdown(cancel_futures=True)
            print("stopped; run the same command to continue")
            return 1
    print(f"finished: {ok} fetched, {len(bad)} problems", *(f"{n}: {w}" for n, w in bad.items()), sep="\n", flush=True)
    return int(bool(bad))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("stage", choices=("split", "more", "download"))
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args(argv)
    if a.stage != "download":
        {"split": split, "more": more}[a.stage]()
        return 0
    use_ipv4()
    return download(a.workers)


if __name__ == "__main__":
    sys.exit(main())
