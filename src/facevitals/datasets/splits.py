"""Subject-disjoint, stratified, frozen train/val/test splits per dataset.

Run once per dataset and version::

    python -m facevitals.datasets.splits --manifest datasets/manifests/manifest.csv \
        --dataset srmc --version v1

Rules:

* The unit is ``group_id``: all clips of a subject, and of IDs that may be the same person,
  share one split.
* Every group gets a split, including groups whose clips are currently excluded, so fixing a
  clip later never reshuffles the split.
* Stratified systematic assignment: groups are ordered by stratum (shuffled inside each stratum
  with a fixed seed) and assigned by a repeating train/val/test pattern, so every stratum gets
  close to the target ratio.
* Split files are frozen: an existing file is never overwritten; changes need a new version.
* The file holds pseudonymous group/subject IDs and split names only (no clinical values or
  per-subject demographics), so it can be shared in Git. Per-stratum counts are aggregated.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

import numpy as np

from facevitals.datasets.records import read_manifest

__all__ = [
    "SPLITS",
    "assign_splits",
    "check_splits",
    "group_rows",
    "read_splits",
    "split_pattern",
    "stratum_of",
    "write_splits",
]

SPLITS = ("train", "val", "test")
DEFAULT_RATIOS = (0.70, 0.15, 0.15)
DEFAULT_SEED = 2027
STRATIFY_BY = {
    "srmc": "part (N/AB), skin tone (group majority), has lighting tasks",
    "aipex": "country",
    "ubfc": "part (DATASET_1 / DATASET_2)",
}


def group_rows(rows: list[dict[str, str]], dataset: str) -> dict[str, list[dict[str, str]]]:
    groups: dict[str, list[dict[str, str]]] = defaultdict(list)
    for row in rows:
        if row["dataset"] == dataset:
            groups[row["group_id"]].append(row)
    return dict(groups)


def stratum_of(dataset: str, rows: list[dict[str, str]]) -> str:
    if dataset == "srmc":
        parts = sorted({"AB" if r["subject_id"].startswith("S_AB") else "N" for r in rows})
        tones = [r["skin_tone"] for r in rows if r["skin_tone"]]
        tone = Counter(tones).most_common(1)[0][0] if tones else "unknown"
        light = "lighting" if any(r["lighting"] for r in rows) else "no_lighting"
        return f"{'+'.join(parts)}|{tone}|{light}"
    if dataset == "aipex":
        return rows[0]["country"] or "unknown"
    if dataset == "ubfc":
        return "DATASET_1" if rows[0]["clip_id"].startswith("D1_") else "DATASET_2"
    return "all"


def split_pattern(ratios: tuple[float, float, float], length: int = 20) -> list[str]:
    """Interleaved pattern with exact per-cycle counts, e.g. 14 train, 3 val, 3 test."""
    if len(ratios) != 3 or any(r < 0 for r in ratios) or not abs(sum(ratios) - 1) < 1e-9:
        raise ValueError(f"ratios must be three non-negative numbers summing to 1, got {ratios}")
    raw = np.array(ratios) * length
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: length - counts.sum()]:
        counts[i] += 1
    pattern, used = [], np.zeros(3)
    for k in range(length):
        deficit = counts * (k + 1) / length - used
        i = int(np.argmax(deficit))
        pattern.append(SPLITS[i])
        used[i] += 1
    return pattern


def assign_splits(
    groups: dict[str, list[dict[str, str]]],
    dataset: str,
    ratios: tuple[float, float, float] = DEFAULT_RATIOS,
    seed: int = DEFAULT_SEED,
) -> tuple[dict[str, str], dict[str, str]]:
    """Return (group_id -> split, group_id -> stratum). Deterministic for a given seed."""
    rng = np.random.default_rng(seed)
    by_stratum: dict[str, list[str]] = defaultdict(list)
    strata = {}
    for gid in sorted(groups):
        strata[gid] = stratum_of(dataset, groups[gid])
        by_stratum[strata[gid]].append(gid)
    order: list[str] = []
    for key in sorted(by_stratum):
        members = by_stratum[key]
        order += [members[i] for i in rng.permutation(len(members))]
    pattern = split_pattern(ratios)
    offset = int(rng.integers(len(pattern)))
    return {gid: pattern[(i + offset) % len(pattern)] for i, gid in enumerate(order)}, strata


def check_splits(rows: list[dict[str, str]], dataset: str, assignment: dict[str, str]) -> list[str]:
    """Problems found (empty list = OK): unassigned groups, subjects in several groups, etc."""
    problems = []
    groups = group_rows(rows, dataset)
    missing = sorted(set(groups) - set(assignment))
    if missing:
        problems.append(f"groups without split: {missing}")
    subject_groups: dict[str, set[str]] = defaultdict(set)
    for gid, members in groups.items():
        for r in members:
            subject_groups[r["subject_id"]].add(gid)
    multi = sorted(s for s, g in subject_groups.items() if len(g) > 1)
    if multi:
        problems.append(f"subjects in more than one group: {multi}")
    bad = sorted(g for g, s in assignment.items() if s not in SPLITS)
    if bad:
        problems.append(f"unknown split names for: {bad}")
    return problems


def write_splits(
    path: Path,
    groups: dict[str, list[dict[str, str]]],
    assignment: dict[str, str],
    strata: dict[str, str],
    meta: dict,
) -> None:
    if path.exists():
        raise FileExistsError(f"{path} exists; split files are frozen. Use a new --version.")
    counts = Counter(assignment.values())
    per_stratum: dict[str, Counter] = defaultdict(Counter)
    for gid, split in assignment.items():
        per_stratum[strata[gid]][split] += 1
    meta = {
        **meta,
        "groups_per_split": {s: counts.get(s, 0) for s in SPLITS},
        "groups_per_stratum_and_split": {
            k: {s: v.get(s, 0) for s in SPLITS} for k, v in sorted(per_stratum.items())
        },
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as fh:
        fh.write("# " + json.dumps(meta, sort_keys=True) + "\n")
        writer = csv.writer(fh)
        writer.writerow(["group_id", "subject_ids", "split"])
        for gid in sorted(assignment):
            subjects = sorted({r["subject_id"] for r in groups[gid]})
            writer.writerow([gid, ";".join(subjects), assignment[gid]])


def read_splits(path: Path) -> tuple[dict, dict[str, str]]:
    """(metadata, group_id -> split)."""
    with path.open(newline="") as fh:
        first = fh.readline()
        if not first.startswith("# "):
            raise ValueError(f"{path} has no metadata line")
        meta = json.loads(first[2:])
        return meta, {row["group_id"]: row["split"] for row in csv.DictReader(fh)}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Create a frozen split file for one dataset.")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--version", required=True, help="e.g. v1")
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/splits"))
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--ratios", type=float, nargs=3, default=DEFAULT_RATIOS)
    args = parser.parse_args(argv)

    rows = read_manifest(args.manifest)
    groups = group_rows(rows, args.dataset)
    if not groups:
        parser.error(f"no rows for dataset {args.dataset!r} in {args.manifest}")
    assignment, strata = assign_splits(groups, args.dataset, tuple(args.ratios), args.seed)
    problems = check_splits(rows, args.dataset, assignment)
    if problems:
        print("\n".join(problems), file=sys.stderr)
        return 1

    report_path = args.manifest.with_name(args.manifest.name + ".report.json")
    rules_version = ""
    if report_path.is_file():
        rules_version = json.loads(report_path.read_text())["datasets"].get(args.dataset, {}).get(
            "rules_version", "")
    meta = {
        "dataset": args.dataset,
        "split_version": args.version,
        "created": date.today().isoformat(),
        "seed": args.seed,
        "ratios": list(args.ratios),
        "unit": "group_id",
        "stratify_by": STRATIFY_BY.get(args.dataset, "none"),
        "rules_version": rules_version,
        "manifest_sha256": hashlib.sha256(args.manifest.read_bytes()).hexdigest(),
        "n_groups": len(groups),
        "n_clips": sum(len(v) for v in groups.values()),
    }
    out = args.out_dir / f"{args.dataset}_{args.version}.csv"
    write_splits(out, groups, assignment, strata, meta)
    counts = Counter(assignment.values())
    print(f"wrote {out}: " + ", ".join(f"{s} {counts.get(s, 0)}" for s in SPLITS) + " groups",
          file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
