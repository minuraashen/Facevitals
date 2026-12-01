"""Split tests on synthetic manifest rows (pseudonymous fake IDs only)."""

from collections import Counter

import pytest

from facevitals.datasets.splits import (
    SPLITS,
    assign_splits,
    check_splits,
    group_rows,
    main,
    read_splits,
    split_pattern,
    stratum_of,
    write_splits,
)


def srmc_rows(n_subjects=120):
    rows = []
    tones = ["Dark", "Fair", "Medium Fair"]
    for i in range(1, n_subjects + 1):
        part = "AB" if i % 3 == 0 else "N"
        subject = f"S_{part}{i}"
        lighting = ["Dim", "Med"] if (part == "N" and i % 4 == 0) else [""]
        for light in lighting:
            rows.append({
                "dataset": "srmc", "subject_id": subject, "group_id": f"srmc:{subject}",
                "clip_id": f"{subject}_{light or 'Resting'}", "skin_tone": tones[i % 3],
                "lighting": light, "country": "", "included": "False" if i == 5 else "True",
            })
    # linked pair: two subjects, one group
    for s in ("S_N901", "S_AB902"):
        rows.append({"dataset": "srmc", "subject_id": s, "group_id": "srmc:S_AB902+S_N901",
                     "clip_id": f"{s}_Resting", "skin_tone": "Fair", "lighting": "",
                     "country": "", "included": "True"})
    rows.append({"dataset": "aipex", "subject_id": "IN_video1", "group_id": "aipex:IN_video1",
                 "clip_id": "IN_video1", "skin_tone": "", "lighting": "", "country": "India",
                 "included": "True"})
    return rows


def test_pattern_counts_and_interleaving():
    p = split_pattern((0.7, 0.15, 0.15))
    assert Counter(p) == {"train": 14, "val": 3, "test": 3}
    assert "val" in p[:10] and "test" in p[:10]  # interleaved, not blocks
    with pytest.raises(ValueError):
        split_pattern((0.5, 0.5, 0.5))


def test_deterministic_disjoint_and_complete():
    rows = srmc_rows()
    groups = group_rows(rows, "srmc")
    a1, _ = assign_splits(groups, "srmc", seed=1)
    a2, _ = assign_splits(groups, "srmc", seed=1)
    a3, _ = assign_splits(groups, "srmc", seed=2)
    assert a1 == a2 and a1 != a3
    assert set(a1) == set(groups)  # every group, including excluded clips (S_N5)
    assert "srmc:S_N5" in a1
    assert check_splits(rows, "srmc", a1) == []


def test_ratios_close_overall_and_per_stratum():
    groups = group_rows(srmc_rows(400), "srmc")
    assignment, strata = assign_splits(groups, "srmc")
    n = len(assignment)
    counts = Counter(assignment.values())
    assert abs(counts["train"] / n - 0.70) < 0.02
    assert abs(counts["val"] / n - 0.15) < 0.02 and abs(counts["test"] / n - 0.15) < 0.02
    by = {}
    for g, s in assignment.items():
        by.setdefault(strata[g], Counter())[s] += 1
    for c in by.values():  # each stratum (>= 20 groups here) close to target
        total = sum(c.values())
        assert abs(c["test"] - 0.15 * total) <= 2 and abs(c["val"] - 0.15 * total) <= 2


def test_stratum_keys():
    rows = srmc_rows()
    groups = group_rows(rows, "srmc")
    assert stratum_of("srmc", groups["srmc:S_N4"]) == "N|Fair|lighting"  # tones[4 % 3]
    assert stratum_of("srmc", groups["srmc:S_AB3"]) == "AB|Dark|no_lighting"
    assert stratum_of("srmc", groups["srmc:S_AB902+S_N901"]).startswith("AB+N|")
    assert stratum_of("aipex", group_rows(rows, "aipex")["aipex:IN_video1"]) == "India"


def test_check_detects_subject_in_two_groups():
    rows = srmc_rows(10)
    rows.append({**rows[0], "group_id": "srmc:other"})
    groups = group_rows(rows, "srmc")
    assignment = dict.fromkeys(groups, "train")
    assert any("more than one group" in p for p in check_splits(rows, "srmc", assignment))
    del assignment["srmc:other"]
    assert any("without split" in p for p in check_splits(rows, "srmc", assignment))


def test_write_read_roundtrip_and_frozen(tmp_path):
    groups = group_rows(srmc_rows(30), "srmc")
    assignment, strata = assign_splits(groups, "srmc")
    path = tmp_path / "srmc_v1.csv"
    write_splits(path, groups, assignment, strata, {"dataset": "srmc", "split_version": "v1"})
    meta, loaded = read_splits(path)
    assert loaded == assignment and meta["split_version"] == "v1"
    assert sum(meta["groups_per_split"].values()) == len(groups)
    text = path.read_text()
    assert "Dark" in text  # aggregated stratum counts only ...
    assert "S_AB902;S_N901" in text  # ... and group membership
    with pytest.raises(FileExistsError):
        write_splits(path, groups, assignment, strata, {})


def test_cli(tmp_path):
    import csv

    rows = srmc_rows(40)
    manifest = tmp_path / "manifest.csv"
    cols = sorted({k for r in rows for k in r})
    with manifest.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    args = ["--manifest", str(manifest), "--dataset", "srmc", "--version", "v1",
            "--out-dir", str(tmp_path / "splits")]
    assert main(args) == 0
    meta, assignment = read_splits(tmp_path / "splits" / "srmc_v1.csv")
    assert meta["n_groups"] == len(assignment) and set(assignment.values()) <= set(SPLITS)
    with pytest.raises(FileExistsError):
        main(args)
