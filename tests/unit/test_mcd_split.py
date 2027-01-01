import csv
import json
from collections import Counter

import pytest

from facevitals.datasets import mcd


def test_groups_are_separate_balanced_and_repeatable():
    people = {str(i): ("a" if i % 5 else "b") for i in range(580)}
    g = mcd.make_split(people, mcd.SIZES, 1)
    assert Counter(g.values()) == mcd.SIZES and g == mcd.make_split(people, mcd.SIZES, 1)
    for s, n in mcd.SIZES.items():
        share = sum(people[p] == "b" for p in g if g[p] == s) / n
        assert share == pytest.approx(0.2, abs=0.07)


def test_locked_file_and_wanted_files(tmp_path):
    g = mcd.read_split()
    assert Counter(g.values()) == mcd.SIZES
    if (mcd.ROOT / "pilot20.json").exists():
        assert not set(g) & set(json.loads((mcd.ROOT / "pilot20.json").read_text())["patient_ids"])
    files = mcd.wanted(g)
    assert len(files) == len(set(files)) == 250 * 2 * 4 + 50 * 2 * 2
    assert {g[f.split("/")[1].split("_")[0]] for f in files if mcd.PHONE in f} == {"test"}
    with pytest.raises(SystemExit):
        mcd.split(mcd.SPLIT)
    with mcd.SPLIT.open() as fh:
        next(fh)
        assert csv.DictReader(fh).fieldnames == ["group_id", "subject_ids", "split"]
