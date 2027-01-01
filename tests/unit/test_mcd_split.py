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


def test_more_people_come_only_from_those_left_over():
    hr = {str(i): {"before": 60.0 + i % 40, "after": 70.0 + i % 80} for i in range(600)}
    used = {str(i) for i in range(270)}
    g = mcd.more_people(hr, used)
    assert Counter(g.values()) == mcd.MORE_SIZES and not set(g) & used and g == mcd.more_people(hr, used)
    top = {p: max(h.values()) for p, h in hr.items()}
    left = [top[p] for p in hr if p not in used and p not in g]
    assert min(top[p] for p in g if g[p] == "extra") >= max(left)  # nobody with a higher heart rate was left out
    strata = [mcd.stratum(*hr[p].values()) for p in hr if p not in used]
    for s, n in Counter(strata).items():
        share = sum(mcd.stratum(*hr[p].values()) == s for p in g if g[p] == "fresh") / 50
        assert share == pytest.approx(n / len(strata), abs=0.02)  # less than one person of 50 off


def test_second_file_has_no_person_of_the_first():
    if not mcd.MORE.exists():
        pytest.skip("not made yet")
    g, pilot = mcd.read_split(mcd.MORE), mcd.ROOT / "pilot20.json"
    assert Counter(g.values()) == mcd.MORE_SIZES and not set(g) & set(mcd.read_split())
    if pilot.exists():
        assert not set(g) & set(json.loads(pilot.read_text())["patient_ids"])
    with pytest.raises(SystemExit):
        mcd.more(mcd.MORE)
