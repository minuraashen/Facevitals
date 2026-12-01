"""Local-only checks of the adapters and committed splits against the real datasets.

Skipped when the data is not present. Expected numbers are those recorded in
docs/DATASET_DESIGN.md for the 2026-12-01 release and srmc-rules-1.
"""

from pathlib import Path

import pytest

from facevitals.datasets.aipex import load_aipex
from facevitals.datasets.records import MANIFEST_COLUMNS, load_timing_csv
from facevitals.datasets.splits import check_splits, read_splits
from facevitals.datasets.srmc import load_rules, load_srmc

REPO = Path(__file__).resolve().parents[2]
SRMC = REPO / "datasets/raw/FaceVitals"
AIPEX = REPO / "datasets/raw/rppg_biases"
RULES = REPO / "configs/datasets/srmc_rules.yaml"
SPLITS = REPO / "datasets/splits"


@pytest.fixture(scope="module")
def srmc():
    if not (SRMC / "PatientDetails_Normal.xlsx - Normal.csv").is_file():
        pytest.skip("organizer dataset not present")
    timing = REPO / "outputs/manifests/organizer_srmc_v2_timing.csv"
    return load_srmc(SRMC, load_rules(RULES), load_timing_csv(timing if timing.is_file() else None))


def test_srmc_counts_match_dataset_doc(srmc):
    records, report = srmc
    assert report["clips"] == 296 and report["subjects"] == 202 and report["groups"] == 199
    assert report["gt_rows_without_video"] == ["S_AB27_Task1", "S_AB37_Resting"]
    assert report["rule_ids_not_found"] == []
    excluded = report["excluded_by_reason"]
    assert excluded["no_gt"] == 3 and excluded["duplicated_gt_across_lighting"] == 6
    assert excluded["hr_outside_band"] == 1
    by_id = {r.clip_id: r for r in records}
    assert by_id["S_AB51_Resting"].exclusion_reason == "hr_outside_band"
    assert by_id["S_AB11_Resting"].group_id == by_id["S_AB18_Resting"].group_id


def test_srmc_records_have_no_private_fields(srmc):
    records, _ = srmc
    assert not {"name", "health_issues", "video_link", "ward"} & set(MANIFEST_COLUMNS)
    row = records[0].to_row()
    assert set(row) == set(MANIFEST_COLUMNS)


def test_aipex_counts():
    if not (AIPEX / "Ground_Truth").is_dir():
        pytest.skip("AiPEX dataset not present")
    records, report = load_aipex(AIPEX, skin_check=False)
    assert report["clips"] == 88 and report["gt_rows_without_video"] == []
    assert sum(r.country == "India" for r in records) == 44


@pytest.mark.parametrize("dataset", ["srmc", "aipex"])
def test_committed_splits_cover_every_group(dataset, srmc):
    path = SPLITS / f"{dataset}_v1.csv"
    if not path.is_file():
        pytest.skip(f"{path.name} not created")
    meta, assignment = read_splits(path)
    if dataset == "srmc":
        records = srmc[0]
    else:
        if not (AIPEX / "Ground_Truth").is_dir():
            pytest.skip("AiPEX dataset not present")
        records = load_aipex(AIPEX, skin_check=False)[0]
    rows = [r.to_row() for r in records]
    assert check_splits(rows, dataset, assignment) == []
    assert meta["n_groups"] == len(assignment)


UBFC = REPO / "datasets/raw/UBFC"


def test_ubfc_local_files():
    if not (UBFC / "DATASET_1").is_dir():
        pytest.skip("UBFC not present")
    from facevitals.datasets.ubfc import load_ubfc, load_ubfc_reference

    records, report = load_ubfc(UBFC)
    by_id = {r.clip_id: r for r in records}
    assert report["consent_table"] == "found"
    d1 = [r for r in records if r.clip_id.startswith("D1_")]
    assert len(d1) == 8 and {r.group_id for r in d1} == {"ubfc:DATASET_1"}
    for r in records:
        ref = load_ubfc_reference(UBFC, r)
        assert ref.t_s.size == ref.hr_bpm.size == ref.ppg.size > 0
        assert r.hr_bpm is not None and 42 <= r.hr_bpm <= 180
    if "D2_subject1" in by_id:
        assert "reference_time_irregular" in by_id["D2_subject1"].flags
