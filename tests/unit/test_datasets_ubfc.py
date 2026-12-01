"""UBFC adapter tests on a synthetic UBFC-like tree (fake signals, tiny generated videos)."""

import zipfile

import cv2
import numpy as np
import pytest

from facevitals.datasets.records import TimingInfo
from facevitals.datasets.ubfc import (
    load_ubfc,
    load_ubfc_reference,
    read_consent,
    read_dataset1_gt,
    read_dataset2_gt,
)

NS = 'xmlns="http://schemas.openxmlformats.org/spreadsheetml/2006/main"'


def write_xlsx(path, rows):
    """Minimal xlsx: shared strings + one sheet. rows = [(A, B, C), ...]."""
    strings, cells = [], []
    for r, values in enumerate(rows, start=1):
        cs = []
        for col, text in zip("ABC", values, strict=False):
            if text:
                strings.append(text)
                cs.append(f'<c r="{col}{r}" t="s"><v>{len(strings) - 1}</v></c>')
        cells.append(f'<row r="{r}">{"".join(cs)}</row>')
    sst = "".join(f"<si><t>{s}</t></si>" for s in strings)
    with zipfile.ZipFile(path, "w") as z:
        z.writestr("xl/sharedStrings.xml", f"<sst {NS}>{sst}</sst>")
        z.writestr("xl/worksheets/sheet1.xml", f"<worksheet {NS}><sheetData>{''.join(cells)}</sheetData></worksheet>")


def tiny_video(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 30.0, (16, 16))
    for _ in range(3):
        w.write(np.full((16, 16, 3), 128, np.uint8))
    w.release()


def d1_gt(path, seconds=10.0, hr=72.0):
    t = np.arange(0, seconds, 0.016)
    a = np.column_stack([t * 1000, np.full_like(t, hr), np.full_like(t, 98), 50 + 40 * np.sin(t)])
    np.savetxt(path, a, delimiter=",", fmt="%g")


def d2_gt(path, t, hr):
    np.savetxt(path, np.vstack([np.sin(t), hr, t]))


@pytest.fixture
def ubfc(tmp_path):
    root = tmp_path / "UBFC"
    write_xlsx(root.parent / "Agreement.xlsx", [
        ("", "Agree to show image", "Agree to share data"),
        ("Subject 1", "X", "X"),
        ("Subject 2", "", ""),
        ("Subject 6", "X", "NO"),
        ("Subject 27", "NO", "X"),
    ])
    root.mkdir()
    (root.parent / "Agreement.xlsx").rename(root / "Agreement.xlsx")
    for name in ("5-gt", "after-exercise"):
        tiny_video(root / "DATASET_1" / name / "vid.avi")
        d1_gt(root / "DATASET_1" / name / "gtdump.xmp", hr=72 if name == "5-gt" else 130)
    tiny_video(root / "DATASET_1" / "9-gt" / "vid.avi")  # no GT file
    t = np.arange(0, 10, 1 / 30)
    for n in (1, 6, 27, 40):
        tiny_video(root / "DATASET_2" / f"subject{n}" / "vid.avi")
        hr = np.full_like(t, 80.0)
        if n == 27:
            hr[:5] = 0  # sensor dropout at the start
        d2_gt(root / "DATASET_2" / f"subject{n}" / "ground_truth.txt", t, hr)
    irregular = t.copy()
    irregular[10] = irregular[9]  # duplicated timestamp
    d2_gt(root / "DATASET_2" / "subject1" / "ground_truth.txt", irregular, np.full_like(t, 90.0))
    (root / "DATASET_2" / "subject40" / "ground_truth.txt").write_text("1 2 3\n")  # one row only
    return root


def by_id(root, timing=None):
    recs, report = load_ubfc(root, timing)
    return {r.clip_id: r for r in recs}, report


def test_readers(ubfc):
    r1 = read_dataset1_gt(ubfc / "DATASET_1/5-gt/gtdump.xmp")
    assert r1.t_s[1] == pytest.approx(0.016) and r1.hr_bpm[0] == 72 and r1.spo2[0] == 98
    assert not r1.per_frame
    r2 = read_dataset2_gt(ubfc / "DATASET_2/subject6/ground_truth.txt")
    assert r2.per_frame and r2.t_s.size == r2.hr_bpm.size == r2.ppg.size == 300
    with pytest.raises(ValueError):
        read_dataset2_gt(ubfc / "DATASET_2/subject40/ground_truth.txt")


def test_consent_table(ubfc):
    c = read_consent(ubfc / "Agreement.xlsx")
    assert (c[1].image, c[1].share) == (True, True)
    assert (c[2].image, c[2].share) == (None, None)
    assert c[6].share is False and c[27].image is False and c[27].share is True


def test_ids_groups_and_labels(ubfc):
    recs, report = by_id(ubfc)
    assert set(recs) == {"D1_5", "D1_after-exercise", "D1_9", "D2_subject1", "D2_subject6",
                         "D2_subject27", "D2_subject40"}
    assert {recs[c].group_id for c in recs if c.startswith("D1_")} == {"ubfc:DATASET_1"}
    assert recs["D2_subject1"].group_id == "ubfc:D2_subject1"
    assert report["groups"] == 5
    assert recs["D1_after-exercise"].task == "after_exercise"
    assert recs["D1_after-exercise"].hr_bpm == 130 and recs["D1_5"].spo2 == 98
    assert recs["D1_5"].reference_path == "DATASET_1/5-gt/gtdump.xmp"
    assert recs["D2_subject1"].label_type == "ppg_hr_series_per_frame"


def test_consent_rules(ubfc):
    recs, _ = by_id(ubfc)
    assert recs["D2_subject6"].exclusion_reason == "no_share_consent"
    assert "no_image_consent" in recs["D2_subject27"].flags and recs["D2_subject27"].included
    assert "consent_unknown" in recs["D2_subject40"].flags  # not in the table
    assert {"consent_unknown", "identity_unknown"} <= set(recs["D1_5"].flags)
    assert "no_image_consent" not in recs["D2_subject1"].flags


def test_reference_checks(ubfc):
    recs, _ = by_id(ubfc)
    assert recs["D1_9"].exclusion_reason == "no_gt"
    assert recs["D2_subject40"].exclusion_reason == "gt_unreadable"
    assert "reference_time_irregular" in recs["D2_subject1"].flags
    s27 = recs["D2_subject27"]
    assert "hr_series_out_of_band_samples" in s27.flags and s27.hr_bpm == 80.0


def test_timing_applied_and_duration_mismatch(ubfc):
    timing = {
        "DATASET_1/5-gt/vid.avi": TimingInfo(width=640, height=480, measured_fps=28.67, duration_s=10.0),
        "DATASET_2/subject27/vid.avi": TimingInfo(measured_fps=29.3, duration_s=30.0),
    }
    recs, _ = by_id(ubfc, timing)
    assert recs["D1_5"].measured_fps == 28.67 and "reference_duration_mismatch" not in recs["D1_5"].flags
    assert "reference_duration_mismatch" in recs["D2_subject27"].flags
    assert "no_timing" in recs["D2_subject6"].flags


def test_load_reference_from_manifest_row(ubfc):
    recs, _ = by_id(ubfc)
    ref = load_ubfc_reference(ubfc, recs["D1_5"].to_row())
    assert ref.spo2 is not None and ref.hr_bpm.size == ref.t_s.size
    with pytest.raises(ValueError):
        load_ubfc_reference(ubfc, recs["D1_9"])
