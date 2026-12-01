"""SRMC adapter tests on a fake dataset (made-up names and values; empty placeholder videos)."""

import csv
import json

import pytest

from facevitals.datasets.manifest import main as manifest_main
from facevitals.datasets.records import read_manifest
from facevitals.datasets.srmc import load_rules, load_srmc, parse_clip_id, read_gt_sheet

NORMAL_HEADER = ("1aZfakeDriveId,Video Link,NAME,GENDER,AGE,SKIN TONE,HT(cm),WT(kg),PROTOCOL,"
                 "SpO2,BP-SYS,BP-DIA,TEMP(F),PR,HEALTH ISSUES,Ward")
ABNORMAL_HEADER = ("ID,Video Link,NAME,,AGE,SKIN TONE,HT(cm),WT(kg),PROTOCOL,SpO2,BP-SYS,BP-DIA,"
                   "TEM(F),PR,HEALTH ISSUES,Ward,,,")
SECRET = ["Zyxname", "Qwertyname", "Robertzz", "SecretDisease", "https://drive.example/x", "WARDX"]


def row(cid, name, gender, age, tone, pr, extra=""):
    return (f"{cid},https://drive.example/x,{name},{gender},{age},{tone},160,60,Resting,"
            f"97,120,80,98,{pr},SecretDisease,WARDX{extra}")


@pytest.fixture
def srmc(tmp_path):
    root = tmp_path / "FaceVitals"
    for d in ["SRMC_N", "SRMC_N 2", "SRMC_AB", "old"]:
        (root / d).mkdir(parents=True)
    for rel in ["SRMC_N/S_N1_Resting.MOV", "SRMC_N/S_N1_Task1.mp4", "SRMC_N 2/S_N2_Dim_Task1.MOV",
                "SRMC_N 2/S_N2_Med_Task1.MOV", "SRMC_N/S_N2_Dim_Task2.mov", "SRMC_N/S_N3_Resting.mp4",
                "SRMC_N/S_N5_Resting.mp4", "SRMC_AB/S_AB1_Resting.MOV",
                "SRMC_AB/S_AB2_Vitiligo _Resting.MOV", "SRMC_AB/S_AB3_Resting.MOV",
                "old/S_N9_Resting.mp4"]:
        (root / rel).write_bytes(b"")
    normal = [
        NORMAL_HEADER,
        row("S_N1_Resting", "Zyxname A", "Female", 30, "Fair", 80),
        row("S_N1_Task1", "zyxname  a", "Female", 30, "Fair", 95),  # case/space only: same name
        row("S_N2_Dim_Task1", "Qwertyname", "Male", 40, "Dark", 70),
        row("S_N2_Med_Task1", "Qwertyname", "Male", 40, "Fair", 71),
        row("S_N2_Dim_Task2 ", "Robertzz", "Male", 40, "Dark ", 72),
        row("S_N3_Resting", "Zyxname B", "Male", 50, "Medium Fair", 40),  # below HR band
        row("S_N4_Resting", "Zyxname C", "Male", 50, "Fair", 75),  # no video
    ]
    abnormal = [
        ABNORMAL_HEADER,
        row("S_AB1_Resting", "Zyxname A", "Female", 31, "Fair", 82, ",note,99,"),
        row("S_AB2_Vitiligo _Resting", "Zyxname D", "Male", 60, "Dark", "abc"),
        row("S_AB3_Resting", "Zyxname E", "Female", 70, "Fair", 88),
        ",,,,,,,,,,,,,,,,,,",
    ]
    (root / "PatientDetails_Normal.xlsx - Normal.csv").write_text("\n".join(normal) + "\n")
    (root / "PatientDetails_Normal.xlsx - Abnormal.csv").write_text("\n".join(abnormal) + "\n")
    rules = tmp_path / "rules.yaml"
    rules.write_text(
        "rules_version: test-1\n"
        "hr_band_bpm: [42, 180]\nmin_duration_s: 20\n"
        "exclude:\n  - reason: duplicated_gt_across_lighting\n    clips: [S_N2_Med_Task1]\n"
        "same_person_groups:\n  - [S_N1, S_AB1]\n  - [S_N99, S_AB3]\n"
        "flags:\n  - flag: implausible_bp\n    clips: [S_N1_Task1, S_N77_Resting]\n"
    )
    timing = tmp_path / "timing.csv"
    cols = ["file", "width", "height", "rotation_deg", "measured_fps", "duration_s",
            "possibly_high_speed", "meets_task1_resolution", "meets_task1_fps", "error"]
    with timing.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerow({"file": "SRMC_N/S_N1_Resting.MOV", "width": 848, "height": 480, "rotation_deg": 0,
                        "measured_fps": 20.0, "duration_s": 12.5, "possibly_high_speed": False,
                        "meets_task1_resolution": False, "meets_task1_fps": False, "error": ""})
        w.writerow({"file": "SRMC_AB/S_AB3_Resting.MOV", "width": 1920, "height": 1080, "rotation_deg": 90,
                        "measured_fps": 240.0, "duration_s": 30.0, "possibly_high_speed": True,
                        "meets_task1_resolution": True, "meets_task1_fps": True, "error": ""})
    return root, rules, timing


def load(srmc):
    from facevitals.datasets.records import load_timing_csv

    root, rules, timing = srmc
    records, report = load_srmc(root, load_rules(rules), load_timing_csv(timing))
    return {r.clip_id: r for r in records}, report


def test_parse_clip_id():
    assert parse_clip_id("S_N47_Med_Task1") == ("S_N47", "Med", "Task1", "")
    assert parse_clip_id("S_AB52_Vitiligo _Resting") == ("S_AB52", "", "Resting", "Vitiligo")
    assert parse_clip_id("S_N1_Task1") == ("S_N1", "", "Task1", "")
    with pytest.raises(ValueError):
        parse_clip_id("video1")


def test_sheet_header_quirks_and_private_columns(srmc):
    root, _, _ = srmc
    sheet = read_gt_sheet(root / "PatientDetails_Normal.xlsx - Abnormal.csv")
    rec = sheet.rows["S_AB1_Resting"]
    assert rec["GENDER"] == "Female" and rec["TEMP(F)"] == "98"
    assert not {"NAME", "HEALTH ISSUES", "VIDEO LINK", "WARD"} & set(rec)
    assert any("gender column" in n for n in sheet.notes)
    assert any("unnamed column" in n for n in sheet.notes)


def test_videos_matched_and_old_folder_ignored(srmc):
    recs, report = load(srmc)
    assert len(recs) == 10 and "S_N9_Resting" not in recs
    assert report["gt_rows_without_video"] == ["S_N4_Resting"]
    assert recs["S_N2_Med_Task1"].video_path == "SRMC_N 2/S_N2_Med_Task1.MOV"
    assert recs["S_AB2_Vitiligo _Resting"].condition_note == "Vitiligo"


def test_automatic_exclusions(srmc):
    recs, _ = load(srmc)
    assert recs["S_N5_Resting"].exclusion_reason == "no_gt"
    assert recs["S_N3_Resting"].exclusion_reason == "hr_outside_band"
    assert recs["S_AB3_Resting"].exclusion_reason == "suspected_high_speed"
    assert recs["S_AB2_Vitiligo _Resting"].exclusion_reason == "no_hr"
    assert "invalid_hr_bpm" in recs["S_AB2_Vitiligo _Resting"].flags
    assert recs["S_N1_Task1"].included and recs["S_N1_Task1"].hr_bpm == 95.0


def test_config_rules_and_unknown_ids_reported(srmc):
    recs, report = load(srmc)
    assert recs["S_N2_Med_Task1"].exclusion_reason == "duplicated_gt_across_lighting"
    assert "implausible_bp" in recs["S_N1_Task1"].flags
    assert report["rule_ids_not_found"] == ["S_N77_Resting", "S_N99"]
    assert report["rules_version"] == "test-1"


def test_same_person_groups(srmc):
    recs, report = load(srmc)
    assert recs["S_N1_Resting"].group_id == recs["S_AB1_Resting"].group_id == "srmc:S_AB1+S_N1"
    assert recs["S_AB3_Resting"].group_id == "srmc:S_AB3"  # partner not present
    assert report["subjects"] == 7 and report["groups"] == 6


def test_subject_consistency_flags(srmc):
    recs, _ = load(srmc)
    for cid in ["S_N2_Dim_Task1", "S_N2_Med_Task1", "S_N2_Dim_Task2"]:
        assert recs[cid].skin_tone == "Dark" and "skin_tone_inconsistent" in recs[cid].flags
    assert "name_inconsistent_in_subject" in recs["S_N2_Dim_Task2"].flags
    assert "name_inconsistent_in_subject" not in recs["S_N2_Dim_Task1"].flags
    assert "name_inconsistent_in_subject" not in recs["S_N1_Task1"].flags  # case/space only


def test_timing_flags(srmc):
    recs, _ = load(srmc)
    r = recs["S_N1_Resting"]
    assert {"short_clip", "below_task1_baseline"} <= set(r.flags)
    assert r.measured_fps == 20.0 and r.width == 848
    assert "no_timing" in recs["S_N1_Task1"].flags


def test_manifest_cli_never_writes_private_data(srmc, tmp_path):
    root, rules, timing = srmc
    out = tmp_path / "m" / "manifest.csv"
    assert manifest_main(["--srmc", str(root), "--srmc-rules", str(rules),
                          "--srmc-timing", str(timing), "--out", str(out)]) == 0
    text = out.read_text() + (out.parent / "manifest.csv.report.json").read_text()
    for secret in SECRET:
        assert secret.lower() not in text.lower()
    rows = read_manifest(out)
    assert len(rows) == 10 and {r["dataset"] for r in rows} == {"srmc"}
    report = json.loads((out.parent / "manifest.csv.report.json").read_text())
    assert report["datasets"]["srmc"]["included"] == sum(r["included"] == "True" for r in rows)
