"""AiPEX adapter tests on synthetic crop videos (no real data)."""

import cv2
import numpy as np
import pytest

from facevitals.datasets.aipex import load_aipex, rough_skin_status

SKIN = (200, 150, 120)  # RGB inside the YCrCb skin box
DARK = (10, 8, 6)
CLOTH = (40, 80, 200)  # blue: outside the skin box


def crop(path, rgb, n=20):
    path.parent.mkdir(parents=True, exist_ok=True)
    w = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 15.0, (40, 40))
    frame = np.zeros((40, 40, 3), np.uint8)
    frame[:] = rgb[::-1]
    for _ in range(n):
        w.write(frame)
    w.release()


@pytest.fixture
def aipex(tmp_path):
    root = tmp_path / "rppg_biases"
    india, sl = root / "Data" / "India", root / "Data" / "Sierra_Leone"
    for roi in ("forehead", "leftcheek", "rightcheek"):
        crop(india / f"video1_{roi}.avi", SKIN)
        crop(india / f"video3_{roi}.avi", DARK)
        crop(sl / f"video1_{roi}.avi", SKIN)
    crop(india / "video2_forehead.avi", DARK)
    crop(india / "video2_leftcheek.avi", CLOTH)
    crop(india / "video2_rightcheek.avi", SKIN)
    (root / "Ground_Truth").mkdir(parents=True)
    (root / "Ground_Truth" / "India_GT.csv").write_text(
        "﻿Subject ,Heart_Rate(BPM) \nvideo1,76.5\nvideo2,81.0\nvideo3,70.0\nvideo9,72.0\n")
    (root / "Ground_Truth" / "Sierra_Leone_GT.csv").write_text(
        "﻿Subject ,Heart_Rate(BPM) \nvideo1,35.0\n")
    return root


def test_rough_skin_status(tmp_path):
    for rgb, expected in [(SKIN, "skin"), (DARK, "too_dark"), (CLOTH, "not_skin")]:
        p = tmp_path / f"{expected}.avi"
        crop(p, rgb)
        assert rough_skin_status(p) == expected
    assert rough_skin_status(tmp_path / "missing.avi") == "unreadable"


def test_records_cheeks_mapped_to_subject_side(aipex):
    recs, report = load_aipex(aipex)
    r = {x.clip_id: x for x in recs}["IN_video1"]
    assert r.roi_paths["left_cheek"].endswith("video1_rightcheek.avi")  # viewer's right
    assert r.roi_paths["right_cheek"].endswith("video1_leftcheek.avi")
    assert r.usable_rois == ("forehead", "left_cheek", "right_cheek")
    assert r.hr_bpm == 76.5 and r.included and r.country == "India"
    assert r.label_type == "per_video_mean" and r.roi_layout == "roi_crops"
    assert report["gt_rows_without_video"] == ["IN_video9"]


def test_unusable_crops_and_exclusions(aipex):
    recs = {x.clip_id: x for x in load_aipex(aipex)[0]}
    v2 = recs["IN_video2"]
    assert v2.usable_rois == ("left_cheek",)  # only viewer's right crop is skin
    assert {"roi_too_dark_forehead", "roi_not_skin_right_cheek"} <= set(v2.flags)
    assert v2.included
    assert recs["IN_video3"].exclusion_reason == "no_usable_roi"
    assert recs["SL_video1"].exclusion_reason == "hr_outside_band"


def test_skin_check_can_be_skipped(aipex):
    recs = {x.clip_id: x for x in load_aipex(aipex, skin_check=False)[0]}
    assert len(recs["IN_video3"].usable_rois) == 3 and "skin_check_skipped" in recs["IN_video3"].flags
