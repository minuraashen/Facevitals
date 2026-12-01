"""Landmark plumbing on synthetic inputs: crop, coordinate mapping, region polygons, failures."""

import cv2
import numpy as np
import pytest

from facevitals.contracts import Frame
from facevitals.vision.detectors import FaceDetection, FaceDetector
from facevitals.vision.frontend import FaceFrontend
from facevitals.vision.landmarks import (
    LANDMARK_MODELS,
    MP_FOREHEAD,
    MP_LEFT_CHEEK,
    MP_RIGHT_CHEEK,
    REGIONS,
    CropMargin,
    KeypointLandmarks,
    LandmarkModel,
    create_landmark_model,
    face_frame,
    roi_polygons,
)
from facevitals.vision.models import MODELS
from facevitals.vision.target import TargetSelector
from facevitals.vision.tracking import create_tracker


class DotModel(LandmarkModel):
    """Returns the brightest pixel of the crop as its single 'landmark'."""

    name, scheme = "dot", "dot"

    def _fit(self, crop, box_in_crop):
        g = crop.sum(axis=2)
        y, x = np.unravel_index(np.argmax(g), g.shape)
        return np.array([[x + 0.5, y + 0.5]]) if g.max() > 0 else None


@pytest.mark.parametrize("size", [(480, 640), (2160, 3840)])
@pytest.mark.parametrize("roll", [0.0, 35.0, -70.0])
def test_crop_resize_rotate_and_map_back_to_native(size, roll):
    h, w = size
    rgb = np.zeros((h, w, 3), np.uint8)
    dot = (int(w * 0.43), int(h * 0.37))
    rgb[dot[1], dot[0]] = 255
    box = (w * 0.35, h * 0.3, w * 0.15, h * 0.2)
    c = np.array([box[0] + box[2] / 2, box[1] + box[3] / 2])
    v = np.array([np.cos(np.radians(roll)), np.sin(np.radians(roll))]) * box[2] * 0.3
    lm = DotModel(CropMargin(), crop_max_side=320).fit(rgb, box, keypoints=np.array([c - v, c + v]))
    assert lm is not None and lm.roll_deg == pytest.approx(roll)
    # one crop pixel covers up to (crop long side / 320) native pixels
    native_per_crop_px = max(1.0, max(box[2] * 1.6, box[3] * 1.45) / 320)
    np.testing.assert_allclose(lm.points[0], np.array(dot) + 0.5, atol=1.5 * native_per_crop_px)


class EyesModel(LandmarkModel):
    """Returns the two brightest blobs of the crop (to see the face orientation the model gets)."""

    name, scheme = "eyes", "eyes"

    def _fit(self, crop, box_in_crop):
        g = cv2.GaussianBlur(crop[:, :, 0].astype(np.float32), (5, 5), 0)
        pts = []
        for _ in range(2):
            y, x = np.unravel_index(np.argmax(g), g.shape)
            pts.append((x, y))
            cv2.circle(g, (int(x), int(y)), 8, 0, -1)
        self.seen = np.array(pts, float)
        return self.seen


@pytest.mark.parametrize("roll", [0.0, 60.0, -78.0, 150.0])
def test_tilted_face_reaches_model_upright(roll):
    rgb = np.zeros((480, 640, 3), np.uint8)
    c = np.array([320.0, 240.0])
    v = np.array([np.cos(np.radians(roll)), np.sin(np.radians(roll))]) * 30
    re, le = c - v, c + v
    for e in (re, le):
        cv2.circle(rgb, (round(e[0]), round(e[1])), 4, (255, 255, 255), -1)
    m = EyesModel()
    lm = m.fit(rgb, (260, 180, 120, 120), keypoints=np.array([re, le]))
    assert abs(m.seen[0, 1] - m.seen[1, 1]) <= 2.0  # both eyes on one crop row: upright for the model
    for e in (re, le):  # and the points map back onto the eyes
        assert np.min(np.linalg.norm(lm.points - e, axis=1)) < 2.0


def test_alignment_can_be_switched_off():
    rgb = np.zeros((200, 200, 3), np.uint8)
    rgb[100, 100] = 255
    lm = DotModel(align=False).fit(rgb, (60, 60, 80, 80), keypoints=np.array([[80, 80], [120, 120]]))
    assert lm.roll_deg == 0.0


def test_model_failure_returns_none():
    rgb = np.zeros((200, 200, 3), np.uint8)
    assert DotModel().fit(rgb, (50, 50, 60, 60)) is None
    assert DotModel().fit(rgb, (500, 500, 60, 60)) is None  # box outside the frame


def test_face_frame_orients_y_towards_mouth():
    o, ax, ay = face_frame((40, 50), (60, 50), (50, 30))  # upside-down face
    np.testing.assert_allclose(o, (50, 50))
    np.testing.assert_allclose(ax, (20, 0))
    np.testing.assert_allclose(ay, (0, -20))
    assert face_frame((50, 50), (50, 50), (50, 80)) is None


def _keypoints(re=(300, 200), le=(400, 200), mouth=(350, 320)):
    return np.array([re, le, (350, 260), mouth, (230, 210), (470, 210)], float)


def test_keypoint_regions_geometry_subject_sides():
    pg = roi_polygons(_keypoints(), "keypoints_mediapipe6")
    assert set(pg) == set(REGIONS)
    fh, lc, rc = (pg[k].mean(0) for k in ("forehead", "left_cheek", "right_cheek"))
    assert fh[1] < 200 and lc[1] > 200 and rc[1] > 200  # forehead above the eyes, cheeks below
    assert lc[0] > 350 > rc[0]  # subject's left cheek on the subject's left eye side
    # forehead spans y = -0.75..-0.52 eye-to-mouth units: here 120 px -> 110..137.6 px above
    assert pg["forehead"][:, 1].min() == pytest.approx(200 - 0.75 * 120)
    assert pg["forehead"][:, 1].max() == pytest.approx(200 - 0.52 * 120)


def test_regions_follow_head_roll():
    c, s = np.cos(np.pi / 2), np.sin(np.pi / 2)
    rot = np.array([[c, -s], [s, c]])
    kp = (_keypoints() - (350, 260)) @ rot.T + (350, 260)
    a, b = roi_polygons(_keypoints(), "keypoints_mediapipe6"), roi_polygons(kp, "keypoints_mediapipe6")
    for g in REGIONS:
        np.testing.assert_allclose((a[g] - (350, 260)) @ rot.T + (350, 260), b[g], atol=1e-9)


def test_yunet_keypoints_use_mouth_corner_midpoint():
    kp6 = _keypoints()
    kp5 = np.array([kp6[0], kp6[1], kp6[2], (320, 320), (380, 320)])
    a, b = roi_polygons(kp6, "keypoints_mediapipe6"), roi_polygons(kp5, "keypoints_yunet5")
    for g in REGIONS:
        np.testing.assert_allclose(a[g], b[g])


def test_keypoint_model_scheme_and_missing_keypoints():
    m = KeypointLandmarks()
    assert m.fit(None, (0, 0, 10, 10), _keypoints()).scheme == "keypoints_mediapipe6"
    assert m.fit(None, (0, 0, 10, 10), _keypoints()[:5]).scheme == "keypoints_yunet5"
    assert m.fit(None, (0, 0, 10, 10), None) is None
    assert m.fit(None, (0, 0, 10, 10), np.zeros((3, 2))) is None


def test_mediapipe_index_sets_are_valid_and_mirrored():
    for idx in (MP_FOREHEAD, MP_LEFT_CHEEK, MP_RIGHT_CHEEK):
        assert len(set(idx)) == len(idx) and all(0 <= i < 468 for i in idx)
    assert not set(MP_LEFT_CHEEK) & set(MP_RIGHT_CHEEK)
    assert roi_polygons(np.zeros((100, 2)), "mediapipe_478") is None
    with pytest.raises(ValueError):
        roi_polygons(np.zeros((68, 2)), "unknown")


class StubDetector(FaceDetector):
    name, default_threshold = "stub", 0.5


class FailingModel(LandmarkModel):
    name, scheme = "fail", "fail"

    def _fit(self, crop, box_in_crop):
        return None


@pytest.mark.parametrize("model, expected", [(KeypointLandmarks(), "keypoints_mediapipe6"), (FailingModel(), None)])
def test_frontend_landmarks_for_target_only(model, expected):
    fe = FaceFrontend(StubDetector(None), create_tracker("kalman"), TargetSelector(), landmark_model=model)
    a, b = (250.0, 150.0, 120.0, 130.0), (20.0, 40.0, 60.0, 70.0)
    kp_a = _keypoints() * 0.3 + (200, 100)
    for i in range(45):
        frame = Frame(rgb=np.zeros((480, 640, 3), np.uint8), timestamp_s=i / 30, sequence_id=i, source_id="s")
        r = fe.process(frame, detections=[FaceDetection(a, 0.9, kp_a), FaceDetection(b, 0.8, kp_a - 200)])
    assert r.target is not None and r.target.landmark_scheme == expected
    assert (r.landmarks is not None) == (expected is not None)
    bystander = next(t for t in r.tracks if not t.is_designated_target)
    assert bystander.landmark_scheme == "keypoints_mediapipe6"  # detector keypoints, no model run
    assert "landmarks" in r.ms


@pytest.mark.parametrize("name", ["mediapipe", "dlib"])
def test_real_model_smoke(name):
    from facevitals.vision.models import model_dir

    if not (model_dir() / MODELS[LANDMARK_MODELS[name].MODEL].filename).is_file():
        pytest.skip("model file not fetched")
    pytest.importorskip(name)
    m = create_landmark_model(name)
    blank = np.full((480, 640, 3), 128, np.uint8)
    lm = m.fit(blank, (250, 150, 120, 140))
    if name == "mediapipe":
        assert lm is None  # no face in a blank image -> failure, not invented points
    else:
        assert lm.points.shape == (68, 2)  # dlib always returns a shape; quality is benchmarked
    m.close()
