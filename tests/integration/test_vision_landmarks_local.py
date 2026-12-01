"""Local-only check of the landmark ROI regions on real SRMC train frames (numeric only, no images).

For each landmark option: forehead above the eyes, cheeks below the eyes and above the mouth,
the subject's left cheek on the subject's left-eye side, and every polygon inside the frame.
Skipped when the clip or the model files are not present.
"""

from pathlib import Path

import numpy as np
import pytest

from facevitals.acquisition import VideoFileSource
from facevitals.vision.detectors import create_detector
from facevitals.vision.frontend import FaceFrontend
from facevitals.vision.landmarks import LANDMARK_MODELS, _anchors, create_landmark_model, face_frame
from facevitals.vision.models import MODELS, model_dir
from facevitals.vision.target import TargetSelector
from facevitals.vision.tracking import create_tracker

REPO = Path(__file__).resolve().parents[2]
CLIP = next(iter(sorted((REPO / "datasets/raw/FaceVitals").glob("SRMC_N*/S_N36_Resting.*"))), None)


def _have(name: str) -> bool:
    model = getattr(LANDMARK_MODELS[name], "MODEL", None)
    return model is None or (model_dir() / MODELS[model].filename).is_file()


@pytest.mark.parametrize("name", ["mediapipe", "dlib", "keypoints"])
def test_regions_sit_on_the_right_parts_of_real_faces(name):
    if CLIP is None or not _have(name) or not _have("keypoints"):
        pytest.skip("clip or model not present")
    if not (model_dir() / MODELS["blaze_face_short_range"].filename).is_file():
        pytest.skip("detector model not present")
    fe = FaceFrontend(create_detector("mediapipe"), create_tracker("kalman"), TargetSelector(),
                      landmark_model=create_landmark_model(name))
    checked = 0
    with VideoFileSource(CLIP, end_s=4.0) as src:
        for f in src:
            r = fe.process(f)
            if r.landmarks is None:
                continue
            pg = r.landmarks.polygons()
            re, le, mouth = _anchors(r.landmarks.points, r.landmarks.scheme)
            origin, ax, ay = face_frame(re, le, mouth)
            to_face = np.linalg.inv(np.stack([ax, ay], 1))

            def y_of(points, origin=origin, to_face=to_face):
                return ((np.asarray(points) - origin) @ to_face.T)[:, 1]

            def x_of(points, origin=origin, to_face=to_face):
                return ((np.asarray(points) - origin) @ to_face.T)[:, 0]

            assert y_of(pg["forehead"]).max() < -0.3  # above the eyebrows
            for side, sign in (("left_cheek", 1), ("right_cheek", -1)):
                assert 0.05 < y_of(pg[side]).mean() < 0.9
                assert np.sign(x_of(pg[side]).mean()) == sign
            for poly in pg.values():
                assert np.all(poly >= -1) and np.all(poly[:, 0] <= f.width) and np.all(poly[:, 1] <= f.height)
            checked += 1
    fe.detector.close()
    fe.landmark_model.close()
    assert checked > 30
