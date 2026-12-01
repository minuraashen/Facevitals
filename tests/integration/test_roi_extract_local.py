"""Local-only ROI extraction on a real SRMC train clip (numbers only, no images saved).

Skipped when the clip or the model files are not present.
"""

from pathlib import Path

import numpy as np
import pytest

from facevitals.acquisition import VideoFileSource
from facevitals.roi import RoiExtractor
from facevitals.vision.detectors import create_detector
from facevitals.vision.frontend import FaceFrontend
from facevitals.vision.landmarks import create_landmark_model
from facevitals.vision.models import MODELS, model_dir
from facevitals.vision.target import TargetSelector
from facevitals.vision.tracking import create_tracker

REPO = Path(__file__).resolve().parents[2]
CLIP = next(iter(sorted((REPO / "datasets/raw/FaceVitals").glob("SRMC_N*/S_N36_Resting.*"))), None)


@pytest.mark.parametrize("name", ["mediapipe", "keypoints"])
def test_rois_valid_and_plausible_on_real_clip(name):
    needed = ["blaze_face_short_range"] + (["face_landmarker_v1"] if name == "mediapipe" else [])
    if CLIP is None or not all((model_dir() / MODELS[m].filename).is_file() for m in needed):
        pytest.skip("clip or model not present")
    fe = FaceFrontend(create_detector("mediapipe"), create_tracker("kalman"), TargetSelector(),
                      landmark_model=create_landmark_model(name))
    ex = RoiExtractor()
    obs = []
    with VideoFileSource(CLIP, end_s=5.0) as src:
        for f in src:
            r = fe.process(f)
            o = ex.process(f, r.target_id, r.target, r.target_epoch)
            if o is not None:
                obs.append(o)
    fe.detector.close()
    fe.landmark_model.close()
    assert len(obs) > 50 and len({o.target_id for o in obs}) == 1
    valid = np.array([o.valid for o in obs])
    assert valid.mean(axis=0).min() > 0.95
    m = np.array([o.mean_rgb for o in obs])[valid]
    assert np.all((m > 20) & (m < 240))
    assert np.all(m[:, 0] > m[:, 2])  # skin: red above blue
    n = np.array([o.valid_pixel_count for o in obs])[valid]
    assert n.min() > 500
    # frame-to-frame change of a still face's ROI mean stays small (no ROI jumping)
    g = np.array([o.mean_rgb[:, 1] for o in obs])
    assert np.nanmedian(np.abs(np.diff(g, axis=0))) < 1.0
