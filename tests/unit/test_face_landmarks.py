"""Plumbing checks for the MediaPipe detector.

These verify that the model loads, that a read-only ``Frame`` can be fed to
MediaPipe, and that the timestamp guard holds. They cannot verify landmark
*accuracy* without a real face: that check belongs with the first UBFC clip
(docs/ROUND1_WORKPLAN.md section 1) and is not covered here.
"""

import numpy as np
import pytest

from facevitals.contracts import Frame
from facevitals.vision import DEFAULT_MODEL_PATH, FaceLandmarkerDetector

pytest.importorskip("mediapipe", reason="MediaPipe is required for landmarks")

pytestmark = pytest.mark.skipif(
    not DEFAULT_MODEL_PATH.is_file(),
    reason=f"{DEFAULT_MODEL_PATH} not downloaded",
)


def blank_frame(sequence_id=0, timestamp_s=0.0, size=(240, 320)):
    rgb = np.full((*size, 3), 128, dtype=np.uint8)
    return Frame(rgb, timestamp_s, sequence_id, "synthetic")


@pytest.fixture(scope="module")
def detector():
    d = FaceLandmarkerDetector(max_faces=2)
    yield d
    d.close()


def test_model_loads_and_detects_nothing_in_a_blank_frame(detector):
    assert detector.detect(blank_frame()) == []


def test_accepts_read_only_frames(detector):
    """Frame.rgb is deliberately immutable; the detector must cope."""
    frame = blank_frame(timestamp_s=1.0)
    assert not frame.rgb.flags.writeable
    detector.detect(frame)  # must not raise


def test_repeated_timestamps_do_not_crash_video_mode(detector):
    """Two frames can round to the same millisecond at high frame rates."""
    for i in range(3):
        detector.detect(blank_frame(sequence_id=i, timestamp_s=2.0))


def test_timestamps_going_backwards_do_not_crash(detector):
    detector.detect(blank_frame(timestamp_s=10.0))
    detector.detect(blank_frame(timestamp_s=9.0))


def test_missing_model_raises_with_instructions(tmp_path):
    with pytest.raises(FileNotFoundError, match="face_landmarker.task"):
        FaceLandmarkerDetector(model_path=tmp_path / "absent.task")


def test_downscaling_does_not_change_coordinate_space():
    """Landmarks are normalised, so native-frame geometry is size independent."""
    small = FaceLandmarkerDetector(input_max_side=160, max_faces=1)
    try:
        frame = blank_frame(size=(480, 640))
        prepared = small._prepare(frame)
        assert max(prepared.shape[:2]) == 160
        assert prepared.dtype == np.uint8
        assert prepared.flags["C_CONTIGUOUS"]
    finally:
        small.close()


def test_native_resolution_is_used_when_no_downscale_configured():
    native = FaceLandmarkerDetector(input_max_side=None, max_faces=1)
    try:
        prepared = native._prepare(blank_frame(size=(240, 320)))
        assert prepared.shape[:2] == (240, 320)
        assert prepared.flags.writeable
    finally:
        native.close()
