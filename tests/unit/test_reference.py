"""Tests for background reference patches.

The patches exist to carry illumination and camera behaviour and *not* the
pulse, so the rules that matter are about what disqualifies a patch: leaving
the frame, or containing a face.
"""

import numpy as np
import pytest

from facevitals.contracts import ContractError, FaceTrack, Frame
from facevitals.roi import ReferenceExtractor, ReferenceObservation

H, W = 300, 500
FACE = (200.0, 80.0, 100.0, 130.0)  # x, y, w, h -- centred, room either side


def frame_with(background=(40, 50, 60), face_colour=(180, 130, 110)):
    rgb = np.zeros((H, W, 3), dtype=np.uint8)
    rgb[:] = background
    x, y, w, h = (int(v) for v in FACE)
    rgb[y:y + h, x:x + w] = face_colour
    return Frame(rgb, timestamp_s=2.0, sequence_id=11, source_id="synthetic")


def track(bbox=FACE):
    return FaceTrack(
        track_id=4, timestamp_s=2.0, bbox_xywh=bbox,
        confidence=1.0, is_designated_target=True,
        landmarks_xy=np.array([[bbox[0], bbox[1]], [bbox[0] + bbox[2], bbox[1] + bbox[3]]]),
    )


# -- placement ---------------------------------------------------------------


def test_patches_sit_either_side_of_the_face():
    boxes = ReferenceExtractor().patches(frame_with(), track())
    left, right = (boxes[n] for n in ReferenceExtractor().patch_ids)

    assert left[2] <= FACE[0], "left patch should end before the face starts"
    assert right[0] >= FACE[0] + FACE[2], "right patch should start after the face"


def test_patches_are_level_with_the_face():
    """Same vertical band, so they see broadly the same illumination."""
    boxes = ReferenceExtractor().patches(frame_with(), track())
    face_mid = FACE[1] + FACE[3] / 2
    for x0, y0, x1, y1 in boxes.values():
        assert abs((y0 + y1) / 2 - face_mid) < 2.0


def test_patches_are_clamped_to_the_frame():
    boxes = ReferenceExtractor().patches(frame_with(), track(bbox=(5.0, 5.0, 60.0, 80.0)))
    for x0, y0, x1, y1 in boxes.values():
        assert 0 <= x0 <= x1 <= W
        assert 0 <= y0 <= y1 <= H


# -- measurement -------------------------------------------------------------


def test_background_colour_is_measured_exactly():
    obs = ReferenceExtractor().extract(frame_with(background=(40, 50, 60)), track())
    assert obs.valid.all()
    for i in range(len(obs.patch_ids)):
        np.testing.assert_array_equal(obs.mean_rgb[i], [40.0, 50.0, 60.0])


def test_frame_mean_is_always_available():
    obs = ReferenceExtractor().extract(frame_with(), track())
    assert np.all(np.isfinite(obs.frame_mean_rgb))


def test_pooled_mean_falls_back_to_the_frame_mean():
    """With both patches rejected there is still a reference, just a cruder one."""
    obs = ReferenceExtractor(min_pixels=10 ** 9).extract(frame_with(), track())
    assert not obs.any_valid
    np.testing.assert_array_equal(obs.pooled_mean_rgb(), obs.frame_mean_rgb)


# -- disqualification --------------------------------------------------------


def test_a_patch_containing_a_bystander_is_rejected():
    """Background with a person in it is not background."""
    extractor = ReferenceExtractor()
    boxes = extractor.patches(frame_with(), track())
    left = boxes[extractor.patch_ids[0]]
    bystander = (float(left[0]), float(left[1]), 30.0, 30.0)

    obs = extractor.extract(frame_with(), track(), face_boxes=(bystander,))
    assert not obs.valid[0], "patch overlapping a face should be rejected"
    assert obs.valid[1], "the other side is unaffected"


def test_the_targets_own_face_never_leaks_in():
    obs = ReferenceExtractor().extract(frame_with(), track())
    # The face colour is (180, 130, 110); background is (40, 50, 60).
    assert np.all(obs.mean_rgb[obs.valid] < 100), "face pixels contaminated a patch"


def test_a_patch_off_the_edge_is_rejected():
    """A face at the frame edge leaves no room on one side."""
    obs = ReferenceExtractor().extract(frame_with(), track(bbox=(2.0, 80.0, 100.0, 130.0)))
    assert not obs.valid[0]


def test_clipped_patches_are_rejected():
    obs = ReferenceExtractor().extract(frame_with(background=(0, 0, 0)), track())
    assert not obs.valid.any()


# -- contract ----------------------------------------------------------------


def test_invalid_patches_carry_nan_not_a_substitute():
    obs = ReferenceExtractor(min_pixels=10 ** 9).extract(frame_with(), track())
    assert np.all(np.isnan(obs.mean_rgb))


def test_arrays_are_read_only():
    obs = ReferenceExtractor().extract(frame_with(), track())
    assert not obs.mean_rgb.flags.writeable
    assert not obs.valid.flags.writeable


def test_shape_mismatch_is_rejected():
    with pytest.raises(ContractError):
        ReferenceObservation(
            timestamp_s=0.0, sequence_id=0, patch_ids=("a", "b"),
            mean_rgb=np.zeros((3, 3)), valid=np.ones(2, bool),
            pixel_count=np.ones(2, np.int64), frame_mean_rgb=np.zeros(3),
        )


def test_timestamps_align_with_the_track():
    """References must line up with the ROI samples they will be regressed from."""
    obs = ReferenceExtractor().extract(frame_with(), track())
    assert obs.timestamp_s == track().timestamp_s
    assert obs.sequence_id == 11
