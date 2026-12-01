"""C3 acceptance checks: the designated target must never switch silently.

These exercise pure logic, so they run without MediaPipe or a camera.
"""

import numpy as np
import pytest

from facevitals.contracts import Validity
from facevitals.vision import (
    DesignatedTargetTracker,
    FaceDetection,
    TargetPolicy,
    iou,
)

FRAME = (640, 480)


def det(x, y, w, h):
    """A detection with a plausible landmark cloud inside its box."""
    corners = np.array(
        [[x, y], [x + w, y], [x, y + h], [x + w, y + h], [x + w / 2, y + h / 2]],
        dtype=np.float64,
    )
    return FaceDetection(bbox_xywh=(float(x), float(y), float(w), float(h)),
                         landmarks_xy=corners)


# -- iou ---------------------------------------------------------------------


def test_iou_identical_boxes_is_one():
    box = (10.0, 10.0, 50.0, 50.0)
    assert iou(box, box) == pytest.approx(1.0)


def test_iou_disjoint_boxes_is_zero():
    assert iou((0.0, 0.0, 10.0, 10.0), (100.0, 100.0, 10.0, 10.0)) == 0.0


def test_iou_half_overlap():
    a = (0.0, 0.0, 10.0, 10.0)
    b = (5.0, 0.0, 10.0, 10.0)
    # intersection 50, union 150
    assert iou(a, b) == pytest.approx(50 / 150)


# -- designation -------------------------------------------------------------


def test_designates_the_central_face_over_a_larger_edge_face():
    tracker = DesignatedTargetTracker()
    central = det(280, 200, 80, 80)        # near frame centre (320, 240)
    edge = det(0, 0, 95, 95)               # bigger, but in the corner
    update = tracker.update([edge, central], 0.0, FRAME)

    assert update.status is Validity.OK
    assert update.track.bbox_xywh == central.bbox_xywh


def test_largest_policy_ignores_position():
    tracker = DesignatedTargetTracker(policy=TargetPolicy.LARGEST)
    central = det(280, 200, 80, 80)
    edge = det(0, 0, 95, 95)
    update = tracker.update([edge, central], 0.0, FRAME)

    assert update.track.bbox_xywh == edge.bbox_xywh


def test_first_designation_reports_identity_change():
    tracker = DesignatedTargetTracker()
    update = tracker.update([det(280, 200, 80, 80)], 0.0, FRAME)
    assert update.identity_changed is True


# -- the organizer's bug: target switching -----------------------------------


def test_target_id_never_switches_when_a_bigger_bystander_appears():
    """A larger face entering frame must not steal the measurement."""
    tracker = DesignatedTargetTracker()
    subject = det(280, 200, 80, 80)

    first = tracker.update([subject], 0.0, FRAME)
    original_id = first.track.track_id

    ids, boxes = [original_id], [first.track.bbox_xywh]
    for i in range(1, 20):
        t = i / 30.0
        # The subject drifts slightly; a much larger bystander stands beside them.
        subject = det(280 + i * 0.5, 200, 80, 80)
        bystander = det(60, 150, 160, 160)
        update = tracker.update([bystander, subject], t, FRAME)
        assert update.status is Validity.OK
        assert update.identity_changed is False, f"identity changed at frame {i}"
        ids.append(update.track.track_id)
        boxes.append(update.track.bbox_xywh)

    assert set(ids) == {original_id}, "target id switched mid-sequence"
    # Every reported box must be the subject's (~80 px), never the bystander's.
    assert all(w == pytest.approx(80.0) for _, _, w, _ in boxes)


def test_faces_present_but_none_matching_does_not_adopt_a_stranger():
    tracker = DesignatedTargetTracker(max_lost_s=0.5)
    tracker.update([det(280, 200, 80, 80)], 0.0, FRAME)

    # The subject vanishes; an unrelated face is present elsewhere.
    update = tracker.update([det(10, 10, 90, 90)], 0.1, FRAME)

    assert update.track is None
    assert update.status is Validity.NO_FACE
    assert update.n_faces == 1


# -- loss and recovery -------------------------------------------------------


def test_brief_dropout_keeps_the_identity():
    tracker = DesignatedTargetTracker(max_lost_s=0.5)
    first = tracker.update([det(280, 200, 80, 80)], 0.0, FRAME)

    gap = tracker.update([], 0.2, FRAME)
    assert gap.status is Validity.NO_FACE
    assert gap.identity_changed is False

    back = tracker.update([det(282, 201, 80, 80)], 0.3, FRAME)
    assert back.track.track_id == first.track.track_id
    assert back.identity_changed is False


def test_long_dropout_reports_target_lost():
    tracker = DesignatedTargetTracker(max_lost_s=0.5)
    tracker.update([det(280, 200, 80, 80)], 0.0, FRAME)

    lost = tracker.update([], 2.0, FRAME)
    assert lost.status is Validity.TARGET_LOST
    assert lost.identity_changed is True
    assert tracker.target_id is None


def test_reappearance_after_loss_gets_a_new_identity():
    """We cannot prove the person who returned is the person who left."""
    tracker = DesignatedTargetTracker(max_lost_s=0.5)
    first = tracker.update([det(280, 200, 80, 80)], 0.0, FRAME)
    tracker.update([], 2.0, FRAME)

    again = tracker.update([det(280, 200, 80, 80)], 2.1, FRAME)
    assert again.track.track_id != first.track.track_id
    assert again.identity_changed is True


def test_no_faces_at_all_reports_no_face():
    tracker = DesignatedTargetTracker()
    update = tracker.update([], 0.0, FRAME)
    assert update.status is Validity.NO_FACE
    assert update.track is None
    assert update.n_faces == 0


def test_explicit_reset_forces_a_new_identity():
    tracker = DesignatedTargetTracker()
    first = tracker.update([det(280, 200, 80, 80)], 0.0, FRAME)
    tracker.reset()
    second = tracker.update([det(280, 200, 80, 80)], 0.1, FRAME)

    assert second.track.track_id != first.track.track_id


# -- contract conformance ----------------------------------------------------


def test_emitted_track_satisfies_the_contract():
    tracker = DesignatedTargetTracker()
    track = tracker.update([det(280, 200, 80, 80)], 0.0, FRAME).track

    assert track.is_designated_target is True
    assert 0.0 <= track.confidence <= 1.0
    assert track.landmarks_xy is not None
    assert not track.landmarks_xy.flags.writeable
    assert track.timestamp_s == 0.0
