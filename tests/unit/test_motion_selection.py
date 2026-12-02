"""Motion measurement and calmest-window selection (de Haan & Jeanne eq. 17)."""

import numpy as np
import pytest

from facevitals.buffer import RoiRingBuffer
from facevitals.contracts import ROI_ORDER, RoiObservation
from facevitals.quality import landmark_motion, motion_series
from facevitals.vision import DesignatedTargetTracker, FaceDetection

K = len(ROI_ORDER)


def mesh(offset=(0.0, 0.0), n=20, jitter=0.0, seed=0):
    rng = np.random.default_rng(seed)
    base = np.stack([np.linspace(100, 200, n), np.linspace(100, 160, n)], axis=1)
    return base + np.asarray(offset) + rng.normal(0, jitter, (n, 2))


def observation(t, motion, target_id=1):
    return RoiObservation(
        target_id=target_id, timestamp_s=t, sequence_id=int(t * 30),
        roi_ids=ROI_ORDER, mean_rgb=np.full((K, 3), 120.0),
        spatial_std_rgb=np.full((K, 3), 4.0),
        valid_pixel_count=np.full(K, 500, dtype=np.int64),
        visibility=np.ones(K), valid=np.ones(K, bool), motion_px=motion,
    )


# -- the motion metric -------------------------------------------------------


def test_a_pure_translation_reads_as_its_own_distance():
    assert landmark_motion(mesh(), mesh((3.0, 4.0))) == pytest.approx(5.0)


def test_no_movement_reads_as_zero():
    assert landmark_motion(mesh(), mesh()) == pytest.approx(0.0)


def test_the_first_frame_has_no_motion_rather_than_zero():
    """Zero would look like perfect stillness; None says 'not measured'."""
    assert landmark_motion(None, mesh()) is None
    assert motion_series([mesh(), mesh((1.0, 0.0))])[0] is None


def test_a_few_jumping_landmarks_do_not_dominate():
    """The mesh refits around a blink; that is not whole-head motion."""
    current = mesh()
    current[:2] += 60.0  # two landmarks fly off
    assert landmark_motion(mesh(), current) == pytest.approx(0.0, abs=1e-9)


def test_normalising_by_face_width_makes_clips_comparable():
    near = landmark_motion(mesh(), mesh((4.0, 0.0)), face_width=200.0)
    assert near == pytest.approx(0.02)


def test_mismatched_shapes_return_none():
    assert landmark_motion(mesh(n=20), mesh(n=10)) is None


def test_motion_series_matches_the_input_length():
    frames = [mesh(), mesh((1.0, 0.0)), mesh((2.0, 0.0))]
    series = motion_series(frames)
    assert len(series) == 3
    assert series[1] == pytest.approx(1.0)


# -- the tracker reports it --------------------------------------------------


def detection(x, y, landmarks):
    return FaceDetection(bbox_xywh=(x, y, 100.0, 120.0), landmarks_xy=landmarks)


def test_tracker_reports_motion_between_frames():
    tracker = DesignatedTargetTracker()
    first = tracker.update([detection(100, 100, mesh())], 0.0, (640, 480))
    second = tracker.update([detection(103, 104, mesh((3.0, 4.0)))], 0.03, (640, 480))

    assert first.motion_px is None, "nothing to compare on the first frame"
    # normalised by the 100 px face width
    assert second.motion_px == pytest.approx(0.05)


def test_motion_is_not_reported_across_an_identity_change():
    """Displacement between two different people is not motion."""
    tracker = DesignatedTargetTracker(max_lost_s=0.1)
    tracker.update([detection(100, 100, mesh())], 0.0, (640, 480))
    tracker.update([], 5.0, (640, 480))                       # target lost
    again = tracker.update([detection(300, 300, mesh((200.0, 200.0)))], 5.1, (640, 480))

    assert again.identity_changed
    assert again.motion_px is None


# -- calmest-window selection ------------------------------------------------


def calm_then_busy_buffer():
    """20 s at 30 fps, calm only between 6.67 s and 13.33 s."""
    buffer = RoiRingBuffer(window_s=30.0, max_gap_s=0.5)
    for i in range(600):
        buffer.append(observation(i / 30.0, 0.4 if 200 <= i < 400 else 6.0))
    return buffer


def test_selection_finds_the_calm_stretch():
    window = calm_then_busy_buffer().calmest_window(5.0)
    assert window.timestamps_s[0] == pytest.approx(6.77, abs=0.3)
    assert window.duration_s == pytest.approx(5.0, abs=0.05)


def test_selection_returns_the_length_asked_for():
    for requested in (3.0, 5.0, 6.0):
        window = calm_then_busy_buffer().calmest_window(requested)
        assert window.duration_s == pytest.approx(requested, abs=0.05)


def test_a_longer_request_than_the_calm_stretch_still_centres_on_it():
    window = calm_then_busy_buffer().calmest_window(8.0)
    assert 4.0 < window.timestamps_s[0] < 7.0


def test_selection_differs_from_taking_the_whole_buffer():
    buffer = calm_then_busy_buffer()
    assert buffer.window().duration_s > buffer.calmest_window(5.0).duration_s


def test_without_motion_data_it_falls_back_rather_than_guessing():
    """An arbitrary stretch must not be presented as the calmest one."""
    buffer = RoiRingBuffer(window_s=30.0, max_gap_s=0.5)
    for i in range(300):
        buffer.append(observation(i / 30.0, None))
    window = buffer.calmest_window(5.0)
    assert window is not None
    assert window.n_samples == 300, "should return everything, not a chosen slice"


def test_require_full_refuses_a_buffer_that_is_too_short():
    buffer = RoiRingBuffer(window_s=30.0, max_gap_s=0.5)
    for i in range(60):
        buffer.append(observation(i / 30.0, 1.0))
    assert buffer.calmest_window(10.0, require_full=True) is None
    assert buffer.calmest_window(10.0, require_full=False) is not None


def test_motion_summary_reports_what_was_measured():
    summary = calm_then_busy_buffer().motion_summary()
    assert summary["n"] == 600
    assert summary["median"] == pytest.approx(6.0)


def test_motion_summary_is_empty_when_nothing_was_measured():
    buffer = RoiRingBuffer()
    buffer.append(observation(0.0, None))
    assert buffer.motion_summary()["n"] == 0
