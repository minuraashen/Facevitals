"""Unit tests for data contracts. Synthetic values only; no clinical meaning."""

import numpy as np
import pytest

from facevitals.contracts import (
    ROI_ORDER,
    ContractError,
    FaceTrack,
    Frame,
    RoiId,
    RoiObservation,
    SignalWindow,
    Validity,
    VitalParameter,
    VitalResult,
    WaveformCandidate,
)


def make_obs(t, target_id=1, valid=(True, True, True), seq=0):
    k = len(ROI_ORDER)
    mean = np.tile([150.0, 100.0, 80.0], (k, 1))
    std = np.full((k, 3), 5.0)
    return RoiObservation(
        target_id=target_id,
        timestamp_s=t,
        sequence_id=seq,
        roi_ids=ROI_ORDER,
        mean_rgb=mean,
        spatial_std_rgb=std,
        valid_pixel_count=[400, 200, 200],
        visibility=[1.0, 0.9, 0.9],
        valid=valid,
    )


# ---------------------------------------------------------------- Frame


def test_frame_from_bgr_reorders_channels():
    bgr = np.zeros((4, 5, 3), dtype=np.uint8)
    bgr[..., 0] = 10  # blue
    bgr[..., 2] = 200  # red
    frame = Frame.from_bgr(bgr, 0.0, 0, "test")
    assert frame.rgb[0, 0, 0] == 200 and frame.rgb[0, 0, 2] == 10
    assert (frame.height, frame.width) == (4, 5)


def test_frame_is_read_only():
    frame = Frame(np.zeros((2, 2, 3), np.uint8), 0.0, 0, "test")
    with pytest.raises(ValueError):
        frame.rgb[0, 0, 0] = 1


@pytest.mark.parametrize(
    "arr",
    [np.zeros((2, 2, 3), np.float32), np.zeros((2, 2), np.uint8), np.zeros((0, 2, 3), np.uint8)],
)
def test_frame_rejects_bad_arrays(arr):
    with pytest.raises(ContractError):
        Frame(arr, 0.0, 0, "test")


def test_frame_rejects_nan_timestamp():
    with pytest.raises(ContractError):
        Frame(np.zeros((2, 2, 3), np.uint8), float("nan"), 0, "test")


# ---------------------------------------------------------------- FaceTrack


def test_face_track_validates_bbox_and_landmarks():
    track = FaceTrack(3, 1.0, (10, 20, 30, 40), 0.9, True, np.zeros((478, 2)), "mediapipe_478")
    assert track.landmarks_xy.shape == (478, 2) and track.landmark_scheme == "mediapipe_478"
    with pytest.raises(ContractError):  # landmarks without a scheme cannot be interpreted
        FaceTrack(3, 1.0, (10, 20, 30, 40), 0.9, True, np.zeros((478, 2)))
    with pytest.raises(ContractError):
        FaceTrack(3, 1.0, (10, 20, 0, 40), 0.9, True)
    with pytest.raises(ContractError):
        FaceTrack(3, 1.0, (10, 20, 30, 40), 1.5, True)


# ---------------------------------------------------------------- RoiObservation


def test_roi_observation_preserves_raw_values_read_only():
    obs = make_obs(0.0)
    np.testing.assert_allclose(obs.mean_rgb[0], [150.0, 100.0, 80.0])
    with pytest.raises(ValueError):
        obs.mean_rgb[0, 0] = 0.0


def test_roi_observation_does_not_alias_caller_array():
    mean = np.tile([150.0, 100.0, 80.0], (3, 1))
    obs = RoiObservation(1, 0.0, 0, ROI_ORDER, mean, np.ones((3, 3)), [1, 1, 1], [1, 1, 1], [1, 1, 1])
    mean[0, 0] = 0.0
    assert obs.mean_rgb[0, 0] == 150.0


def test_invalid_roi_statistics_become_nan():
    obs = make_obs(0.0, valid=(True, False, True))
    assert np.all(np.isnan(obs.mean_rgb[1])) and np.all(np.isnan(obs.spatial_std_rgb[1]))
    assert np.all(np.isfinite(obs.mean_rgb[0]))


def test_roi_observation_rejects_shape_and_range_errors():
    with pytest.raises(ContractError):
        RoiObservation(1, 0.0, 0, ROI_ORDER, np.ones((2, 3)), np.ones((3, 3)), [1] * 3, [1] * 3, [1] * 3)
    with pytest.raises(ContractError):  # valid ROI with zero pixels
        RoiObservation(1, 0.0, 0, ROI_ORDER, np.ones((3, 3)), np.ones((3, 3)), [0, 1, 1], [1] * 3, [1] * 3)
    with pytest.raises(ContractError):  # mean outside 8-bit range
        RoiObservation(1, 0.0, 0, ROI_ORDER, np.full((3, 3), 300.0), np.ones((3, 3)), [1] * 3, [1] * 3, [1] * 3)
    with pytest.raises(ContractError):  # duplicate ROI ids
        RoiObservation(
            1, 0.0, 0, (RoiId.FOREHEAD,) * 3, np.ones((3, 3)), np.ones((3, 3)), [1] * 3, [1] * 3, [1] * 3
        )


# ---------------------------------------------------------------- SignalWindow


def test_window_from_observations_and_sampling_rate():
    fps = 30.0
    obs = [make_obs(i / fps, seq=i) for i in range(90)]
    win = SignalWindow.from_observations(obs)
    assert win.mean_rgb.shape == (90, 3, 3)
    assert win.effective_fps == pytest.approx(fps)
    assert win.duration_s == pytest.approx(89 / fps)
    assert win.roi_index(RoiId.LEFT_CHEEK) == 1


def test_window_rejects_target_switch():
    obs = [make_obs(0.0, target_id=1), make_obs(0.1, target_id=2)]
    with pytest.raises(ContractError, match="target switch"):
        SignalWindow.from_observations(obs)


@pytest.mark.parametrize("ts", [[0.0, 0.0], [0.1, 0.0], [0.0, float("nan")]])
def test_window_rejects_non_increasing_timestamps(ts):
    with pytest.raises(ContractError):
        SignalWindow(1, ROI_ORDER, ts, np.ones((2, 3, 3)), np.ones((2, 3), bool))


def test_window_carries_std_visibility_motion():
    obs = [make_obs(i / 30, seq=i) for i in range(5)]
    win = SignalWindow.from_observations(obs)
    assert win.spatial_std_rgb.shape == (5, 3, 3) and win.visibility.shape == (5, 3)
    assert win.motion_px.shape == (5,) and not win.motion_px.flags.writeable
    with pytest.raises(ContractError, match="visibility"):
        SignalWindow(1, ROI_ORDER, [0.0, 0.1], np.ones((2, 3, 3)), np.ones((2, 3), bool), visibility=np.ones((3, 3)))
    with pytest.raises(ContractError, match="visibility"):
        SignalWindow(1, ROI_ORDER, [0.0, 0.1], np.ones((2, 3, 3)), np.ones((2, 3), bool),
                     visibility=np.full((2, 3), 1.5))


def test_window_reports_max_gap():
    ts = [0.0, 0.1, 0.2, 1.2]
    win = SignalWindow(1, ROI_ORDER, ts, np.ones((4, 3, 3)), np.ones((4, 3), bool))
    assert win.max_gap_s == pytest.approx(1.0)


# ---------------------------------------------------------------- WaveformCandidate


def test_waveform_allows_nan_only_where_invalid():
    WaveformCandidate(1, "pos", ROI_ORDER, [0, 1, 2], [0.1, np.nan, 0.3], [True, False, True])
    with pytest.raises(ContractError):
        WaveformCandidate(1, "pos", ROI_ORDER, [0, 1, 2], [0.1, np.nan, 0.3], [True, True, True])


# ---------------------------------------------------------------- VitalResult


def hr(value, validity, start=0.0, end=20.0, out=20.0):
    return VitalResult(VitalParameter.HR, value, 1, start, end, out, validity, "pos", "test")


def test_valid_result_requires_value_and_has_units():
    res = hr(72.0, Validity.OK)
    assert res.is_valid and res.unit == "bpm"
    with pytest.raises(ContractError):
        hr(None, Validity.OK)


@pytest.mark.parametrize("validity", [v for v in Validity if v is not Validity.OK])
def test_invalid_result_never_carries_value(validity):
    assert hr(None, validity).value is None
    with pytest.raises(ContractError):
        hr(72.0, validity)


def test_result_rejects_look_ahead_and_reversed_window():
    with pytest.raises(ContractError):
        hr(72.0, Validity.OK, out=19.0)
    with pytest.raises(ContractError):
        hr(72.0, Validity.OK, start=21.0)
