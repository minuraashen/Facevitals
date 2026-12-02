"""Cached traces: the round trip has to be exact, and carry nothing identifying."""

import numpy as np
import pytest

from facevitals.contracts import ROI_ORDER, RoiId
from facevitals.io import Trace, load_trace, save_trace, trace_paths

K = len(ROI_ORDER)
T = 120


def make_trace(video_id="S_N1_Resting", with_motion=True, with_background=True):
    rng = np.random.default_rng(0)
    t = np.arange(T) / 20.0
    mean = 120.0 + rng.normal(0, 2, (T, K, 3))
    valid = np.ones((T, K), bool)
    valid[10:15, 0] = False
    mean[~valid] = np.nan
    motion = np.full(T, np.nan) if not with_motion else np.abs(rng.normal(1, 0.2, T))
    motion[0] = np.nan
    background = (np.full((T, 3), np.nan) if not with_background
                  else 90.0 + rng.normal(0, 1, (T, 3)))
    return Trace(
        video_id=video_id, roi_ids=ROI_ORDER, timestamps_s=t, mean_rgb=mean,
        valid=valid, motion_px=motion, background_rgb=background,
        meta={"subject_id": "N1", "cohort": "N", "protocol": "Resting",
              "lighting": "unspecified", "skin_tone": "Dark", "age": 69.0,
              "reference_pr": 104.0, "frames_tracked": T},
    )


# -- round trip --------------------------------------------------------------


def test_values_survive_the_round_trip_exactly(tmp_path):
    original = make_trace()
    restored = load_trace(save_trace(tmp_path / "t.npz", original))

    np.testing.assert_array_equal(restored.timestamps_s, original.timestamps_s)
    np.testing.assert_array_equal(restored.valid, original.valid)
    np.testing.assert_array_equal(restored.mean_rgb, original.mean_rgb)
    np.testing.assert_array_equal(restored.background_rgb, original.background_rgb)


def test_nan_stays_nan_rather_than_becoming_a_number(tmp_path):
    """An invalid sample that reloads as zero would be measured as black skin."""
    restored = load_trace(save_trace(tmp_path / "t.npz", make_trace()))
    assert np.isnan(restored.mean_rgb[10:15, 0]).all()
    assert np.isnan(restored.motion_px[0])


def test_metadata_survives(tmp_path):
    restored = load_trace(save_trace(tmp_path / "t.npz", make_trace()))
    assert restored.meta["subject_id"] == "N1"
    assert restored.reference_pr == pytest.approx(104.0)
    assert restored.meta["skin_tone"] == "Dark"


def test_roi_identities_survive(tmp_path):
    restored = load_trace(save_trace(tmp_path / "t.npz", make_trace()))
    assert restored.roi_ids == ROI_ORDER
    assert all(isinstance(r, RoiId) for r in restored.roi_ids)


def test_a_future_format_is_refused_not_misread(tmp_path):
    path = save_trace(tmp_path / "t.npz", make_trace())
    data = dict(np.load(path, allow_pickle=True))
    data["format_version"] = np.array(99)
    np.savez_compressed(path, **data)
    with pytest.raises(ValueError, match="trace format"):
        load_trace(path)


# -- nothing identifying -----------------------------------------------------


def test_no_identifying_fields_are_stored(tmp_path):
    """Names, wards and diagnoses must not reach a cache file."""
    restored = load_trace(save_trace(tmp_path / "t.npz", make_trace()))
    forbidden = {"name", "ward", "health issues", "video link", "gender"}
    assert not {k.lower() for k in restored.meta} & forbidden


# -- rebuilding the pipeline -------------------------------------------------


def test_observations_rebuild_the_per_frame_records(tmp_path):
    restored = load_trace(save_trace(tmp_path / "t.npz", make_trace()))
    observations = restored.observations()

    assert len(observations) == T
    assert observations[0].roi_ids == ROI_ORDER
    assert observations[0].timestamp_s == pytest.approx(0.0)
    np.testing.assert_array_equal(observations[12].valid, restored.valid[12])


def test_rebuilt_observations_feed_the_buffer(tmp_path):
    from facevitals.buffer import RoiRingBuffer

    restored = load_trace(save_trace(tmp_path / "t.npz", make_trace()))
    buffer = RoiRingBuffer(window_s=30.0, max_gap_s=0.5)
    for observation in restored.observations():
        buffer.append(observation)

    window = buffer.window()
    assert window.n_samples == T
    assert window.effective_fps == pytest.approx(20.0, rel=0.01)


def test_motion_survives_so_selection_still_works(tmp_path):
    from facevitals.buffer import RoiRingBuffer

    restored = load_trace(save_trace(tmp_path / "t.npz", make_trace()))
    buffer = RoiRingBuffer(window_s=30.0, max_gap_s=0.5)
    for observation in restored.observations():
        buffer.append(observation)
    assert buffer.motion_summary()["n"] == T - 1  # the first frame has none
    assert buffer.calmest_window(2.0) is not None


def test_a_trace_without_motion_still_loads(tmp_path):
    restored = load_trace(save_trace(tmp_path / "t.npz",
                                     make_trace(with_motion=False)))
    assert all(o.motion_px is None for o in restored.observations())


def test_effective_fps_is_measured_from_the_timestamps(tmp_path):
    restored = load_trace(save_trace(tmp_path / "t.npz", make_trace()))
    assert restored.effective_fps == pytest.approx(20.0, rel=0.01)


def test_trace_paths_lists_a_directory(tmp_path):
    for name in ("b", "a", "c"):
        save_trace(tmp_path / f"{name}.npz", make_trace(video_id=name))
    assert [p.stem for p in trace_paths(tmp_path)] == ["a", "b", "c"]
