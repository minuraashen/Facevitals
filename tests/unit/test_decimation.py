"""Frame-rate decimation, which is both a cost control and the C5 condition."""

import numpy as np
import pytest

from facevitals.acquisition import VideoFileSource
from facevitals.contracts import Frame
from facevitals.roi import ReferenceExtractor

cv2 = pytest.importorskip("cv2", reason="OpenCV is required for frame sources")

FPS = 30.0
N_FRAMES = 90
WIDTH, HEIGHT = 64, 48


@pytest.fixture
def clip(tmp_path):
    path = tmp_path / "clip.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"),
                             FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():  # pragma: no cover
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"),
                                 FPS, (WIDTH, HEIGHT))
    if not writer.isOpened():  # pragma: no cover
        pytest.skip("no usable VideoWriter codec")
    for i in range(N_FRAMES):
        frame = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        frame[:] = i
        writer.write(frame)
    writer.release()
    return path


def test_no_target_emits_everything():
    pass  # covered by test_video_source; kept here for symmetry of intent


@pytest.mark.parametrize(("target", "expected"), [(10.0, 30), (15.0, 45), (5.0, 15)])
def test_decimation_hits_the_requested_rate(clip, target, expected):
    source = VideoFileSource(clip, target_fps=target)
    emitted = sum(1 for _ in source.frames())
    assert emitted == pytest.approx(expected, abs=1)


def test_the_reported_rate_is_the_emitted_rate_not_the_decoded_one(clip):
    """Otherwise everything downstream is told the wrong sampling rate."""
    source = VideoFileSource(clip, target_fps=10.0)
    list(source.frames())
    assert source.timing_report().effective_fps == pytest.approx(10.0, rel=0.05)


def test_the_span_of_the_clip_is_preserved(clip):
    """Decimation thins the samples; it must not shorten the recording."""
    full = VideoFileSource(clip)
    list(full.frames())
    thin = VideoFileSource(clip, target_fps=10.0)
    list(thin.frames())
    assert thin.timing_report().duration_s == pytest.approx(
        full.timing_report().duration_s, abs=0.15)


def test_timestamps_stay_the_containers_own(clip):
    """Real presentation times, not a synthesised 10 fps grid."""
    source = VideoFileSource(clip, target_fps=10.0)
    stamps = [f.timestamp_s for f in source.frames()]
    assert np.all(np.diff(stamps) > 0)
    # 30 fps decimated by 3 gives 0.1 s steps built from real 1/30 s ticks
    assert np.allclose(np.diff(stamps), 0.1, atol=0.01)


def test_skipped_frames_are_counted(clip):
    source = VideoFileSource(clip, target_fps=10.0)
    emitted = sum(1 for _ in source.frames())
    assert emitted + source.frames_skipped == N_FRAMES


def test_a_target_above_the_source_rate_changes_nothing(clip):
    source = VideoFileSource(clip, target_fps=60.0)
    assert sum(1 for _ in source.frames()) == N_FRAMES
    assert source.frames_skipped == 0


# -- the cheaper whole-frame mean -------------------------------------------


def test_subsampled_frame_mean_matches_the_full_one():
    """1/64 of the pixels, for a mean that is used as a drift reference."""
    rng = np.random.default_rng(0)
    rgb = np.clip(rng.normal(130, 25, (480, 848, 3)), 0, 255).astype(np.uint8)
    frame = Frame(rgb, 0.0, 0, "synthetic")

    from facevitals.contracts import FaceTrack
    track = FaceTrack(1, 0.0, (300.0, 150.0, 120.0, 150.0), 1.0, True,
                      landmarks_xy=np.zeros((5, 2)))

    exact = ReferenceExtractor(frame_mean_stride=1).extract(frame, track)
    cheap = ReferenceExtractor(frame_mean_stride=8).extract(frame, track)
    # Far closer than the drift it is there to measure.
    np.testing.assert_allclose(cheap.frame_mean_rgb, exact.frame_mean_rgb, atol=1.0)


def test_stride_is_at_least_one():
    assert ReferenceExtractor(frame_mean_stride=0).frame_mean_stride == 1
