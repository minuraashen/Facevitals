"""Acceptance checks for frame sources (docs/ROUND1_WORKPLAN.md section 1).

Covers the two failures that would corrupt every downstream result silently:
a swapped colour channel, and timestamps taken from the frame index instead of
the container.
"""

import numpy as np
import pytest

from facevitals.acquisition import VideoFileSource

cv2 = pytest.importorskip("cv2", reason="OpenCV is required for frame sources")


FPS = 30.0
N_FRAMES = 24
WIDTH, HEIGHT = 64, 48


def _write_clip(path, n_frames=N_FRAMES, fps=FPS):
    """Write a clip whose frame *i* is the uniform BGR colour (i, 2i, 3i).

    Uses a lossless-ish codec so the decoded values stay close to what we wrote.
    """
    writer = cv2.VideoWriter(
        str(path),
        cv2.VideoWriter_fourcc(*"FFV1"),
        fps,
        (WIDTH, HEIGHT),
    )
    if not writer.isOpened():  # pragma: no cover - codec availability varies
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (WIDTH, HEIGHT)
        )
    if not writer.isOpened():  # pragma: no cover
        pytest.skip("No usable VideoWriter codec available")

    for i in range(n_frames):
        bgr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        bgr[:, :, 0] = i          # blue
        bgr[:, :, 1] = 2 * i      # green
        bgr[:, :, 2] = 3 * i      # red
        writer.write(bgr)
    writer.release()
    return path


@pytest.fixture
def clip(tmp_path):
    return _write_clip(tmp_path / "clip.avi")


def test_frames_are_rgb_not_bgr(clip):
    """Channel order is the classic silent killer: red and blue must not swap."""
    with VideoFileSource(clip) as source:
        frames = list(source.frames())

    assert frames, "decoded no frames"
    # Frame 5 was written as BGR (5, 10, 15); as RGB it must read (15, 10, 5).
    rgb = frames[5].rgb
    red, green, blue = (int(np.median(rgb[:, :, c])) for c in range(3))
    assert red > blue, f"red ({red}) should exceed blue ({blue}); channels look swapped"
    assert green == pytest.approx(10, abs=3)


def test_timestamps_are_strictly_increasing(clip):
    with VideoFileSource(clip) as source:
        timestamps = [f.timestamp_s for f in source.frames()]

    assert len(timestamps) >= 2
    assert np.all(np.diff(timestamps) > 0), "timestamps must strictly increase"
    assert timestamps[0] == pytest.approx(0.0, abs=1e-6)


def test_effective_fps_matches_the_written_rate(clip):
    with VideoFileSource(clip) as source:
        list(source.frames())
        report = source.timing_report()

    assert report.frames_emitted >= N_FRAMES - 1
    assert report.effective_fps == pytest.approx(FPS, rel=0.05)
    assert report.max_gap_s == pytest.approx(1.0 / FPS, rel=0.2)


def test_timing_report_flags_nominal_fallback(clip):
    """A clean clip must report measured timing, not a nominal-spacing fallback."""
    with VideoFileSource(clip) as source:
        list(source.frames())
        report = source.timing_report()

    assert report.uses_measured_timestamps, (
        f"expected container PTS for every frame, "
        f"got {report.nominal_fallbacks} fallbacks"
    )
    assert report.decode_failures == 0


def test_sequence_ids_are_contiguous_from_zero(clip):
    with VideoFileSource(clip) as source:
        ids = [f.sequence_id for f in source.frames()]

    assert ids == list(range(len(ids)))


def test_frames_carry_timestamp_provenance(clip):
    with VideoFileSource(clip) as source:
        frame = next(iter(source.frames()))

    assert frame.metadata["timestamp_source"] in {"container_pts", "nominal_fps"}
    assert frame.source_id == clip.name


def test_max_frames_stops_early(clip):
    with VideoFileSource(clip, max_frames=5) as source:
        assert len(list(source.frames())) == 5


def test_missing_file_raises():
    with pytest.raises(FileNotFoundError):
        VideoFileSource("does_not_exist_anywhere.mp4")


def test_frame_dimensions_match_the_clip(clip):
    with VideoFileSource(clip) as source:
        frame = next(iter(source.frames()))

    assert (frame.height, frame.width) == (HEIGHT, WIDTH)
    assert frame.rgb.dtype == np.uint8
    assert not frame.rgb.flags.writeable, "raw frame data must be read-only"
