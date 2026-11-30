"""Unit tests for VideoFileSource. Synthetic videos written by the tests; no real data."""

import tracemalloc

import cv2
import numpy as np
import pytest

from facevitals.acquisition import (
    HIGH_SPEED_FPS,
    FrameSource,
    SourceInfo,
    VideoFileSource,
    video_file,
)
from facevitals.contracts import ContractError

FPS = 30.0
W, H = 64, 48


def write_video(path, n_frames, fps=FPS, bgr=(0, 0, 255), size=(W, H)):
    """Write a lossless (FFV1) synthetic video with a constant colour per frame."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, size)
    assert writer.isOpened(), "FFV1 writer unavailable in this OpenCV build"
    frame = np.empty((size[1], size[0], 3), np.uint8)
    for i in range(n_frames):
        frame[:] = bgr
        frame[0, 0] = (i % 256, 0, 0)  # per-frame marker in the blue channel
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture
def red_video(tmp_path):
    return write_video(tmp_path / "red.avi", 90)


# ---------------------------------------------------------------- basics


def test_channel_order_is_rgb(red_video):
    with VideoFileSource(red_video) as src:
        frame = next(iter(src))
    assert tuple(frame.rgb[10, 10]) == (255, 0, 0)
    assert frame.rgb.flags.writeable is False


def test_info_from_container(red_video):
    with VideoFileSource(red_video, source_id="clip-1") as src:
        info = src.info
    assert (info.width, info.height, info.frame_count) == (W, H, 90)
    assert info.nominal_fps == pytest.approx(FPS)
    assert info.nominal_duration_s == pytest.approx(3.0)
    assert info.source_id == "clip-1" and info.codec.upper() == "FFV1"
    assert info.rotation_deg == 0 and not info.possibly_high_speed


def test_source_id_defaults_to_file_stem(red_video):
    with VideoFileSource(red_video) as src:
        assert src.info.source_id == "red"


def test_timestamps_increase_and_match_container(red_video):
    with VideoFileSource(red_video) as src:
        frames = list(src)
        stats = src.stats
    ts = np.array([f.timestamp_s for f in frames])
    assert len(frames) == 90
    assert np.all(np.diff(ts) > 0)
    np.testing.assert_allclose(ts, np.arange(90) / FPS, atol=1e-6)
    assert [f.sequence_id for f in frames] == list(range(90))
    assert [int(f.rgb[0, 0, 2]) for f in frames[:5]] == [0, 1, 2, 3, 4]  # marker, not reordered
    assert stats.frames_yielded == stats.frames_decoded == 90
    assert stats.measured_fps == pytest.approx(FPS)
    assert stats.gaps == 0 and stats.skipped_non_increasing == 0
    assert stats.max_interval_s == pytest.approx(1 / FPS)


def test_start_end_window(red_video):
    with VideoFileSource(red_video, start_s=1.0, end_s=2.0) as src:
        frames = list(src)
    ts = [f.timestamp_s for f in frames]
    assert len(frames) == 30
    assert ts[0] == pytest.approx(1.0) and ts[-1] < 2.0
    assert frames[0].sequence_id == 30  # decode index preserved


@pytest.mark.parametrize("start,end", [(2.0, 1.0), (1.0, 1.0)])
def test_rejects_reversed_window(red_video, start, end):
    with pytest.raises(ValueError):
        VideoFileSource(red_video, start_s=start, end_s=end)


def test_missing_file(tmp_path):
    with pytest.raises(FileNotFoundError):
        VideoFileSource(tmp_path / "nope.mp4")


def test_corrupt_file(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video at all" * 100)
    with pytest.raises(ContractError):
        VideoFileSource(bad)


def test_scan_matches_frames(tmp_path):
    path = write_video(tmp_path / "v.avi", 45)
    with VideoFileSource(path) as a:
        n = sum(1 for _ in a)
        fa = a.stats
    with VideoFileSource(path) as b:
        fb = b.scan()
    assert n == fb.frames_yielded == 45
    assert fb.measured_fps == pytest.approx(fa.measured_fps)
    assert fb.min_interval_s == pytest.approx(1 / FPS)


def test_implements_frame_source_protocol(red_video):
    with VideoFileSource(red_video) as src:
        assert isinstance(src, FrameSource)


def test_single_pass_and_closed(red_video):
    src = VideoFileSource(red_video)
    list(src)
    with pytest.raises(RuntimeError):
        list(src)


def test_memory_stays_bounded(tmp_path):
    path = write_video(tmp_path / "long.avi", 600, size=(320, 240))
    tracemalloc.start()
    with VideoFileSource(path) as src:
        for i, _ in enumerate(src):
            if i == 50:
                tracemalloc.reset_peak()
                base, _ = tracemalloc.get_traced_memory()
        _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    assert src.stats.frames_yielded == 600
    assert peak - base < 2 * 320 * 240 * 3 * 4  # a few frames' worth, not 550 frames


def test_high_speed_flag():
    info = SourceInfo("x", "x", "hevc", 1920, 1080, 240.0, 100, 0)
    assert info.possibly_high_speed and HIGH_SPEED_FPS < 240


# ---------------------------------------------------------------- timing faults (fake capture)


class FakeCapture:
    """Minimal stand-in for cv2.VideoCapture replaying given timestamps (ms)."""

    def __init__(self, ts_ms, fps=30.0, fail_retrieve=()):
        self._ts = list(ts_ms)
        self._i = -1
        self._fps = fps
        self._fail = set(fail_retrieve)

    def isOpened(self):
        return True

    def set(self, *args):
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_POS_MSEC: self._ts[self._i] if self._i >= 0 else 0.0,
            cv2.CAP_PROP_FPS: self._fps,
            cv2.CAP_PROP_FRAME_COUNT: len(self._ts),
            cv2.CAP_PROP_FRAME_WIDTH: W,
            cv2.CAP_PROP_FRAME_HEIGHT: H,
        }.get(prop, 0.0)

    def grab(self):
        self._i += 1
        return self._i < len(self._ts)

    def retrieve(self):
        if self._i in self._fail:
            return False, None
        return True, np.zeros((H, W, 3), np.uint8)

    def release(self):
        pass


def fake_source(monkeypatch, tmp_path, ts_ms, **kw):
    monkeypatch.setattr(video_file.cv2, "VideoCapture", lambda _: FakeCapture(ts_ms, **kw))
    path = tmp_path / "fake.mp4"
    path.write_bytes(b"x")
    return VideoFileSource(path)


def test_non_increasing_timestamps_are_skipped_and_counted(monkeypatch, tmp_path):
    src = fake_source(monkeypatch, tmp_path, [0.0, 33.3, 33.3, 20.0, 66.7, float("nan"), 100.0])
    frames = list(src)
    assert [f.sequence_id for f in frames] == [0, 1, 4, 6]
    assert src.stats.skipped_non_increasing == 3
    assert src.stats.frames_decoded == 7


def test_gaps_and_variable_intervals_are_reported_not_repaired(monkeypatch, tmp_path):
    ts = [0.0, 33.3, 66.7, 200.0, 233.3]  # one 133 ms hole at nominal 30 fps
    src = fake_source(monkeypatch, tmp_path, ts)
    frames = list(src)
    np.testing.assert_allclose([f.timestamp_s for f in frames], np.array(ts) / 1000)
    assert src.stats.gaps == 1
    assert src.stats.max_interval_s == pytest.approx(0.1333, abs=1e-3)
    assert src.stats.measured_fps == pytest.approx(4 / 0.2333, rel=1e-3)


def test_negative_first_timestamp_kept_as_decoded(monkeypatch, tmp_path):
    src = fake_source(monkeypatch, tmp_path, [-1.667, 33.333, 66.667])
    assert next(iter(src)).timestamp_s == pytest.approx(-0.001667)


def test_retrieve_failure_skipped_and_counted(monkeypatch, tmp_path):
    src = fake_source(monkeypatch, tmp_path, [0.0, 33.3, 66.7], fail_retrieve={1})
    assert [f.sequence_id for f in src] == [0, 2]
    assert src.stats.skipped_retrieve_failed == 1
