"""Unit tests for CameraSource with a fake device and fake clock (no real camera used)."""

import cv2
import numpy as np
import pytest

from facevitals.acquisition import CameraSource, FrameSource, camera
from facevitals.contracts import ContractError

W, H = 32, 24


class FakeDevice:
    """Stand-in for cv2.VideoCapture on a camera. ``grabs`` lists grab() results in order."""

    def __init__(self, grabs, fps=30.0, opened=True, fail_retrieve=()):
        self._grabs = list(grabs)
        self._i = -1
        self._fps = fps
        self._opened = opened
        self._fail = set(fail_retrieve)
        self.set_calls = {}
        self.released = False

    def isOpened(self):
        return self._opened

    def set(self, prop, value):
        self.set_calls[prop] = value
        return True

    def get(self, prop):
        return {
            cv2.CAP_PROP_FPS: self._fps,
            cv2.CAP_PROP_FRAME_WIDTH: W,
            cv2.CAP_PROP_FRAME_HEIGHT: H,
        }.get(prop, 0.0)

    def grab(self):
        self._i += 1
        return self._i < len(self._grabs) and self._grabs[self._i]

    def retrieve(self):
        if self._i in self._fail:
            return False, None
        bgr = np.zeros((H, W, 3), np.uint8)
        bgr[..., 2] = 255  # red in BGR
        return True, bgr

    def release(self):
        self.released = True


class FakeClock:
    def __init__(self, times):
        self._times = iter(times)

    def __call__(self):
        return next(self._times)


def make(monkeypatch, device, times, **kw):
    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda *a: device)
    return CameraSource(0, clock=FakeClock(times), **kw)


def test_rgb_frames_with_relative_monotonic_timestamps(monkeypatch):
    dev = FakeDevice([True] * 4)
    cam = make(monkeypatch, dev, [100.0, 100.033, 100.067, 100.1], max_frames=4)
    frames = list(cam)
    assert tuple(frames[0].rgb[0, 0]) == (255, 0, 0)
    np.testing.assert_allclose([f.timestamp_s for f in frames], [0, 0.033, 0.067, 0.1], atol=1e-9)
    assert [f.sequence_id for f in frames] == [0, 1, 2, 3]
    assert frames[0].source_id == "camera0"
    assert cam.stop_reason == "max_frames" and dev.released
    assert cam.stats.measured_fps == pytest.approx(30.0)


def test_requested_settings_are_hints_and_info_reports_device(monkeypatch):
    dev = FakeDevice([])
    cam = make(monkeypatch, dev, [], width=1280, height=720, fps=30)
    assert dev.set_calls[cv2.CAP_PROP_FRAME_WIDTH] == 1280
    assert dev.set_calls[cv2.CAP_PROP_FPS] == 30
    assert (cam.info.width, cam.info.height) == (W, H)  # what the device reports
    assert cam.info.path == "camera:0" and cam.info.frame_count == 0
    assert isinstance(cam, FrameSource)
    cam.close()


def test_duration_limit(monkeypatch):
    cam = make(monkeypatch, FakeDevice([True] * 10), [0.0, 0.5, 1.0, 1.5, 2.0], duration_s=1.2)
    assert [f.timestamp_s for f in cam] == [0.0, 0.5, 1.0]
    assert cam.stop_reason == "duration"


def test_device_failure_after_consecutive_failed_grabs(monkeypatch):
    dev = FakeDevice([True, False, True, False, False, False, True])
    cam = make(monkeypatch, dev, [0.0, 0.033], max_consecutive_failures=3)
    assert len(list(cam)) == 2  # a single failure is tolerated, three in a row stop
    assert cam.stop_reason == "device_failure"


def test_stop_request(monkeypatch):
    cam = make(monkeypatch, FakeDevice([True] * 10), [0.0, 0.033, 0.067, 0.1])
    got = []
    for f in cam:
        got.append(f)
        if len(got) == 2:
            cam.stop()
    assert len(got) == 2 and cam.stop_reason == "stopped"


def test_gaps_reported_not_repaired(monkeypatch):
    cam = make(monkeypatch, FakeDevice([True] * 4), [0.0, 0.033, 0.2, 0.233], max_frames=4)
    ts = [f.timestamp_s for f in cam]
    assert ts == pytest.approx([0.0, 0.033, 0.2, 0.233])
    assert cam.stats.gaps == 1


def test_non_increasing_clock_and_retrieve_failures_skipped(monkeypatch):
    dev = FakeDevice([True] * 4, fail_retrieve={2})
    cam = make(monkeypatch, dev, [0.0, 0.0, 0.05, 0.1], max_frames=10, max_consecutive_failures=1)
    assert [f.sequence_id for f in cam] == [0, 3]
    assert cam.stats.skipped_non_increasing == 1
    assert cam.stats.skipped_retrieve_failed == 1


def test_cannot_open(monkeypatch):
    monkeypatch.setattr(camera.cv2, "VideoCapture", lambda *a: FakeDevice([], opened=False))
    with pytest.raises(ContractError):
        CameraSource(5)


@pytest.mark.parametrize("kw", [{"max_frames": 0}, {"duration_s": 0}, {"max_consecutive_failures": 0}])
def test_rejects_bad_limits(kw):
    with pytest.raises(ValueError):
        CameraSource(0, **kw)


def test_single_pass(monkeypatch):
    cam = make(monkeypatch, FakeDevice([True]), [0.0], max_frames=1)
    list(cam)
    with pytest.raises(RuntimeError):
        list(cam)
