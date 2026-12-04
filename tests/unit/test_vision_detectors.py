"""Detector interface, model registry and constraint simulation tests (synthetic images only)."""

import hashlib

import numpy as np
import pytest

from facevitals.degradation.simulate import C1_DEFAULT_GAIN, low_light, resize_c4
from facevitals.vision import models
from facevitals.vision.detectors import (
    DETECTORS,
    FaceDetection,
    FaceDetector,
    create_detector,
    downscale,
)


class FixedDetector(FaceDetector):
    """Returns a fixed box in its (downscaled) input coordinates."""

    name = "fixed"

    def __init__(self, max_side):
        super().__init__(max_side)
        self.seen_shape = None

    def _detect(self, rgb):
        self.seen_shape = rgb.shape
        return [FaceDetection((10.0, 20.0, 30.0, 40.0), 0.5, np.array([[15.0, 25.0]])),
                FaceDetection((0.0, 0.0, 5.0, 5.0), 0.9)]


def test_downscale_never_upscales():
    img = np.zeros((480, 848, 3), np.uint8)
    small, s = downscale(img, 320)
    assert small.shape[:2] == (181, 320) and s == pytest.approx(320 / 848)
    same, s1 = downscale(np.zeros((100, 200, 3), np.uint8), 320)
    assert s1 == 1.0 and same.shape == (100, 200, 3)
    assert downscale(img, None)[1] == 1.0


def test_boxes_mapped_back_to_native_and_sorted():
    det = FixedDetector(max_side=320)
    out = det.detect(np.zeros((1080, 1920, 3), np.uint8))
    assert det.seen_shape == (180, 320, 3)
    assert [d.score for d in out] == [0.9, 0.5]  # sorted by score
    assert out[1].bbox_xywh == pytest.approx((60, 120, 180, 240))  # x6
    assert out[1].keypoints_xy[0] == pytest.approx([90, 150])


def test_rejects_non_rgb_uint8():
    det = FixedDetector(320)
    with pytest.raises(ValueError):
        det.detect(np.zeros((10, 10), np.uint8))
    with pytest.raises(ValueError):
        det.detect(np.zeros((10, 10, 3), np.float32))


def test_unknown_detector():
    with pytest.raises(ValueError):
        create_detector("nope")


def _available(name):
    try:
        d = create_detector(name)
    except (FileNotFoundError, ImportError, ValueError):
        return None
    return d


@pytest.mark.parametrize("name", sorted(DETECTORS))
def test_backends_find_no_face_in_flat_or_noise_images(name):
    det = _available(name)
    if det is None:
        pytest.skip(f"{name} model or library not available")
    rng = np.random.default_rng(0)
    for img in (np.full((480, 640, 3), 128, np.uint8), rng.integers(0, 256, (480, 640, 3), dtype=np.uint8)):
        found = [d for d in det.detect(img) if d.score >= det.default_threshold]
        assert found == [] or name == "haar"  # Haar has no score threshold; just must not crash
    info = det.info()
    assert info["name"] == name and info["max_side"] == 320
    det.close()


def test_model_path_checks_hash(tmp_path, monkeypatch):
    spec = models.ModelSpec("m.bin", "http://invalid", hashlib.sha256(b"abc").hexdigest(), "x", "y")
    monkeypatch.setitem(models.MODELS, "test_model", spec)
    with pytest.raises(FileNotFoundError):
        models.model_path("test_model", tmp_path)
    (tmp_path / "m.bin").write_bytes(b"abc")
    assert models.model_path("test_model", tmp_path) == tmp_path / "m.bin"
    (tmp_path / "m.bin").write_bytes(b"tampered")
    with pytest.raises(ValueError):
        models.model_path("test_model", tmp_path)


def test_c4_resize_fits_target_and_keeps_aspect():
    img = np.zeros((1080, 1920, 3), np.uint8)
    vga, s = resize_c4(img, "vga")
    assert vga.shape == (360, 640, 3) and s == pytest.approx(1 / 3)
    qvga, _ = resize_c4(img, "qvga")
    assert qvga.shape == (180, 320, 3)
    portrait, _ = resize_c4(np.zeros((1920, 1080, 3), np.uint8), "vga")
    assert portrait.shape == (640, 360, 3)  # portrait fits inside 480x640
    small = np.zeros((200, 300, 3), np.uint8)
    assert resize_c4(small, "vga")[1] == 1.0


def test_c1_low_light_gain_and_poisson_noise():
    img = np.full((200, 200, 3), 180, np.uint8)
    out = low_light(img, rng=np.random.default_rng(1))
    expected = 180 * C1_DEFAULT_GAIN  # 4.5
    assert out.dtype == np.uint8 and out.mean() == pytest.approx(expected, rel=0.02)
    assert out.astype(float).var() == pytest.approx(expected, rel=0.1)  # Poisson: var = mean
    clean = low_light(img, poisson=False)
    assert np.all(clean == np.rint(expected))
    a = low_light(img, rng=np.random.default_rng(5))
    b = low_light(img, rng=np.random.default_rng(5))
    assert np.array_equal(a, b)
    with pytest.raises(ValueError):
        low_light(img, gain=0)
