"""Face detectors behind one interface (candidates for the Round 1 detector comparison).

Every detector receives an RGB uint8 frame at native resolution, downsizes it so the long
side is at most ``max_side`` pixels (``vision.detector_input_max_side``), detects there and
returns boxes in native-frame pixels.

Each backend records every candidate down to a low ``record_threshold`` so threshold curves
can be computed offline; ``default_threshold`` is the library's own default operating point.

Backends:

* ``haar``: OpenCV Viola-Jones cascade ``haarcascade_frontalface_default.xml``, OpenCV
  default ``detectMultiScale`` settings (scaleFactor 1.1, minNeighbors 3). Score = cascade
  level weight (not a probability).
* ``yunet``: OpenCV ``FaceDetectorYN`` with YuNet 2023mar (default score threshold 0.9).
* ``mediapipe``: MediaPipe Tasks Face Detector, BlazeFace short-range (default 0.5).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from facevitals.vision.models import MODELS, file_sha256, model_path

__all__ = [
    "DETECTORS",
    "FaceDetection",
    "FaceDetector",
    "HaarDetector",
    "MediaPipeDetector",
    "YuNetDetector",
    "create_detector",
    "downscale",
]


@dataclass(frozen=True)
class FaceDetection:
    """One face candidate in native-frame pixels."""

    bbox_xywh: tuple[float, float, float, float]
    score: float
    keypoints_xy: np.ndarray | None = field(default=None, compare=False)  # N x 2


def downscale(rgb: np.ndarray, max_side: int | None) -> tuple[np.ndarray, float]:
    """Resize so the long side is <= max_side (never upscales). Returns (image, scale)."""
    h, w = rgb.shape[:2]
    if not max_side or max(h, w) <= max_side:
        return rgb, 1.0
    scale = max_side / max(h, w)
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return cv2.resize(rgb, size, interpolation=cv2.INTER_AREA), scale


class FaceDetector:
    """Base class: handles resizing and mapping back; backends implement ``_detect``."""

    name = "base"
    default_threshold = 0.0
    record_threshold = 0.0

    def __init__(self, max_side: int | None = 320) -> None:
        self.max_side = max_side

    def detect(self, rgb: np.ndarray) -> list[FaceDetection]:
        if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8:
            raise ValueError("expected an H x W x 3 uint8 RGB image")
        small, scale = downscale(rgb, self.max_side)
        inv = 1.0 / scale
        out = []
        for d in self._detect(np.ascontiguousarray(small)):
            x, y, w, h = d.bbox_xywh
            kp = None if d.keypoints_xy is None else d.keypoints_xy * inv
            out.append(FaceDetection((x * inv, y * inv, w * inv, h * inv), d.score, kp))
        return sorted(out, key=lambda d: -d.score)

    def _detect(self, rgb: np.ndarray) -> list[FaceDetection]:
        raise NotImplementedError

    def info(self) -> dict[str, Any]:
        return {"name": self.name, "max_side": self.max_side,
                "default_threshold": self.default_threshold,
                "record_threshold": self.record_threshold, "opencv": cv2.__version__}

    def close(self) -> None:
        pass


class HaarDetector(FaceDetector):
    name = "haar"
    default_threshold = float("-inf")  # OpenCV default keeps every cascade detection
    record_threshold = float("-inf")
    CASCADE = "haarcascade_frontalface_default.xml"

    def __init__(self, max_side: int | None = 320, scale_factor: float = 1.1, min_neighbors: int = 3):
        super().__init__(max_side)
        self.path = cv2.data.haarcascades + self.CASCADE
        self.cascade = cv2.CascadeClassifier(self.path)
        if self.cascade.empty():
            raise FileNotFoundError(self.path)
        self.scale_factor, self.min_neighbors = scale_factor, min_neighbors

    def _detect(self, rgb):
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        boxes, _, weights = self.cascade.detectMultiScale3(
            gray, scaleFactor=self.scale_factor, minNeighbors=self.min_neighbors,
            outputRejectLevels=True)
        return [FaceDetection(tuple(float(v) for v in b), float(s))
                for b, s in zip(boxes, np.ravel(weights), strict=False)]

    def info(self):
        return {**super().info(), "model": self.CASCADE, "sha256": file_sha256(Path(self.path)),
                "scale_factor": self.scale_factor, "min_neighbors": self.min_neighbors}


class YuNetDetector(FaceDetector):
    name = "yunet"
    default_threshold = 0.9
    record_threshold = 0.3
    MODEL = "yunet_2023mar"

    def __init__(self, max_side: int | None = 320):
        super().__init__(max_side)
        self.path = model_path(self.MODEL)
        self.net = cv2.FaceDetectorYN.create(str(self.path), "", (320, 320),
                                             score_threshold=self.record_threshold,
                                             nms_threshold=0.3, top_k=5000)

    def _detect(self, rgb):
        h, w = rgb.shape[:2]
        self.net.setInputSize((w, h))
        _, faces = self.net.detect(cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))  # YuNet expects BGR
        if faces is None:
            return []
        return [FaceDetection(tuple(float(v) for v in f[:4]), float(f[14]),
                              f[4:14].reshape(5, 2).astype(float)) for f in faces]

    def info(self):
        return {**super().info(), "model": MODELS[self.MODEL].filename,
                "sha256": MODELS[self.MODEL].sha256, "nms_threshold": 0.3}


class MediaPipeDetector(FaceDetector):
    name = "mediapipe"
    default_threshold = 0.5
    record_threshold = 0.1
    MODEL = "blaze_face_short_range"

    def __init__(self, max_side: int | None = 320):
        super().__init__(max_side)
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        self.path = model_path(self.MODEL)
        options = vision.FaceDetectorOptions(
            base_options=BaseOptions(model_asset_path=str(self.path)),
            running_mode=vision.RunningMode.IMAGE,
            min_detection_confidence=self.record_threshold,
        )
        self.detector = vision.FaceDetector.create_from_options(options)

    def _detect(self, rgb):
        h, w = rgb.shape[:2]
        image = self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=rgb)  # expects RGB
        out = []
        for d in self.detector.detect(image).detections:
            b = d.bounding_box
            kp = np.array([[k.x * w, k.y * h] for k in d.keypoints], float) if d.keypoints else None
            out.append(FaceDetection((float(b.origin_x), float(b.origin_y), float(b.width),
                                      float(b.height)), float(d.categories[0].score), kp))
        return out

    def info(self):
        return {**super().info(), "model": MODELS[self.MODEL].filename,
                "sha256": MODELS[self.MODEL].sha256, "mediapipe": self._mp.__version__}

    def close(self):
        self.detector.close()


DETECTORS = {"haar": HaarDetector, "yunet": YuNetDetector, "mediapipe": MediaPipeDetector}


def create_detector(name: str, max_side: int | None = 320) -> FaceDetector:
    if name not in DETECTORS:
        raise ValueError(f"unknown detector {name!r}; choose from {sorted(DETECTORS)}")
    return DETECTORS[name](max_side=max_side)
