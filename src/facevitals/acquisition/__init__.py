"""Live (OpenCV now, Picamera2 later) and recorded RGB frame sources with real timestamps."""

from facevitals.acquisition.base import (
    GAP_FACTOR,
    HIGH_SPEED_FPS,
    FrameSource,
    ReadStats,
    SourceInfo,
)
from facevitals.acquisition.camera import CameraSource
from facevitals.acquisition.video_file import VideoFileSource

__all__ = [
    "GAP_FACTOR",
    "HIGH_SPEED_FPS",
    "CameraSource",
    "FrameSource",
    "ReadStats",
    "SourceInfo",
    "VideoFileSource",
]
