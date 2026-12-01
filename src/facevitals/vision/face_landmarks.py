"""MediaPipe FaceLandmarker wrapper producing per-frame face detections.

MediaPipe 1.x removed the legacy ``mp.solutions.face_mesh`` interface, so this
uses the Tasks API, which needs ``face_landmarker.task`` on disk. The model is
loaded once and reused; nothing is fetched at run time, so the runtime stays
offline.

Coordinates
-----------
MediaPipe returns landmarks normalised to [0, 1] of the image it was given.
They are therefore resolution independent: feeding a downscaled image to save
CPU and multiplying the result by the *original* frame size gives native-frame
pixels with no separate coordinate mapping step.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

import numpy as np

from ..contracts import Frame

__all__ = ["DEFAULT_MODEL_PATH", "FaceDetection", "FaceLandmarkerDetector"]

DEFAULT_MODEL_PATH = Path("deployment/models/face_landmarker.task")


@dataclass(frozen=True)
class FaceDetection:
    """One detected face in original-frame pixel coordinates.

    ``confidence`` is reported as 1.0 for every returned face: the Tasks API
    does not expose a per-face detection score, and filtering already happened
    inside MediaPipe at ``min_face_detection_confidence``. Do not treat this
    value as a quality signal.
    """

    bbox_xywh: tuple[float, float, float, float]
    landmarks_xy: np.ndarray  # N x 2, native-frame pixels
    confidence: float = 1.0

    @property
    def area(self) -> float:
        return float(self.bbox_xywh[2] * self.bbox_xywh[3])

    @property
    def center(self) -> tuple[float, float]:
        x, y, w, h = self.bbox_xywh
        return (x + w / 2.0, y + h / 2.0)


def _bbox_from_landmarks(landmarks: np.ndarray) -> tuple[float, float, float, float]:
    """Axis-aligned extent of the landmark cloud, clamped to a positive size."""
    x_min, y_min = landmarks.min(axis=0)
    x_max, y_max = landmarks.max(axis=0)
    return (
        float(x_min),
        float(y_min),
        max(float(x_max - x_min), 1e-3),
        max(float(y_max - y_min), 1e-3),
    )


class FaceLandmarkerDetector:
    """Detect faces and dense landmarks, one frame at a time, in video mode.

    Video mode keeps MediaPipe's internal tracking alive between calls, which is
    both cheaper and steadier than re-detecting from scratch. It requires
    strictly increasing integer millisecond timestamps, so this class enforces
    that rather than letting MediaPipe raise mid-run.

    Parameters
    ----------
    model_path:
        Path to ``face_landmarker.task``.
    max_faces:
        Faces to track. Keep this above 1 even when measuring one subject, so a
        bystander is *seen* and the C3 target policy can make a real choice
        instead of silently following whoever happens to be detected.
    input_max_side:
        Downscale the longest side to this many pixels before inference. Cuts
        CPU cost on the Pi; landmarks are normalised so accuracy, not geometry,
        is what degrades. ``None`` feeds the native frame.
    """

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        max_faces: int = 3,
        min_detection_confidence: float = 0.5,
        min_presence_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
        input_max_side: int | None = 320,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.is_file():
            raise FileNotFoundError(
                f"FaceLandmarker model not found: {self.model_path}\n"
                "Download it with:\n"
                "  curl -L -o deployment/models/face_landmarker.task \\\n"
                "    https://storage.googleapis.com/mediapipe-models/"
                "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
            )
        self.max_faces = max_faces
        self.input_max_side = input_max_side
        self._last_timestamp_ms = -1
        self._landmarker = self._build(
            min_detection_confidence,
            min_presence_confidence,
            min_tracking_confidence,
        )

    def _build(self, min_detection: float, min_presence: float, min_tracking: float) -> Any:
        try:
            import mediapipe as mp
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise ImportError(
                "MediaPipe is required for landmark detection. "
                'Install the vision extra: pip install -e ".[vision]"'
            ) from exc

        self._mp = mp
        vision = mp.tasks.vision
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(
                model_asset_path=str(self.model_path)
            ),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=self.max_faces,
            min_face_detection_confidence=min_detection,
            min_face_presence_confidence=min_presence,
            min_tracking_confidence=min_tracking,
            output_face_blendshapes=False,
            output_facial_transformation_matrixes=False,
        )
        return vision.FaceLandmarker.create_from_options(options)

    # -- inference ---------------------------------------------------------

    def _prepare(self, frame: Frame) -> np.ndarray:
        """Return a writable, contiguous RGB array, downscaled if configured.

        ``Frame.rgb`` is deliberately read-only, and MediaPipe needs a buffer it
        can wrap, so a copy happens here. That copy is the price of keeping the
        raw frame immutable for the ROI stage.
        """
        rgb = frame.rgb
        if self.input_max_side is not None:
            longest = max(frame.height, frame.width)
            if longest > self.input_max_side:
                import cv2

                scale = self.input_max_side / longest
                new_size = (
                    max(round(frame.width * scale), 1),
                    max(round(frame.height * scale), 1),
                )
                return np.ascontiguousarray(
                    cv2.resize(rgb, new_size, interpolation=cv2.INTER_AREA)
                )
        return np.array(rgb, dtype=np.uint8, copy=True)

    def detect(self, frame: Frame) -> list[FaceDetection]:
        """Detect faces in one frame. Returns [] when none are found."""
        timestamp_ms = round(frame.timestamp_s * 1000.0)
        # Video mode rejects repeated or decreasing timestamps. At high frame
        # rates two frames can round to the same millisecond, so step forward
        # rather than let the call fail.
        if timestamp_ms <= self._last_timestamp_ms:
            timestamp_ms = self._last_timestamp_ms + 1
        self._last_timestamp_ms = timestamp_ms

        image = self._mp.Image(
            image_format=self._mp.ImageFormat.SRGB,
            data=self._prepare(frame),
        )
        result = self._landmarker.detect_for_video(image, timestamp_ms)

        detections: list[FaceDetection] = []
        for face in getattr(result, "face_landmarks", []) or []:
            # Normalised -> native-frame pixels, using the ORIGINAL frame size.
            points = np.array(
                [[lm.x * frame.width, lm.y * frame.height] for lm in face],
                dtype=np.float64,
            )
            if points.size == 0 or not np.all(np.isfinite(points)):
                continue
            detections.append(
                FaceDetection(
                    bbox_xywh=_bbox_from_landmarks(points),
                    landmarks_xy=points,
                )
            )
        return detections

    # -- lifecycle ---------------------------------------------------------

    def close(self) -> None:
        if getattr(self, "_landmarker", None) is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        self.close()
