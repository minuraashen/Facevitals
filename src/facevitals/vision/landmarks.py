"""Facial landmark models and the forehead / cheek ROI polygons they define.

Three candidates for the Round 1 comparison (official Task 1: "facial landmark-based, e.g.
68-point or 468-point dense facial mesh, targeting forehead and bilateral cheek regions"):

* ``mediapipe`` (A): MediaPipe Face Landmarker, 478 points (468 mesh + 10 iris), run on a crop
  around the target box. Scheme ``mediapipe_478``.
* ``dlib`` (B): dlib 68-point shape predictor (Kazemi & Sullivan 2014) given the target box.
  Scheme ``dlib_68``. **Comparison only**: the standard model is trained on iBUG 300-W
  (non-commercial licence); not deployable until cleared (D20).
* ``keypoints`` (C): no landmark model; regions placed from the detector keypoints (eyes and
  mouth) with fixed face proportions. Scheme ``keypoints_mediapipe6`` / ``keypoints_yunet5``.

Region definitions (``roi_polygons``) use one face frame for all schemes: origin = midpoint of
the eyes, x along the eye line in units of the eye distance, y towards the mouth in units of
the eye-to-mouth distance (mouth = 1). Measured on SRMC train frames (MediaPipe mesh,
2026-12-01): eyebrows at y = -0.3, mesh forehead rows at -0.52 and -0.75, cheek mesh points at
y = 0.2 to 0.7. All three schemes target forehead y in [-0.75, -0.52] and cheeks in
x = +-[0.33, 0.86], y in [0.22, 0.72]. ``left``/``right`` always mean the **subject's** left
and right (subject's right eye = MediaPipe 33/133, dlib 36-41, detector keypoint 0; on the
image left for an unmirrored camera).

All points are returned in native frame pixels. Landmarks are computed every frame for the
target only; a failure returns ``None`` (the ROI is then invalid for that frame), never the
previous frame's landmarks.
"""

from __future__ import annotations

import time
from dataclasses import dataclass

import cv2
import numpy as np

from facevitals.vision.models import MODELS, model_path

__all__ = [
    "LANDMARK_MODELS",
    "REGIONS",
    "CropMargin",
    "DlibLandmarks",
    "KeypointLandmarks",
    "LandmarkModel",
    "Landmarks",
    "MediaPipeLandmarks",
    "create_landmark_model",
    "extra_polygons",
    "face_frame",
    "patch_template",
    "roi_polygons",
]

REGIONS = ("forehead", "left_cheek", "right_cheek")

#: MediaPipe 478 mesh indices (subject's right = low indices, image left when unmirrored).
MP_FOREHEAD = (67, 109, 10, 338, 297, 299, 337, 151, 108, 69)
MP_RIGHT_CHEEK = (117, 118, 119, 100, 142, 203, 206, 207, 187)
MP_LEFT_CHEEK = (346, 347, 348, 329, 371, 423, 426, 427, 411)
MP_RIGHT_EYE, MP_LEFT_EYE, MP_MOUTH = (33, 133), (362, 263), (13, 14)

#: Template regions in the face frame (x: eye distances, y: eye-to-mouth distances).
TEMPLATE = {
    "forehead": ((-0.55, -0.75), (0.55, -0.75), (0.55, -0.52), (-0.55, -0.52)),
    "right_cheek": ((-0.86, 0.22), (-0.33, 0.22), (-0.38, 0.72), (-0.78, 0.72)),
    "left_cheek": ((0.33, 0.22), (0.86, 0.22), (0.78, 0.72), (0.38, 0.72)),
}


#: Experiment 2 regions in the same face frame. Eyebrows sit at y = -0.3, eyes at y = 0
#: (centres x = +-0.5), mouth at y = 1. Glabella: between the eyebrows; nasal dorsum: the nose
#: bridge between the inner eye corners, above the tip.
TEMPLATE_EXTRA = {
    "glabella": ((-0.15, -0.45), (0.15, -0.45), (0.15, -0.12), (-0.15, -0.12)),
    "nasal_dorsum": ((-0.09, 0.02), (0.09, 0.02), (0.11, 0.42), (-0.11, 0.42)),
}


def _grid(x0, x1, y0, y1, nx, ny):
    xs, ys = np.linspace(x0, x1, nx + 1), np.linspace(y0, y1, ny + 1)
    return [((xs[i], ys[j]), (xs[i + 1], ys[j]), (xs[i + 1], ys[j + 1]), (xs[i], ys[j + 1]))
            for j in range(ny) for i in range(nx)]


def patch_template() -> dict[str, tuple]:
    """21 patches: forehead 3 x 2, each cheek 2 x 3 (inside the cheek template's bounding
    box, trimmed 0.05 at the slanted lower corners), glabella 1, nasal dorsum upper / lower."""
    quads = (_grid(-0.55, 0.55, -0.75, -0.52, 3, 2)
             + _grid(-0.82, -0.36, 0.22, 0.70, 2, 3)
             + _grid(0.36, 0.82, 0.22, 0.70, 2, 3)
             + [TEMPLATE_EXTRA["glabella"]]
             + [((-0.09, 0.02), (0.09, 0.02), (0.10, 0.22), (-0.10, 0.22)),
                ((-0.10, 0.22), (0.10, 0.22), (0.11, 0.42), (-0.11, 0.42))])
    return {f"patch_{i:02d}": q for i, q in enumerate(quads)}


def extra_polygons(points: np.ndarray, scheme: str) -> dict[str, np.ndarray] | None:
    """Glabella, nasal dorsum and the 21 patches (native pixels), placed in the face frame of
    the scheme's eye and mouth anchors (follows translation, scale and roll)."""
    frame = face_frame(*_anchors(np.asarray(points, float), scheme))
    if frame is None:
        return None
    regions = dict(TEMPLATE_EXTRA) | patch_template()
    return {k: _from_frame(frame, v) for k, v in regions.items()}


@dataclass(frozen=True)
class CropMargin:
    """Crop = target box expanded by these fractions of its width (left/right) and height.

    Defaults from the margin scan (2026-12-01, 30 SRMC train clips, 1509 frames): 99th
    percentile of how far the MediaPipe mesh and dlib points reach beyond the MediaPipe box,
    rounded up to 0.05.
    """

    left: float = 0.35
    top: float = 0.25
    right: float = 0.25
    bottom: float = 0.2


def face_frame(right_eye, left_eye, mouth):
    """(origin, x unit vector * eye distance, y unit vector * eye-to-mouth distance)."""
    re, le, mo = (np.asarray(v, float) for v in (right_eye, left_eye, mouth))
    origin = (re + le) / 2
    ex = le - re
    iod = float(np.linalg.norm(ex))
    if iod < 1e-6:
        return None
    ux = ex / iod
    uy = np.array([-ux[1], ux[0]])
    m = float(np.dot(mo - origin, uy))
    if abs(m) < 1e-6:
        return None
    if m < 0:  # keep y pointing towards the mouth
        uy, m = -uy, -m
    return origin, ux * iod, uy * m


def _from_frame(frame, pts) -> np.ndarray:
    origin, ax, ay = frame
    pts = np.asarray(pts, float)
    return origin + pts[:, :1] * ax + pts[:, 1:2] * ay


def _anchors(points: np.ndarray, scheme: str):
    """(right eye, left eye, mouth) for a scheme."""
    if scheme == "mediapipe_478":
        return points[list(MP_RIGHT_EYE)].mean(0), points[list(MP_LEFT_EYE)].mean(0), points[list(MP_MOUTH)].mean(0)
    if scheme == "dlib_68":
        return points[36:42].mean(0), points[42:48].mean(0), points[[62, 66]].mean(0)
    if scheme == "keypoints_mediapipe6":
        return points[0], points[1], points[3]
    if scheme == "keypoints_yunet5":
        return points[0], points[1], points[3:5].mean(0)
    raise ValueError(f"unknown landmark scheme {scheme!r}")


def _lerp(a, b, t):
    return a + (b - a) * t


def roi_polygons(points: np.ndarray, scheme: str) -> dict[str, np.ndarray] | None:
    """Forehead / left cheek / right cheek polygons (K x 2, native pixels) for a scheme."""
    points = np.asarray(points, float)
    if scheme == "mediapipe_478":
        if len(points) < 468:
            return None
        hull = {"forehead": MP_FOREHEAD, "left_cheek": MP_LEFT_CHEEK, "right_cheek": MP_RIGHT_CHEEK}
        return {k: cv2.convexHull(points[list(v)].astype(np.float32)).reshape(-1, 2).astype(float)
                for k, v in hull.items()}
    frame = face_frame(*_anchors(points, scheme))
    if frame is None:
        return None
    if scheme == "dlib_68":
        p = points
        up = -frame[2]  # one eye-to-mouth distance towards the forehead
        fh = [p[19] + 0.42 * up, p[24] + 0.42 * up, p[24] + 0.17 * up, p[19] + 0.17 * up]
        rc = [_lerp(p[39], p[31], 0.35), _lerp(p[41], p[2], 0.35), _lerp(p[31], p[3], 0.55), _lerp(p[31], p[3], 0.15)]
        lc = [_lerp(p[42], p[35], 0.35), _lerp(p[46], p[14], 0.35), _lerp(p[35], p[13], 0.55), _lerp(p[35], p[13], 0.15)]
        return {"forehead": np.array(fh), "left_cheek": np.array(lc), "right_cheek": np.array(rc)}
    return {k: _from_frame(frame, v) for k, v in TEMPLATE.items()}


@dataclass
class Landmarks:
    points: np.ndarray  # N x 2 native pixels
    scheme: str
    crop: tuple[int, int, int, int] | None  # native source region of the crop (None for keypoints)
    ms: float
    roll_deg: float = 0.0  # rotation applied to make the face upright

    def polygons(self) -> dict[str, np.ndarray] | None:
        return roi_polygons(self.points, self.scheme)


class LandmarkModel:
    """Upright crop around the box -> model -> points mapped back to native pixels.

    The crop is the box expanded by ``margin``, scaled so its long side is at most
    ``crop_max_side`` and, when detector keypoints are given and ``align`` is on, rotated so the
    eye line is horizontal (roll alignment, as in MediaPipe's own face-mesh pipeline). Landmark
    models expect an upright face; without alignment they fail or return a wrong shape on tilted
    heads (patients lying down: S_AB59 has eye-line angles up to 78 deg). Areas outside the
    frame are padded with black.
    """

    name = "base"
    scheme = "none"

    def __init__(self, margin: CropMargin | None = None, crop_max_side: int = 320, align: bool = True):
        self.margin = margin or CropMargin()
        self.crop_max_side = crop_max_side
        self.align = align

    def _fit(self, crop: np.ndarray, box_in_crop) -> np.ndarray | None:
        raise NotImplementedError

    @staticmethod
    def roll_deg(keypoints) -> float:
        """Eye-line angle (deg, image coordinates) from detector keypoints 0 (subject's right
        eye) and 1 (subject's left eye); 0 for an upright face."""
        if keypoints is None or len(keypoints) < 2:
            return 0.0
        v = np.asarray(keypoints[1], float) - np.asarray(keypoints[0], float)
        return float(np.degrees(np.arctan2(v[1], v[0]))) if np.all(np.isfinite(v)) and v.any() else 0.0

    def fit(self, rgb: np.ndarray, box, keypoints=None) -> Landmarks | None:
        t0 = time.perf_counter()
        fh, fw = rgb.shape[:2]
        bx, by, bw, bh = (float(v) for v in box)
        if bw <= 0 or bh <= 0:
            return None
        m = self.margin
        ew, eh = bw * (1 + m.left + m.right), bh * (1 + m.top + m.bottom)
        off = np.array([(m.right - m.left) / 2 * bw, (m.bottom - m.top) / 2 * bh])  # crop centre - box centre
        theta = np.radians(self.roll_deg(keypoints)) if self.align else 0.0
        c, si = np.cos(theta), np.sin(theta)
        rot = np.array([[c, si], [-si, c]])  # rotates the eye line to horizontal
        centre = np.array([bx + bw / 2, by + bh / 2])
        s = min(1.0, self.crop_max_side / max(ew, eh))
        out_w, out_h = max(8, round(ew * s)), max(8, round(eh * s))

        # 1) axis-aligned source region that contains the rotated crop, downscaled (INTER_AREA)
        r = 0.5 * float(np.hypot(ew, eh)) + float(np.hypot(*off)) + 2
        x0, y0 = max(0, int(np.floor(centre[0] - r))), max(0, int(np.floor(centre[1] - r)))
        x1, y1 = min(fw, int(np.ceil(centre[0] + r))), min(fh, int(np.ceil(centre[1] + r)))
        if x1 - x0 < 8 or y1 - y0 < 8:
            return None
        src = rgb[y0:y1, x0:x1]
        if s < 1.0:
            src = cv2.resize(src, (max(1, round(src.shape[1] * s)), max(1, round(src.shape[0] * s))),
                             interpolation=cv2.INTER_AREA)
        sx, sy = src.shape[1] / (x1 - x0), src.shape[0] / (y1 - y0)
        # 2) rotate + translate (small image): q = rot @ (p_small - centre_small) - off*s + out/2
        cs = (centre - (x0, y0)) * (sx, sy)
        t = -rot @ cs - off * s + np.array([out_w / 2, out_h / 2])
        crop = cv2.warpAffine(src, np.hstack([rot, t[:, None]]), (out_w, out_h), flags=cv2.INTER_LINEAR,
                              borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
        box_in = (out_w / 2 - off[0] * s - bw * s / 2, out_h / 2 - off[1] * s - bh * s / 2, bw * s, bh * s)
        pts = self._fit(np.ascontiguousarray(crop), box_in)
        if pts is None or not np.all(np.isfinite(pts)):
            return None
        p_small = (np.asarray(pts, float) - t) @ rot  # rot is orthonormal: inverse = transpose
        native = p_small / (sx, sy) + (x0, y0)
        return Landmarks(native, self.scheme, (x0, y0, x1, y1), (time.perf_counter() - t0) * 1e3,
                         float(np.degrees(theta)))

    def info(self) -> dict:
        return {"name": self.name, "scheme": self.scheme, "margin": vars(self.margin),
                "crop_max_side": self.crop_max_side, "align": self.align}

    def close(self) -> None:
        pass


class MediaPipeLandmarks(LandmarkModel):
    name, scheme, MODEL = "mediapipe", "mediapipe_478", "face_landmarker_v1"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions, vision

        self._mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=BaseOptions(model_asset_path=str(model_path(self.MODEL))),
            running_mode=vision.RunningMode.IMAGE, num_faces=1,
            output_face_blendshapes=False, output_facial_transformation_matrixes=False)
        self._lm = vision.FaceLandmarker.create_from_options(opts)

    def _fit(self, crop, box_in_crop):
        res = self._lm.detect(self._mp.Image(image_format=self._mp.ImageFormat.SRGB, data=crop))
        if not res.face_landmarks:
            return None
        h, w = crop.shape[:2]
        return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], float)

    def info(self):
        return super().info() | {"model": self.MODEL, "sha256": MODELS[self.MODEL].sha256,
                                 "mediapipe": self._mp.__version__}

    def close(self):
        self._lm.close()


class DlibLandmarks(LandmarkModel):
    name, scheme, MODEL = "dlib", "dlib_68", "dlib_shape_predictor_68"

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        import dlib

        self._dlib = dlib
        self._sp = dlib.shape_predictor(str(model_path(self.MODEL)))

    def _fit(self, crop, box_in_crop):
        x, y, w, h = box_in_crop
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
        s = self._sp(gray, self._dlib.rectangle(round(x), round(y), round(x + w), round(y + h)))
        return np.array([[s.part(k).x, s.part(k).y] for k in range(68)], float)

    def info(self):
        return super().info() | {"model": self.MODEL, "sha256": MODELS[self.MODEL].sha256,
                                 "dlib": self._dlib.__version__, "licence": MODELS[self.MODEL].license}


class KeypointLandmarks(LandmarkModel):
    """C: detector keypoints as landmarks (no model, no crop)."""

    name = "keypoints"

    def fit(self, rgb, box, keypoints=None):
        t0 = time.perf_counter()
        if keypoints is None:
            return None
        kp = np.asarray(keypoints, float)
        scheme = {6: "keypoints_mediapipe6", 5: "keypoints_yunet5"}.get(len(kp))
        if scheme is None or not np.all(np.isfinite(kp)):
            return None
        return Landmarks(kp, scheme, None, (time.perf_counter() - t0) * 1e3)

    def info(self):
        return {"name": self.name, "scheme": "keypoints_mediapipe6|keypoints_yunet5"}


LANDMARK_MODELS = {"mediapipe": MediaPipeLandmarks, "dlib": DlibLandmarks, "keypoints": KeypointLandmarks}


def create_landmark_model(name: str, margin: CropMargin | None = None, crop_max_side: int = 320,
                          align: bool = True) -> LandmarkModel:
    if name not in LANDMARK_MODELS:
        raise ValueError(f"unknown landmark model {name!r}; choose from {sorted(LANDMARK_MODELS)}")
    return LANDMARK_MODELS[name](margin, crop_max_side, align)
