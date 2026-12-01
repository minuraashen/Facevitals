"""Multi-face trackers: persistent track IDs from per-frame detections.

Three candidates for the Round 1 comparison differ only in the motion model used to predict
each track's box before matching. Births, confirmation and deletion are shared:

* ``KalmanTracker`` (A): constant-velocity Kalman filter on box centre and size, Hungarian
  assignment on 1 - IoU (the official MATLAB C3 recipe: ``vision.KalmanFilter`` +
  ``assignDetectionsToTracks``).
* ``IouTracker`` (B): no motion model (last box), greedy IoU matching (baseline).
* ``KltTracker`` (C): KLT optical flow (``calcOpticalFlowPyrLK``, forward-backward checked) of
  feature points inside each box, Hungarian assignment. On frames without a detector run it
  outputs the flow-measured box (``source == "flow"``), which allows detecting every N frames.

Rules shared by all trackers:

* time-based: Kalman steps use the real time between frames; deletion after ``max_missed_s``
  without a matched detection (works at 30 fps, 10 fps and with jitter);
* a track becomes confirmed after ``min_hits`` consecutive matched detections (a one-frame
  false detection never becomes a track); IDs are never reused;
* when the detector ran and missed a track, the track has no box output for that frame
  (``observed == False``); predicted boxes are never reported as measurements.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from itertools import combinations

import cv2
import numpy as np
from scipy.optimize import linear_sum_assignment

from facevitals.vision.detectors import FaceDetection

__all__ = ["TRACKERS", "IouTracker", "KalmanTracker", "KltTracker", "Track", "Tracker",
           "create_tracker", "iou_xywh"]


def iou_xywh(a, b) -> float:
    ax2, ay2, bx2, by2 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0.0, min(ax2, bx2) - max(a[0], b[0]))
    ih = max(0.0, min(ay2, by2) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return float(inter / union) if union > 0 else 0.0


@dataclass
class Track:
    track_id: int
    box: np.ndarray  # x, y, w, h in native pixels (last measured or flow box)
    score: float
    first_t: float
    last_det_t: float
    keypoints: np.ndarray | None = None
    hits: int = 1  # consecutive matched detections
    confirmed: bool = False
    observed: bool = True  # has a measured box this frame (detection or flow)
    source: str | None = "detection"  # "detection" | "flow" | None
    state: dict = field(default_factory=dict, repr=False)  # motion-model internals


class Tracker:
    """Shared track management; subclasses implement the motion model."""

    name = "base"
    uses_frames = False

    def __init__(self, iou_threshold: float = 0.3, min_hits: int = 3, max_missed_s: float = 1.0):
        self.iou_threshold = iou_threshold
        self.min_hits = min_hits
        self.max_missed_s = max_missed_s
        self.tracks: list[Track] = []
        self._next_id = 1
        self._last_t: float | None = None

    # -- motion model hooks
    def _predict(self, tr: Track, dt: float, rgb: np.ndarray | None) -> np.ndarray:
        return tr.box

    def _on_birth(self, tr: Track, rgb: np.ndarray | None) -> None:
        pass

    def _on_match(self, tr: Track, det: FaceDetection, rgb: np.ndarray | None) -> None:
        pass

    def _flow_box(self, tr: Track) -> np.ndarray | None:
        return None

    def _end_frame(self, rgb: np.ndarray | None) -> None:
        pass

    # -- association
    def _associate(self, pred: list[np.ndarray], dets: list[FaceDetection]):
        if not pred or not dets:
            return [], list(range(len(pred))), list(range(len(dets)))
        iou = np.array([[iou_xywh(p, d.bbox_xywh) for d in dets] for p in pred])
        rows, cols = linear_sum_assignment(1.0 - iou)
        matches = [(r, c) for r, c in zip(rows, cols, strict=False) if iou[r, c] >= self.iou_threshold]
        mt, md = {r for r, _ in matches}, {c for _, c in matches}
        return matches, [i for i in range(len(pred)) if i not in mt], [j for j in range(len(dets)) if j not in md]

    # -- main step
    def update(self, detections: list[FaceDetection] | None, t: float,
               rgb: np.ndarray | None = None) -> list[Track]:
        """One frame. ``detections=None`` means the detector did not run on this frame."""
        dt = 0.0 if self._last_t is None else max(0.0, t - self._last_t)
        self._last_t = t
        pred = [self._predict(tr, dt, rgb) for tr in self.tracks]
        for tr in self.tracks:
            tr.observed, tr.source = False, None

        if detections is not None:
            matches, un_t, un_d = self._associate(pred, detections)
            for ti, di in matches:
                tr, det = self.tracks[ti], detections[di]
                tr.box = np.asarray(det.bbox_xywh, float)
                tr.score, tr.keypoints = det.score, det.keypoints_xy
                tr.hits += 1
                tr.last_det_t = t
                tr.observed, tr.source = True, "detection"
                self._on_match(tr, det, rgb)
            for ti in un_t:
                tr = self.tracks[ti]
                tr.hits = 0
                tr.box = pred[ti]  # internal only; not observed
            for di in un_d:
                det = detections[di]
                tr = Track(self._next_id, np.asarray(det.bbox_xywh, float), det.score, t, t, det.keypoints_xy)
                self._next_id += 1
                self._on_birth(tr, rgb)
                self.tracks.append(tr)
        else:
            for ti, tr in enumerate(self.tracks):
                flow = self._flow_box(tr)
                tr.box = pred[ti]
                if flow is not None:
                    tr.observed, tr.source = True, "flow"

        self.tracks = [tr for tr in self.tracks if t - tr.last_det_t <= self.max_missed_s]
        for tr in self.tracks:
            if tr.hits >= self.min_hits:
                tr.confirmed = True
        self._end_frame(rgb)
        return list(self.tracks)

    def reset(self) -> None:
        self.tracks, self._last_t = [], None


class IouTracker(Tracker):
    """B: last box as prediction, greedy highest-IoU-first matching."""

    name = "iou"

    def _associate(self, pred, dets):
        pairs = sorted(((iou_xywh(p, d.bbox_xywh), i, j) for i, p in enumerate(pred)
                        for j, d in enumerate(dets)), reverse=True)
        mt, md, matches = set(), set(), []
        for v, i, j in pairs:
            if v < self.iou_threshold:
                break
            if i not in mt and j not in md:
                matches.append((i, j))
                mt.add(i)
                md.add(j)
        return matches, [i for i in range(len(pred)) if i not in mt], [j for j in range(len(dets)) if j not in md]


class KalmanTracker(Tracker):
    """A: constant-velocity Kalman filter on (cx, cy, w, h), Hungarian assignment.

    Noise scales with box height so the filter behaves the same for near and far faces.
    """

    name = "kalman"

    def __init__(self, *args, accel_std: float = 1.0, size_accel_std: float = 0.3,
                 meas_std: float = 0.05, **kwargs):
        super().__init__(*args, **kwargs)
        self.accel_std, self.size_accel_std, self.meas_std = accel_std, size_accel_std, meas_std
        self._H = np.hstack([np.eye(4), np.zeros((4, 4))])

    @staticmethod
    def _z(box) -> np.ndarray:
        x, y, w, h = box
        return np.array([x + w / 2, y + h / 2, w, h], float)

    def _on_birth(self, tr, rgb):
        z = self._z(tr.box)
        h = z[3]
        tr.state["x"] = np.concatenate([z, np.zeros(4)])
        tr.state["P"] = np.diag([(0.1 * h) ** 2] * 4 + [(1.0 * h) ** 2] * 4)

    def _predict(self, tr, dt, rgb):
        x, P = tr.state["x"], tr.state["P"]
        if dt > 0:
            F = np.eye(8)
            F[:4, 4:] = np.eye(4) * dt
            h = max(x[3], 1.0)
            q = np.array([self.accel_std, self.accel_std, self.size_accel_std, self.size_accel_std]) * h
            G = np.vstack([np.eye(4) * dt ** 2 / 2, np.eye(4) * dt])
            Q = G @ np.diag(q ** 2) @ G.T
            x = F @ x
            P = F @ P @ F.T + Q
            tr.state["x"], tr.state["P"] = x, P
        cx, cy, w, h = x[:4]
        return np.array([cx - w / 2, cy - h / 2, max(w, 1.0), max(h, 1.0)])

    def _on_match(self, tr, det, rgb):
        x, P = tr.state["x"], tr.state["P"]
        z = self._z(det.bbox_xywh)
        R = np.eye(4) * (self.meas_std * max(z[3], 1.0)) ** 2
        S = self._H @ P @ self._H.T + R
        K = P @ self._H.T @ np.linalg.inv(S)
        tr.state["x"] = x + K @ (z - self._H @ x)
        tr.state["P"] = (np.eye(8) - K @ self._H) @ P


class KltTracker(Tracker):
    """C: KLT optical flow of feature points inside each box, Hungarian assignment.

    Flow runs on a grayscale copy with the long side at ``flow_max_side`` pixels.
    """

    name = "klt"
    uses_frames = True

    def __init__(self, *args, flow_max_side: int = 320, max_points: int = 60,
                 min_points: int = 6, fb_max_px: float = 1.0, **kwargs):
        super().__init__(*args, **kwargs)
        self.flow_max_side, self.max_points = flow_max_side, max_points
        self.min_points, self.fb_max_px = min_points, fb_max_px
        self._prev: np.ndarray | None = None
        self._gray: np.ndarray | None = None
        self._scale = 1.0
        self._lk = {"winSize": (15, 15), "maxLevel": 2,
                    "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 20, 0.03)}

    def _small_gray(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        self._scale = min(1.0, self.flow_max_side / max(h, w))
        gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
        if self._scale < 1.0:
            gray = cv2.resize(gray, (round(w * self._scale), round(h * self._scale)),
                              interpolation=cv2.INTER_AREA)
        return gray

    def _seed(self, tr: Track) -> None:
        if self._gray is None:
            tr.state["pts"] = None
            return
        s = self._scale
        x, y, w, h = (v * s for v in tr.box)
        mask = np.zeros_like(self._gray)
        x0, y0 = max(0, round(x + 0.1 * w)), max(0, round(y + 0.1 * h))
        x1, y1 = min(mask.shape[1], round(x + 0.9 * w)), min(mask.shape[0], round(y + 0.9 * h))
        if x1 <= x0 or y1 <= y0:
            tr.state["pts"] = None
            return
        mask[y0:y1, x0:x1] = 255
        tr.state["pts"] = cv2.goodFeaturesToTrack(self._gray, self.max_points, 0.01, 3, mask=mask)

    def update(self, detections, t, rgb=None):
        if rgb is None:
            raise ValueError("KltTracker needs the RGB frame")
        self._gray = self._small_gray(rgb)
        return super().update(detections, t, rgb)

    def _predict(self, tr, dt, rgb):
        tr.state["flow"] = None
        pts = tr.state.get("pts")
        if self._prev is None or pts is None or len(pts) < self.min_points:
            return tr.box
        nxt, st, _ = cv2.calcOpticalFlowPyrLK(self._prev, self._gray, pts, None, **self._lk)
        back, st2, _ = cv2.calcOpticalFlowPyrLK(self._gray, self._prev, nxt, None, **self._lk)
        fb = np.linalg.norm((back - pts).reshape(-1, 2), axis=1)
        good = (st.ravel() == 1) & (st2.ravel() == 1) & (fb < self.fb_max_px)
        if good.sum() < self.min_points:
            tr.state["pts"] = None
            return tr.box
        p0, p1 = pts.reshape(-1, 2)[good], nxt.reshape(-1, 2)[good]
        shift = np.median(p1 - p0, axis=0) / self._scale
        idx = list(combinations(range(len(p0)), 2))[:200]
        d0 = np.array([np.linalg.norm(p0[i] - p0[j]) for i, j in idx])
        d1 = np.array([np.linalg.norm(p1[i] - p1[j]) for i, j in idx])
        ok = d0 > 1e-3
        scale = float(np.median(d1[ok] / d0[ok])) if ok.any() else 1.0
        x, y, w, h = tr.box
        cx, cy = x + w / 2 + shift[0], y + h / 2 + shift[1]
        w2, h2 = w * scale, h * scale
        box = np.array([cx - w2 / 2, cy - h2 / 2, w2, h2])
        tr.state["pts"] = p1.reshape(-1, 1, 2).astype(np.float32)
        tr.state["flow"] = (shift, scale, (x + w / 2, y + h / 2))
        if tr.keypoints is not None:
            c = np.array([x + w / 2, y + h / 2])
            tr.state["kp_flow"] = (tr.keypoints - c) * scale + c + shift
        return box

    def _flow_box(self, tr):
        if tr.state.get("flow") is None:
            return None
        if tr.state.get("kp_flow") is not None:
            tr.keypoints = tr.state.pop("kp_flow")
        return tr.box

    def _on_birth(self, tr, rgb):
        self._seed(tr)

    def _on_match(self, tr, det, rgb):
        self._seed(tr)

    def _end_frame(self, rgb):
        self._prev = self._gray

    def reset(self):
        super().reset()
        self._prev = None


TRACKERS = {"kalman": KalmanTracker, "iou": IouTracker, "klt": KltTracker}


def create_tracker(name: str, **kwargs) -> Tracker:
    if name not in TRACKERS:
        raise ValueError(f"unknown tracker {name!r}; choose from {sorted(TRACKERS)}")
    return TRACKERS[name](**kwargs)
