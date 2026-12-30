"""Front end: video -> per-frame, per-ROI RGB traces + artefact references (the cached intermediate).

Face: MediaPipe Face Landmarker (478 points, Tasks API, VIDEO/tracking mode [43]) at ~10 Hz on a small
detection copy. Landmarks are One-Euro smoothed at keyframes and linearly interpolated for the frames in
between (frames are buffered until the next keyframe, so the ROI moves smoothly at frame rate; online
this costs ~100 ms of latency). A CLAHE copy is used for detection only when the frame is dark
(docs/13 §8: never on the signal path). If no face is found at the start, rotations are tried.
"""
from __future__ import annotations

import json
import os
import time

os.environ.setdefault("GLOG_minloglevel", "2")   # quieten MediaPipe C++ logging
from dataclasses import dataclass, field

import cv2
import numpy as np

from .config import Config, LANDMARKER_TASK
from .constraints import FrameDegrader, c5_encode, parse_condition
from .roi import ALL_NAMES, HOLES, OVAL, REGIONS, RoiSampler, frame_mean, motion_features

# landmark indices kept for roi_data (ROI polygons at landmark keyframes, ~10 Hz)
ROI_POINT_IDX = sorted(set(OVAL) | {i for v in REGIONS.values() for i in v} | {i for v in HOLES.values() for i in v})
from .video import iter_frames

ROTATIONS = [None, cv2.ROTATE_180, cv2.ROTATE_90_CLOCKWISE, cv2.ROTATE_90_COUNTERCLOCKWISE]


class OneEuro:
    def __init__(self, mincut=1.0, beta=0.05, dcut=1.0):
        self.mc, self.b, self.dc = mincut, beta, dcut
        self.x = self.dx = self.t = None

    @staticmethod
    def _a(cut, dt):
        r = 2 * np.pi * cut * dt
        return r / (r + 1)

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t):
        if self.x is None:
            self.x, self.dx, self.t = x, np.zeros_like(x), t
            return x
        dt = max(t - self.t, 1e-3)
        self.t = t
        dx = (x - self.x) / dt
        ad = self._a(self.dc, dt)
        self.dx = ad * dx + (1 - ad) * self.dx
        a = self._a(self.mc + self.b * np.abs(self.dx), dt)
        self.x = a * x + (1 - a) * self.x
        return self.x


class Landmarker:
    """Thin wrapper over the MediaPipe Tasks FaceLandmarker in VIDEO mode."""

    def __init__(self, min_conf: float = 0.4):
        import mediapipe as mp
        from mediapipe.tasks import python as mpt
        from mediapipe.tasks.python import vision
        self.mp = mp
        opts = vision.FaceLandmarkerOptions(
            base_options=mpt.BaseOptions(model_asset_path=str(LANDMARKER_TASK)),
            running_mode=vision.RunningMode.VIDEO, num_faces=1,
            min_face_detection_confidence=min_conf, min_face_presence_confidence=min_conf,
            min_tracking_confidence=min_conf)
        self.lm = vision.FaceLandmarker.create_from_options(opts)
        self.last_ms = -1

    def detect(self, bgr_small: np.ndarray, t: float):
        ms = max(int(t * 1000), self.last_ms + 1)
        self.last_ms = ms
        rgb = np.ascontiguousarray(cv2.cvtColor(bgr_small, cv2.COLOR_BGR2RGB))
        res = self.lm.detect_for_video(self.mp.Image(image_format=self.mp.ImageFormat.SRGB, data=rgb), ms)
        if not res.face_landmarks:
            return None
        h, w = bgr_small.shape[:2]
        return np.array([[p.x * w, p.y * h] for p in res.face_landmarks[0]], np.float64)

    def close(self):
        self.lm.close()


@dataclass
class Traces:
    """Per-frame front-end output. rgb: T x len(ALL_NAMES) x 3 (RGB means), NaN where no face."""
    video: str
    condition: str
    t: list = field(default_factory=list)
    rgb: list = field(default_factory=list)
    cnt: list = field(default_factory=list)
    motion: list = field(default_factory=list)
    box: list = field(default_factory=list)
    face_ok: list = field(default_factory=list)
    enhanced: list = field(default_factory=list)
    kf_t: list = field(default_factory=list)          # landmark keyframe times
    kf_pts: list = field(default_factory=list)        # ROI polygon points at keyframes (len(ROI_POINT_IDX) x 2)
    fskin: list = field(default_factory=list)         # geometric full-face region RGB mean (skin-ROI ablation)
    fskin_cnt: list = field(default_factory=list)
    skin_corr: list = field(default_factory=list)     # 3x3 RGB correlation of the skin pixels (2SR baseline)
    skin_frozen: list = field(default_factory=list)   # skin polygon with a frozen skin model (skin-ROI ablation)
    skin_frozen_cnt: list = field(default_factory=list)
    meta: dict = field(default_factory=dict)

    def arrays(self) -> dict:
        return dict(t=np.array(self.t), rgb=np.array(self.rgb).reshape(-1, len(ALL_NAMES), 3),
                    cnt=np.array(self.cnt).reshape(-1, len(ALL_NAMES)), motion=np.array(self.motion).reshape(-1, 4),
                    box=np.array(self.box).reshape(-1, 4), face_ok=np.array(self.face_ok, bool),
                    enhanced=np.array(self.enhanced, bool), names=np.array(ALL_NAMES),
                    kf_t=np.array(self.kf_t, float),
                    kf_pts=np.array(self.kf_pts, np.float32).reshape(-1, len(ROI_POINT_IDX), 2),
                    kf_idx=np.array(ROI_POINT_IDX, np.int32),
                    fskin=np.array(self.fskin, float).reshape(-1, 3), fskin_cnt=np.array(self.fskin_cnt, float),
                    skin_corr=np.array(self.skin_corr, float).reshape(-1, 3, 3),
                    skin_frozen=np.array(self.skin_frozen, float).reshape(-1, 3),
                    skin_frozen_cnt=np.array(self.skin_frozen_cnt, float))

    def save(self, path: str):
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        np.savez_compressed(path, **self.arrays(), video=self.video, condition=self.condition,
                            meta=np.array([json.dumps(self.meta, default=str)]))


def save_arrays(path: str, a: dict) -> None:
    """Save a trace-array dict (e.g. one derived by constraints.ondevice_traces) in the cache format."""
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    arr = {k: v for k, v in a.items() if k != "meta"}
    np.savez_compressed(path, **arr, meta=np.array([json.dumps(a.get("meta") or {}, default=str)]))


def load_traces(path: str) -> dict:
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    out["meta"] = json.loads(str(d["meta"][0]))
    return out


class _Branch:
    """Front-end state for one constraint condition fed from a shared decode (decode once, many branches)."""

    def __init__(self, video: str, condition: str, cfg: Config, seed: int, on_frame=None):
        fe = self.fe = cfg.front
        self.degrade = FrameDegrader(condition, cfg.c1, seed=seed)
        self.lmk = Landmarker(fe.min_conf)
        self.sampler = RoiSampler(fe.crop_face_px, fe.skin_chroma_tol, fe.skin_min_keep)
        self.smooth = OneEuro(fe.one_euro_mincut, fe.one_euro_beta)
        self.clahe = cv2.createCLAHE(2.0, (8, 8))
        self.tr = Traces(video=video, condition=condition)
        self.on_frame = on_frame
        self.rot = None                  # chosen rotation (None = as decoded)
        self.rot_decided = False
        self.L_prev = self.t_prev = None  # last keyframe landmarks (full-frame px) and time
        self.last_ok_t = -1e9
        self.pending = []                # frames waiting for the next keyframe: (t, frame, small, scale)
        self.next_kf_t = -1.0
        self.shape = None
        self.seed = seed

    def _detect(self, small, t):
        L = self.lmk.detect(small, t)
        enh = False
        if L is None and small.mean() < self.fe.dark_luma:   # detection-only enhancement in the dark
            ycc = cv2.cvtColor(small, cv2.COLOR_BGR2YCrCb)
            ycc[..., 0] = self.clahe.apply(ycc[..., 0])
            L = self.lmk.detect(cv2.cvtColor(ycc, cv2.COLOR_YCrCb2BGR), t + 1e-4)
            enh = L is not None
        return L, enh

    def _emit(self, t, frame, small, s, L, ok, enh):
        tr = self.tr
        if L is None:
            tr.t.append(t); tr.rgb.append(np.full((len(ALL_NAMES), 3), np.nan)); tr.cnt.append(np.zeros(len(ALL_NAMES)))
            tr.motion.append(np.full(4, np.nan)); tr.box.append(np.full(4, np.nan))
            tr.face_ok.append(False); tr.enhanced.append(enh)
            tr.fskin.append(np.full(3, np.nan)); tr.fskin_cnt.append(0.0); tr.skin_corr.append(np.full((3, 3), np.nan))
            tr.skin_frozen.append(np.full(3, np.nan)); tr.skin_frozen_cnt.append(0.0)
            if self.on_frame: self.on_frame(frame, t, None, None)
            return
        means, counts, box, aux = self.sampler.sample(frame, L, update_gate=ok)
        tr.fskin.append(aux["fskin"]); tr.fskin_cnt.append(aux["fskin_cnt"]); tr.skin_corr.append(aux["skin_corr"])
        tr.skin_frozen.append(aux["skin_frozen"]); tr.skin_frozen_cnt.append(aux["skin_frozen_cnt"])
        means[-1] = frame_mean(small, np.array(box, float) * s)
        tr.t.append(t); tr.rgb.append(means); tr.cnt.append(counts); tr.motion.append(motion_features(L))
        tr.box.append(np.array(box, float)); tr.face_ok.append(ok); tr.enhanced.append(enh)
        if self.on_frame: self.on_frame(frame, t, L, box)

    def push(self, t, raw):
        fe = self.fe
        frame = self.degrade(raw)
        if self.rot is not None:
            frame = cv2.rotate(frame, self.rot)
        H, W = frame.shape[:2]
        self.shape = (H, W)
        s = min(1.0, fe.detect_max_side / max(H, W))
        small = cv2.resize(frame, (int(W * s), int(H * s)), interpolation=cv2.INTER_AREA) if s < 1 else frame
        if t < self.next_kf_t:
            self.pending.append((t, frame, small, s))
            return
        # ---- keyframe
        self.next_kf_t = t + 1.0 / fe.landmark_hz - 1e-6
        Ls, enh = self._detect(small, t)
        if Ls is None and not self.rot_decided and t < 2.0:      # no face early on: try other orientations
            for r in ROTATIONS[1:]:
                Lr, _ = self._detect(cv2.rotate(small, r), t + 2e-4)
                if Lr is not None:
                    self.rot, self.rot_decided = r, True
                    frame, small = cv2.rotate(frame, r), cv2.rotate(small, r)
                    self.shape = frame.shape[:2]
                    Ls = Lr
                    self.pending = [(pt, cv2.rotate(pf, r), cv2.rotate(ps, r), psc) for pt, pf, ps, psc in self.pending]
                    break
        if Ls is not None:
            self.rot_decided = True
            L = self.smooth(Ls / s, t)
            if self.L_prev is None or t - self.t_prev > fe.hold_s * 2:
                for pt, pf, ps, psc in self.pending:              # nothing to interpolate from: hold current
                    self._emit(pt, pf, ps, psc, L, False, False)
            else:
                for pt, pf, ps, psc in self.pending:
                    a = (pt - self.t_prev) / max(t - self.t_prev, 1e-6)
                    self._emit(pt, pf, ps, psc, (1 - a) * self.L_prev + a * L, False, False)
            self.pending = []
            self._emit(t, frame, small, s, L, True, enh)
            self.tr.kf_t.append(t)
            self.tr.kf_pts.append(L[ROI_POINT_IDX].astype(np.float32))
            self.L_prev, self.t_prev, self.last_ok_t = L, t, t
        else:
            for pt, pf, ps, psc in self.pending + [(t, frame, small, s)]:
                held = self.L_prev if (self.L_prev is not None and pt - self.last_ok_t <= fe.hold_s) else None
                self._emit(pt, pf, ps, psc, held, False, enh)
            self.pending = []
            if t - self.last_ok_t > fe.hold_s:
                self.smooth.reset()
                self.L_prev = None

    def finish(self, extra_meta: dict, secs: float) -> Traces:
        for pt, pf, ps, psc in self.pending:                      # flush the tail: hold last landmarks
            held = self.L_prev if (self.L_prev is not None and pt - self.last_ok_t <= self.fe.hold_s * 2) else None
            self._emit(pt, pf, ps, psc, held, False, False)
        self.pending = []
        self.lmk.close()
        self.tr.meta = dict(shape=self.shape, rotation=None if self.rot is None else int(self.rot),
                            secs=round(secs, 2), n=len(self.tr.t), seed=self.seed, **extra_meta)
        return self.tr


def extract_multi(video_path: str, conditions: list, cfg: Config | None = None, seeds: list | None = None,
                  tmp_dir: str | None = None, on_frame=None) -> list:
    """Run several frame-level conditions (base, C1, C4 and their combinations) from ONE decode.
    A C5 condition needs its own encoded source, so it must be passed alone."""
    cfg = cfg or Config()
    seeds = seeds or [0] * len(conditions)
    c5 = [c for c in conditions if "c5" in parse_condition(c)]
    if c5 and len(conditions) > 1:
        raise ValueError("C5 conditions need their own decode: call extract() for each")
    src, c5info, tmp = str(video_path), None, None
    if c5:                                         # real encode under the bandwidth budget, then read back
        tmp, c5info = c5_encode(src, parse_condition(c5[0])["c5"], cfg.c5, tmp_dir)
        src = tmp
    name = os.path.basename(str(video_path))
    branches = [_Branch(name, c, cfg, sd, on_frame) for c, sd in zip(conditions, seeds)]
    t0 = time.time()
    try:
        for t, frame in iter_frames(src, cfg.front.max_fps):
            for b in branches:
                b.push(t, frame)
    finally:
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass
    secs = time.time() - t0
    return [b.finish(dict(c5=c5info), secs) for b in branches]


def extract(video_path: str, condition: str = "base", cfg: Config | None = None, seed: int = 0,
            tmp_dir: str | None = None, on_frame=None) -> Traces:
    """Run the front end on one video under one constraint condition.
    on_frame(frame, t, landmarks_or_None, box) is an optional callback (demo video / visualisation)."""
    return extract_multi(video_path, [condition], cfg, [seed], tmp_dir, on_frame)[0]
