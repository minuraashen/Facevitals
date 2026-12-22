"""Facial ROIs on the MediaPipe 478-point mesh, skin gating and per-frame RGB means.

Regions follow Kim 2021 [27] (best: malar, glabella, lower/upper medial forehead) plus one large
full-skin mask (face oval minus eyes/brows and mouth), which measured best in the SP Cup study (docs/14, archived).
Two background patches beside the face and the global frame mean are artefact references
(Tarassenko [31], Li [09]).
"""
from __future__ import annotations

import cv2
import numpy as np

REGIONS = {
    "lfh": [70, 63, 105, 66, 107, 9, 336, 296, 334, 293, 300, 333, 299, 337, 151, 108, 69, 104],   # glabella + lower medial forehead
    "ufh": [104, 69, 108, 151, 337, 299, 333, 332, 297, 338, 10, 109, 67, 103],                    # upper medial forehead
    "rmal": [116, 117, 118, 100, 126, 142, 36, 205, 187, 123],                                      # right malar (subject's right)
    "lmal": [345, 346, 347, 329, 355, 371, 266, 425, 411, 352],                                     # left malar
}
OVAL = [10, 338, 297, 332, 284, 251, 389, 356, 454, 323, 361, 288, 397, 365, 379, 378, 400, 377, 152, 148,
        176, 149, 150, 136, 172, 58, 132, 93, 234, 127, 162, 21, 54, 103, 67, 109]
HOLES = {
    "reye": [70, 63, 105, 66, 107, 55, 193, 245, 128, 121, 120, 119, 118, 117, 111, 35, 124, 46, 53, 52, 65],
    "leye": [300, 293, 334, 296, 336, 285, 417, 465, 357, 350, 349, 348, 347, 346, 340, 265, 353, 276, 283, 282, 295],
    "mouth": [57, 186, 92, 165, 167, 164, 393, 391, 322, 410, 287, 273, 335, 406, 313, 18, 83, 182, 106, 43],
}
ROI_NAMES = ["skin", "lfh", "ufh", "rmal", "lmal"]          # signal ROIs
REF_NAMES = ["bg_l", "bg_r", "frame"]                      # artefact references
ALL_NAMES = ROI_NAMES + REF_NAMES
EYE_R, EYE_L = 33, 263                                     # outer eye corners (roll / scale)


def face_box(L: np.ndarray, W: int, H: int, pad: int = 2):
    x0, y0 = np.floor(L[OVAL].min(0)).astype(int) - pad
    x1, y1 = np.ceil(L[OVAL].max(0)).astype(int) + pad
    return max(x0, 0), max(y0, 0), min(x1, W), min(y1, H)


def motion_features(L: np.ndarray) -> np.ndarray:
    """Head pose proxies from landmarks: centre x, y, scale (inter-ocular), roll (rad)."""
    c = L[OVAL].mean(0)
    v = L[EYE_L] - L[EYE_R]
    return np.array([c[0], c[1], np.hypot(*v), np.arctan2(v[1], v[0])])


class RoiSampler:
    """Builds masks on a downscaled face crop and returns skin-gated mean RGB per ROI.

    The skin gate (YCrCb chroma within +/-tol of the face's own median) is relative to the subject's
    skin, so it needs no skin-tone thresholds; its centre is updated only at landmark keyframes and held
    in between, so the pixel set does not flicker frame to frame.
    """

    def __init__(self, crop_face_px: int = 192, chroma_tol: int = 12, min_keep: float = 0.3):
        self.crop_px, self.tol, self.min_keep = crop_face_px, chroma_tol, min_keep
        self.gate_c = None   # (median Cr, median Cb)

    def sample(self, frame: np.ndarray, L: np.ndarray, update_gate: bool):
        """frame: BGR uint8 (degraded, full frame). L: 478x2 landmarks in frame pixels.
        Returns (means[len(ALL_NAMES),3] RGB float, counts[len(ALL_NAMES)], box)."""
        H, W = frame.shape[:2]
        x0, y0, x1, y1 = face_box(L, W, H)
        means = np.full((len(ALL_NAMES), 3), np.nan)
        counts = np.zeros(len(ALL_NAMES))
        fw, fh = x1 - x0, y1 - y0
        if fw < 8 or fh < 8:
            return means, counts, (x0, y0, fw, fh)
        q = min(1.0, self.crop_px / fw)
        crop = frame[y0:y1, x0:x1]
        if q < 1:
            crop = cv2.resize(crop, (max(2, int(fw * q)), max(2, int(fh * q))), interpolation=cv2.INTER_AREA)
        sx, sy = crop.shape[1] / fw, crop.shape[0] / fh
        Lc = np.round((L - [x0, y0]) * [sx, sy]).astype(np.int32)

        ycc = cv2.cvtColor(crop, cv2.COLOR_BGR2YCrCb)
        cr, cb = ycc[..., 1].astype(np.int16), ycc[..., 2].astype(np.int16)
        valid = (crop.max(2) < 250) & (crop.min(2) > 2)          # no saturated / black pixels

        skin = np.zeros(crop.shape[:2], np.uint8)
        cv2.fillPoly(skin, [Lc[OVAL]], 1)
        for idx in HOLES.values():
            cv2.fillPoly(skin, [Lc[idx]], 0)
        skin = skin.astype(bool)
        if update_gate or self.gate_c is None:
            sel = skin & valid
            if sel.sum() > 20:
                self.gate_c = (np.median(cr[sel]), np.median(cb[sel]))
        gate = valid
        if self.gate_c is not None:
            g2 = valid & (np.abs(cr - self.gate_c[0]) < self.tol) & (np.abs(cb - self.gate_c[1]) < self.tol)
            gate = g2

        def mean_of(mask):
            m = mask & gate
            if m.sum() < self.min_keep * max((mask & valid).sum(), 1):
                m = mask & valid                                   # gate too strict (e.g. very dark): skip it
            n = int(m.sum())
            if n < 4:
                return np.full(3, np.nan), 0
            return crop[m].astype(np.float64).mean(0)[::-1], n   # BGR -> RGB

        means[0], counts[0] = mean_of(skin)
        for k, name in enumerate(ROI_NAMES[1:], start=1):
            m = np.zeros(crop.shape[:2], np.uint8)
            cv2.fillPoly(m, [Lc[REGIONS[name]]], 1)
            means[k], counts[k] = mean_of(m.astype(bool))

        # background patches left and right of the face, same height band (artefact references)
        bw = int(0.35 * fw)
        by0, by1 = y0 + fh // 4, min(y0 + fh // 4 + bw, H)
        for k, bx0 in ((len(ROI_NAMES), x0 - int(1.2 * bw)), (len(ROI_NAMES) + 1, x1 + int(0.2 * bw))):
            if bw >= 4 and bx0 >= 0 and bx0 + bw <= W and by1 - by0 >= 4:
                patch = cv2.resize(frame[by0:by1, bx0:bx0 + bw], (16, 16), interpolation=cv2.INTER_AREA)
                means[k] = patch.reshape(-1, 3).mean(0)[::-1]
                counts[k] = bw * (by1 - by0)
        return means, counts, (x0, y0, fw, fh)


def frame_mean(frame_small: np.ndarray, box_small=None) -> np.ndarray:
    """Global mean RGB of a (detection-size) frame outside the face box (so it carries no pulse):
    exposure / white-balance / codec reference."""
    if box_small is None:
        return frame_small.reshape(-1, 3).mean(0)[::-1]
    x0, y0, w, h = (int(v) for v in box_small)
    m = np.ones(frame_small.shape[:2], bool)
    m[max(y0, 0):y0 + h, max(x0, 0):x0 + w] = False
    if m.sum() < 16:
        return np.full(3, np.nan)
    return frame_small[m].astype(np.float64).mean(0)[::-1]
