"""Multi-subregion RGB extraction from the cached face crops + tracked landmarks (vectorised, float32).

Eight anatomical subregions (4 forehead, 4 cheek) are built from the repository's landmark polygons on the 36x36
face-box crop (area-averaged, so region means equal the full-resolution means up to the box resampling). Pixels are
excluded when saturated/black or when their chroma departs from the clip's skin median (hair, eyes, mouth edges,
specular highlights, background). Outputs per frame: regional RGB mean/variance, valid pixel count, saturated fraction,
tracking confidence, rigid motion, background illumination and the real timestamps."""
from __future__ import annotations

import os
from pathlib import Path

import cv2
import numpy as np

from facevitals.roi import HOLES, OVAL, REGIONS

REGION_NAMES = ["fh_ul", "fh_ur", "fh_ll", "fh_lr", "rc_up", "rc_lo", "lc_up", "lc_lo"]
CROP = 36


def _poly(pts: np.ndarray, idx: list, kidx: dict) -> np.ndarray:
    return pts[[kidx[i] for i in idx]]


def keyframe_masks(kf_pts: np.ndarray, kf_idx: np.ndarray, box_at_kf: np.ndarray) -> np.ndarray:
    """[K,8,1296] bool masks in crop coordinates. box_at_kf [K,4] = (x0,y0,w,h) of the face box at each keyframe."""
    kidx = {int(i): j for j, i in enumerate(kf_idx)}
    K = len(kf_pts)
    out = np.zeros((K, 8, CROP * CROP), bool)
    for k in range(K):
        x0, y0, w, h = box_at_kf[k]
        if w < 8 or h < 8:
            continue
        P = np.round((kf_pts[k] - [x0, y0]) * [CROP / w, CROP / h]).astype(np.int32)
        holes = np.zeros((CROP, CROP), np.uint8)
        for hl in HOLES.values():
            cv2.fillPoly(holes, [_poly(P, hl, kidx)], 1)
        regs = {}
        for name in ("lfh", "ufh", "rmal", "lmal"):
            m = np.zeros((CROP, CROP), np.uint8)
            cv2.fillPoly(m, [_poly(P, REGIONS[name], kidx)], 1)
            regs[name] = m.astype(bool) & ~holes.astype(bool)
        xs, ys = np.meshgrid(np.arange(CROP), np.arange(CROP))
        sub = []
        for name in ("ufh", "lfh"):                         # forehead: left / right halves of each band
            m = regs[name]
            cx = xs[m].mean() if m.any() else CROP / 2
            sub += [m & (xs < cx), m & (xs >= cx)]
        for name in ("rmal", "lmal"):                       # cheeks: upper / lower halves
            m = regs[name]
            cy = ys[m].mean() if m.any() else CROP / 2
            sub += [m & (ys < cy), m & (ys >= cy)]
        out[k] = np.stack([s.reshape(-1) for s in sub])
    return out


def extract_regions(cache: dict, tol: int = 12) -> dict:
    """cache: arrays of the preprocessing npz (t, crops, skin, box, rgb, motion, kf_t, kf_pts, kf_idx, face_ok, sat)."""
    t = cache["t"].astype(np.float64)
    T = len(t)
    crops = cache["crops"].reshape(T, -1, 3).astype(np.float32)            # RGB
    box = cache["box"].astype(np.float64)
    kf_t = cache["kf_t"]
    ki = np.clip(np.searchsorted(kf_t, t), 1, max(len(kf_t) - 1, 1)) if len(kf_t) > 1 else np.zeros(T, int)
    if len(kf_t) > 1:
        ki = np.where(np.abs(kf_t[ki - 1] - t) <= np.abs(kf_t[ki] - t), ki - 1, ki)
    ki = ki.astype(int)
    fi_kf = np.clip(np.searchsorted(t, kf_t), 0, T - 1)
    masks = keyframe_masks(cache["kf_pts"], cache["kf_idx"], box[fi_kf])    # [K,8,P]
    Mf = masks[ki].astype(np.float32)                                      # [T,8,P]
    ok = np.isfinite(box).all(1)
    # pixel validity and chroma gate (relative to the clip's own skin chroma: skin-tone independent)
    mx, mn = crops.max(2), crops.min(2)
    valid = ((mx < 250) & (mn > 2)).astype(np.float32)
    R, G, B = crops[..., 0], crops[..., 1], crops[..., 2]
    Cr = 0.5 * R - 0.4187 * G - 0.0813 * B
    Cb = -0.1687 * R - 0.3313 * G + 0.5 * B
    skin = cache["skin"].reshape(T, -1).astype(bool) & (valid > 0)
    sel = skin & ok[:, None]
    if sel.sum() > 100:
        c0, b0 = np.median(Cr[sel]), np.median(Cb[sel])
    else:
        c0, b0 = np.median(Cr), np.median(Cb)
    gate = (np.abs(Cr - c0) < tol) & (np.abs(Cb - b0) < tol)
    W = Mf * (valid * gate)[:, None, :]
    cnt = W.sum(2)
    ok_reg = cnt >= 6
    den = np.maximum(cnt, 1.0)[..., None]
    mean = np.einsum("trp,tpc->trc", W, crops) / den
    var = np.maximum(np.einsum("trp,tpc->trc", W, crops * crops) / den - mean ** 2, 0)
    area = np.maximum(Mf.sum(2), 1.0)
    sat = (Mf * (1.0 - valid)[:, None, :]).sum(2) / area
    mean[~ok_reg] = np.nan
    # tracking confidence: valid face box x proximity to a landmark keyframe (landmarks are interpolated in between)
    dist = np.abs(kf_t[ki] - t) if len(kf_t) else np.full(T, 1.0)
    conf = (ok.astype(np.float32) * np.exp(-dist / 0.5)).astype(np.float32)
    return dict(t=t, reg_mean=mean.astype(np.float32), reg_var=var.astype(np.float32), reg_cnt=cnt.astype(np.float32),
                reg_sat=sat.astype(np.float32), track_conf=conf, motion=cache["motion"].astype(np.float32),
                bg=cache["rgb"][:, 5:8].astype(np.float32), face_ok=ok, names=np.array(REGION_NAMES))
