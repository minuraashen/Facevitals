# ruff: noqa: C408 - style of the ported code kept, so it stays comparable with main
"""Video ingest: frames with true timestamps, orientation metadata applied, high-fps binning."""
from __future__ import annotations

import cv2
import numpy as np


def probe(path: str) -> dict:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    info = dict(fps=cap.get(cv2.CAP_PROP_FPS), frames=int(cap.get(cv2.CAP_PROP_FRAME_COUNT)),
                width=int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), height=int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)))
    cap.release()
    return info


def iter_frames(path: str, max_fps: float = 30.0):
    """Yield (t_seconds, frame_bgr_uint8). OpenCV applies rotation metadata (CAP_PROP_ORIENTATION_AUTO).

    Timestamps come from the container (CAP_PROP_POS_MSEC), so variable frame rate and dropped frames do
    not bias HR (docs/13 §8, §10). Sources faster than max_fps (e.g. a 240 fps slow-motion clip) are
    box-averaged into 1/max_fps bins: an anti-alias low-pass that also averages sensor noise.
    """
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise OSError(f"cannot open video {path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    binning = fps > 1.5 * max_fps
    acc, acc_n, acc_bin, acc_t = None, 0, None, 0.0
    last_t = -1.0
    i = 0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
        if not np.isfinite(t) or t <= last_t:          # broken or non-increasing stamps: fall back to index
            t = max(last_t + 1e-3, i / fps)
        last_t = t
        i += 1
        if not binning:
            yield t, f
            continue
        b = int(t * max_fps)
        if acc_bin is not None and b != acc_bin:
            yield acc_t / acc_n, np.round(acc / acc_n).astype(np.uint8)
            acc, acc_n = None, 0
        if acc is None:
            acc, acc_n, acc_t, acc_bin = f.astype(np.float32), 1, t, b
        else:
            acc += f
            acc_n += 1
            acc_t += t
    if binning and acc is not None:
        yield acc_t / acc_n, np.round(acc / acc_n).astype(np.uint8)
    cap.release()
