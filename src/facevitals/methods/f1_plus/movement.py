"""Movement measurements for F1+ v1.1 (D97), from the same landmarks F1 already has. Reference only, no pulse.

Per frame: the 13 reference features of D76 (two background patches, frame outside the face, head x / y / size /
tilt) plus a head-turn value: nose tip against the middle of the eyes, along the eye line, in eye distances.
Per window: ``movement_index`` = strength of head position and head-turn changes at pulse speed (0.7-3 Hz),
in eye distances. Slow drift is left out on purpose: the pulse band-pass already removes it.
"""

from __future__ import annotations

import numpy as np

from facevitals.rppg.classical.artefact import _filt, reference_features, reference_matrix

__all__ = ["N_MOVE", "movement_columns", "movement_features", "movement_index"]

N_MOVE = 14
CX, CY, EYE, TURN = 9, 10, 11, 13
NOSE_TIP, EYE_R, EYE_L = 1, 33, 263


def movement_features(rgb: np.ndarray, landmarks: np.ndarray | None) -> np.ndarray:
    """14 values for one frame, NaN where not measurable."""
    turn = np.nan
    if landmarks is not None and landmarks.shape[0] >= 468:
        r, e, n = landmarks[EYE_R], landmarks[EYE_L], landmarks[NOSE_TIP]
        v = e - r
        d2 = float(v @ v)
        if d2 > 0:
            turn = float((n - (r + e) / 2) @ v) / d2
    return np.append(reference_features(rgb, landmarks), turn)


def movement_index(win: np.ndarray, fs: float) -> float:
    """Movement at pulse speed in one evenly sampled window (n x 14); NaN if the head was not measured."""
    m = win[:, [CX, CY, EYE, TURN]]
    if not np.isfinite(m).all():
        return float("nan")
    eye = np.median(m[:, 2])
    x = [_filt(c - c.mean(), fs, "smoothness_priors", 0.5, (0.7, 3.0), 2) for c in (m[:, 0] / eye, m[:, 1] / eye, m[:, 3])]
    return float(np.sqrt(sum(np.mean(c**2) for c in x)))


def movement_columns(win: np.ndarray, fs: float) -> np.ndarray:
    """Reference signals of one window (n x k), filtered exactly like the pulse."""
    cols = reference_matrix(win[:, :13], fs)
    turn = win[:, TURN]
    if np.isfinite(turn).all() and np.ptp(turn) > 0:
        cols = np.column_stack([cols, _filt(turn - turn.mean(), fs, "smoothness_priors", 0.5, (0.7, 3.0), 2)])
    return cols
