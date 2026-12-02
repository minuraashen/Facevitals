"""OMIT: orthogonal matrix image transformation (Casado & Bordallo Lopez, Face2PPG, IEEE JBHI 2023).

**The paper is not in ``docs/references``.** Implemented from the method's published description
as used in the open pyVHR toolbox: X = RGB samples (3 x T, raw means); QR decomposition X = QR;
s = first column of Q (unit vector along the dominant, intensity-like colour direction);
P = I - s s^T removes that direction; Y = P X; pulse = second row (green) of Y, mean removed.
Not verified line by line against the paper text (an Experiment 2 candidate only).
Applied to the whole input window (no overlap-add); band-pass is applied by ``extract_waveform``.
"""

from __future__ import annotations

import numpy as np

from facevitals.rppg.classical._common import check_rgb

__all__ = ["omit"]


def omit(rgb: np.ndarray, fs: float) -> np.ndarray:
    """OMIT pulse signal (T,) from T x 3 RGB. ``fs`` unused (kept for the common signature)."""
    x = check_rgb(rgb).T  # 3 x T
    if x.shape[1] < 3:
        return np.zeros(x.shape[1])
    q, _ = np.linalg.qr(x)
    s = q[:, :1]
    y = (np.eye(3) - s @ s.T) @ x
    out = y[1]
    return out - out.mean()
