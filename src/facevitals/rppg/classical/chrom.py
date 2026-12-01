"""CHROM: chrominance-based rPPG (de Haan & Jeanne, IEEE TBME 2013; local: dehaan2013.pdf).

Per interval: normalize each channel by its interval mean (eq. 2); ``Xs = 3Rn - 2Gn``,
``Ys = 1.5Rn + Gn - 1.5Bn``; band-pass to ``Xf``, ``Yf``; ``alpha = std(Xf) / std(Yf)``;
``S = Xf - alpha * Yf`` (eqs. 14-15). Each interval's ``S`` is multiplied by a Hann window
and overlap-added with a hop of half the interval (Fig. 5). The paper found ~1.6 s
(32 frames at 20 fps) best for chrominance methods.

Choices (ours): the interval is rounded up to an even sample count; the Butterworth order and
band follow our common settings (the paper's in-method filter details are not specified;
its SNR analysis used an FIR 40-240 bpm filter). If ``std(Yf)`` is ~0, alpha is 0. Samples
after the last full interval stay zero.
"""

from __future__ import annotations

import numpy as np
from scipy.signal.windows import hann

from facevitals.rppg.classical._common import MIN_MEAN, MIN_STD, check_rgb, window_length
from facevitals.signal.filters import HR_BAND_HZ, bandpass

__all__ = ["chrom"]


def chrom(
    rgb: np.ndarray,
    fs: float,
    window_s: float = 1.6,
    band: tuple[float, float] = HR_BAND_HZ,
    order: int = 2,
) -> np.ndarray:
    """CHROM pulse signal (T,). Returns zeros if the input is shorter than one interval."""
    c = check_rgb(rgb)
    n = c.shape[0]
    length = window_length(window_s, fs)
    length += length % 2
    out = np.zeros(n)
    if n < length:
        return out

    hop = length // 2
    taper = hann(length, sym=False)
    for start in range(0, n - length + 1, hop):
        seg = c[start : start + length]
        mean = seg.mean(axis=0)
        if not np.all(mean > MIN_MEAN):
            continue
        rn, gn, bn = (seg / mean).T
        xf = bandpass(3.0 * rn - 2.0 * gn, fs, band, order)
        yf = bandpass(1.5 * rn + gn - 1.5 * bn, fs, band, order)
        sd_y = yf.std()
        alpha = xf.std() / sd_y if sd_y > MIN_STD else 0.0
        s = xf - alpha * yf
        out[start : start + length] += taper * (s - s.mean())
    return out
