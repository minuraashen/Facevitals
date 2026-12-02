"""Amplitude-selective filtering, ASF (Wang, den Brinker, Stuijk & de Haan, Biomed. Opt. Express
8(3):1965, 2017; local docs/references/1965.pdf). Research candidate P3-2 (D65).

Algorithm 1 on one window of RGB means C (L x 3 here, rows = samples):
    C~ = C / mean(C) - 1                                  (Eq. 4)
    F  = FFT(C~) / L                                      (Eq. 5)
    W_n = 1 if |F_R,n| < a_max else delta / |F_R,n|      (Eq. 6; R decides for all channels)
    F^ = W * F                                            (Eq. 7)
    C^ = mean(C) * (IFFT(F^) + 1)                         (Eq. 8)
Defaults a_max = 0.002, delta = 0.0001 (paper). Scaling (D65): the threshold is applied to the
L-normalised amplitude exactly as printed; reconstruction applies W to the unscaled FFT, so an
all-pass W returns the input exactly (the printed fft/L followed by ifft would shrink the AC by L).
"""

from __future__ import annotations

import numpy as np

from facevitals.rppg.classical._common import MIN_MEAN, check_rgb

__all__ = ["A_MAX", "DELTA", "asf", "asf_weights"]

A_MAX, DELTA = 0.002, 0.0001


def asf_weights(red_norm: np.ndarray, a_max: float = A_MAX, delta: float = DELTA) -> np.ndarray:
    """Eq. 5-6: weights (L,) from the temporally normalised R channel."""
    amp = np.abs(np.fft.fft(red_norm)) / red_norm.size
    w = np.ones_like(amp)
    big = amp >= a_max
    w[big] = delta / amp[big]
    return w


def asf(rgb: np.ndarray, a_max: float = A_MAX, delta: float = DELTA) -> np.ndarray:
    """Filtered RGB (L x 3) with the channel means kept; input returned unchanged if unusable."""
    c = check_rgb(rgb)
    mean = c.mean(axis=0)
    if c.shape[0] < 3 or not np.all(mean > MIN_MEAN):
        return c.copy()
    cn = c / mean - 1.0
    w = asf_weights(cn[:, 0], a_max, delta)
    filt = np.real(np.fft.ifft(np.fft.fft(cn, axis=0) * w[:, None], axis=0))
    return mean * (filt + 1.0)
