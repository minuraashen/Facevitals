"""Band-pass filtering for pulse signals.

Default: zero-phase Butterworth (``sosfiltfilt``) applied to a whole analysis window. Zero-phase
uses samples on both sides inside the window only; the HR result is reported at the window
end, so there is no look-ahead past the output time. A causal variant is a planned comparison
(``docs/archive/round1/ROUND1_WORKPLAN.md``, section 2).
"""

from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

__all__ = ["HR_BAND_HZ", "bandpass"]

#: Official HR band: 42-180 bpm.
HR_BAND_HZ: tuple[float, float] = (0.7, 3.0)

#: Upper cut-off is limited to this fraction of Nyquist when the band does not fit.
_NYQUIST_MARGIN = 0.95


def _default_padlen(sos: np.ndarray) -> int:
    # Same formula scipy uses for sosfiltfilt's default padlen.
    zeros = min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    return 3 * (2 * len(sos) + 1 - zeros)


def bandpass(
    x: np.ndarray,
    fs: float,
    band: tuple[float, float] = HR_BAND_HZ,
    order: int = 2,
    axis: int = -1,
) -> np.ndarray:
    """Zero-phase Butterworth band-pass along ``axis``.

    The upper cut-off is lowered to 0.95 x Nyquist if the band does not fit (e.g. 3 Hz at
    6 fps); whether such a sampling rate is acceptable is decided by the validity logic, not
    here. Short inputs use the longest padding that fits. Inputs under 2 samples return zeros.
    """
    x = np.asarray(x, dtype=np.float64)
    low, high = band
    if not 0 < low < high:
        raise ValueError(f"invalid band {band}")
    if not fs > 0:
        raise ValueError(f"fs must be positive, got {fs}")
    nyquist = fs / 2.0
    if low >= _NYQUIST_MARGIN * nyquist:
        raise ValueError(f"low cut-off {low} Hz is not below Nyquist ({nyquist} Hz)")
    n = x.shape[axis]
    if n < 2:
        return np.zeros_like(x)
    high = min(high, _NYQUIST_MARGIN * nyquist)
    sos = butter(order, [low, high], btype="bandpass", fs=fs, output="sos")
    padlen = min(_default_padlen(sos), n - 1)
    return sosfiltfilt(sos, x, axis=axis, padlen=padlen)
