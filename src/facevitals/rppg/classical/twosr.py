"""2SR, Spatial Subspace Rotation (Wang, Stuijk & de Haan, IEEE TBME 2015; local:
docs/references/tbme15-2SR.pdf). Research phase 2, D54.

Input: per-frame RGB correlation matrices C = V^T V / N of the region's skin pixels (raw values,
mean not removed; Eq. 1), shape T x 3 x 3. Algorithm 1: eigen-decomposition per frame
(lambda1 >= lambda2 >= lambda3); for each stride of ``l`` frames with reference tau, the
backprojected rotation-and-scale vector (Eq. 11)

    SR'_t = sqrt(l1_t / l2_tau) (u1_t . u2_tau) u2_tau + sqrt(l1_t / l3_tau) (u1_t . u3_tau) u3_tau,

the pulse of the stride p = SR'_1 - sigma(SR'_1) / sigma(SR'_2) * SR'_2 (Eq. 12, the first two
RGB-space traces), overlap-added as p - mean(p) (Eq. 13). The paper sets l = 20 at 20 fps "according
to the camera frame-rate"; here l = round(``stride_s`` x fs) with stride_s = 1.0 (D54).
Fixed choices the paper leaves open (D54): u1's sign is chosen so its components sum positive
(skin pixels lie in the positive octant, Sec. II-A; the signs of u2 / u3 cancel in Eq. 11);
sigma(SR'_2) = 0 gives p = SR'_1. No band-pass here; the common extraction path follows.
"""

from __future__ import annotations

import numpy as np

__all__ = ["twosr"]


def twosr(corr: np.ndarray, fs: float, stride_s: float = 1.0) -> np.ndarray:
    """2SR pulse signal (T,) from T x 3 x 3 correlation matrices; zeros if unusable."""
    c = np.asarray(corr, float)
    if c.ndim != 3 or c.shape[1:] != (3, 3):
        raise ValueError("corr must be T x 3 x 3")
    n = c.shape[0]
    out = np.zeros(n)
    length = max(2, round(stride_s * fs))
    if n < length or not np.all(np.isfinite(c)):
        return out
    lam, vec = np.linalg.eigh(0.5 * (c + np.transpose(c, (0, 2, 1))))  # ascending
    lam, vec = lam[:, ::-1], vec[:, :, ::-1]  # lambda1 >= lambda2 >= lambda3
    if not np.all(lam[:, 2] > 0):
        return out
    u1 = vec[:, :, 0] * np.where(vec[:, :, 0].sum(1) < 0, -1.0, 1.0)[:, None]
    for tau in range(n - length + 1):
        k = slice(tau, tau + length)
        u2, u3 = vec[tau, :, 1], vec[tau, :, 2]
        l2, l3 = lam[tau, 1], lam[tau, 2]
        a = np.sqrt(lam[k, 0] / l2) * (u1[k] @ u2)
        b = np.sqrt(lam[k, 0] / l3) * (u1[k] @ u3)
        sr = a[:, None] * u2[None, :] + b[:, None] * u3[None, :]  # l x 3 (RGB space)
        s1, s2 = sr[:, 0], sr[:, 1]
        sd2 = float(np.std(s2))
        p = s1 - (float(np.std(s1)) / sd2) * s2 if sd2 > 0 else s1
        out[k] += p - p.mean()
    return out


def twosr_waveform(timestamps_s: np.ndarray, valid: np.ndarray, corr: np.ndarray, fs: float, *,
                   band: tuple[float, float] = (0.7, 3.0), max_gap_s: float = 0.0, max_fill_frac: float = 0.0,
                   detrend: str = "none", detrend_cutoff_hz: float = 0.5, bandpass_order: int = 2,
                   stride_s: float = 1.0) -> tuple[np.ndarray | None, float, str]:
    """The ``extract_waveform`` path for 2SR: same gap rule, linear resampling of the valid samples
    to ``fs`` (the window's frame rate), method, detrend, band-pass, flat check.
    Returns (waveform or None, fs_used, reason)."""
    from facevitals.rppg.classical._common import MIN_STD
    from facevitals.signal.detrend import detrend_signal
    from facevitals.signal.filters import bandpass
    from facevitals.signal.gaps import check_gaps
    from facevitals.signal.resample import resample_uniform

    t, v = np.asarray(timestamps_s, float), np.asarray(valid, bool)
    if t.size < 2:
        return None, fs, "too_few_samples"
    gaps = check_gaps(t, v, max_gap_s, max_fill_frac)
    if not gaps.usable:
        return None, fs, "roi_invalid_samples" if max_gap_s <= 0 and max_fill_frac <= 0 else gaps.reason
    _, c, fs_used = resample_uniform(t[v], np.asarray(corr, float)[v].reshape(-1, 9), fs)
    raw = twosr(c.reshape(-1, 3, 3), fs_used, stride_s)
    wave = bandpass(detrend_signal(raw, fs_used, detrend, detrend_cutoff_hz), fs_used, band, order=bandpass_order)
    if not float(np.std(wave)) > MIN_STD:
        return None, fs_used, "flat"
    return wave, fs_used, ""
