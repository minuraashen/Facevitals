"""Additional label-free rPPG baselines, ported from the teammate branch `origin/round1-setup-lahiru`
(src/facevitals/rppg/classical/{omit,asf,ssa,twosr}.py, Lahiru Jayaweera, Dec 2026). The algorithms and their
documented fixed choices (D48, D54, D65 in that branch) are kept; only the plumbing changed:

- inputs are our uniform-grid traces (T x 3 RGB means, or T x 3 x 3 skin-pixel correlation matrices);
- methods that the papers define per analysis window (ASF, GREEN+SSA) run on 10 s segments with 50 % Hann
  overlap-add (`ola`) so they can be scored like the other baselines, with one rPPG-Toolbox FFT HR over the
  whole recording (facevitals.bench.textbook_hr).

Nothing here is fitted to labels.

References:
  OMIT   Casado & Bordallo Lopez, Face2PPG, IEEE JBHI 2023 (as implemented in pyVHR; not checked line by line).
  ASF    Wang, den Brinker, Stuijk & de Haan, Biomed. Opt. Express 8(3):1965, 2017, Algorithm 1.
  SSA    Zhao, Lin, Chen & Li, CVPR Workshops 2018 (GREEN + singular spectrum analysis).
  2SR    Wang, Stuijk & de Haan, IEEE TBME 2015, Algorithm 1 (spatial subspace rotation).
"""
from __future__ import annotations

import numpy as np
from scipy.signal import butter, sosfiltfilt

MIN_MEAN, MIN_STD = 1e-6, 1e-12
HR_BAND_HZ = (0.7, 3.0)          # band SSA's reference frequency is searched in (as in the source branch)


# ------------------------------------------------------------------ helpers
def _rgb(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, np.float64)
    if a.ndim != 2 or a.shape[1] != 3:
        raise ValueError(f"expected T x 3 RGB samples, got shape {a.shape}")
    if not np.all(np.isfinite(a)):
        raise ValueError("RGB samples must be finite")
    return a


def bandpass2(x: np.ndarray, fs: float, band: tuple, order: int = 2, axis: int = -1) -> np.ndarray:
    """Zero-phase Butterworth band-pass; upper edge capped at 0.95 x Nyquist (source branch signal/filters.py)."""
    x = np.asarray(x, np.float64)
    lo, hi = band[0], min(band[1], 0.95 * fs / 2)
    if not 0 < lo < hi:
        raise ValueError(f"band {band} does not fit below Nyquist at fs={fs}")
    n = x.shape[axis]
    if n < 2:
        return np.zeros_like(x)
    sos = butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")
    zeros = min(int((sos[:, 2] == 0).sum()), int((sos[:, 5] == 0).sum()))
    padlen = min(3 * (2 * len(sos) + 1 - zeros), n - 1)
    return sosfiltfilt(sos, x, axis=axis, padlen=padlen)


def ola(fn, x: np.ndarray, fs: float, win_s: float = 10.0) -> np.ndarray:
    """Apply a per-window method `fn(segment, fs)` on win_s segments with 50 % overlap and periodic-Hann
    overlap-add, normalised by the summed weights (time axis 0; output has x's shape or (T,))."""
    x = np.asarray(x, np.float64)
    n = len(x)
    L = int(round(win_s * fs))
    if n <= L:
        return fn(x, fs)
    hop = L // 2
    starts = list(range(0, n - L + 1, hop))
    if starts[-1] != n - L:
        starts.append(n - L)
    w = np.hanning(L + 1)[:-1] + 1e-3          # periodic Hann; tiny floor keeps the ends defined
    out = acc = None
    for s in starts:
        y = np.asarray(fn(x[s:s + L], fs), np.float64)
        if out is None:
            out = np.zeros((n,) + y.shape[1:])
            acc = np.zeros(n)
        out[s:s + L] += (w if y.ndim == 1 else w[:, None]) * y
        acc[s:s + L] += w
    return out / (acc if out.ndim == 1 else acc[:, None])


# ------------------------------------------------------------------ OMIT
def omit(rgb: np.ndarray, fs: float | None = None) -> np.ndarray:
    """OMIT: QR of the 3 x T raw RGB matrix; project out the dominant (intensity-like) direction; pulse = the
    green row of the projected signal, mean removed."""
    x = _rgb(rgb).T
    if x.shape[1] < 3:
        return np.zeros(x.shape[1])
    q, _ = np.linalg.qr(x)
    s = q[:, :1]
    y = (np.eye(3) - s @ s.T) @ x
    return y[1] - y[1].mean()


# ------------------------------------------------------------------ ASF
ASF_A_MAX, ASF_DELTA = 0.002, 0.0001


def asf_weights(red_norm: np.ndarray, a_max: float = ASF_A_MAX, delta: float = ASF_DELTA) -> np.ndarray:
    """Eq. 5-6: spectral weights from the temporally normalised R channel (R decides for all channels)."""
    amp = np.abs(np.fft.fft(red_norm)) / red_norm.size
    w = np.ones_like(amp)
    big = amp >= a_max
    w[big] = delta / amp[big]
    return w


def asf(rgb: np.ndarray, a_max: float = ASF_A_MAX, delta: float = ASF_DELTA) -> np.ndarray:
    """Amplitude-selective filtering of one window (Algorithm 1). Channel means kept; an all-pass W returns the
    input exactly (W is applied to the unscaled FFT; the threshold uses the L-normalised amplitude, D65)."""
    c = _rgb(rgb)
    mean = c.mean(axis=0)
    if c.shape[0] < 3 or not np.all(mean > MIN_MEAN):
        return c.copy()
    cn = c / mean - 1.0
    w = asf_weights(cn[:, 0], a_max, delta)
    return mean * (np.real(np.fft.ifft(np.fft.fft(cn, axis=0) * w[:, None], axis=0)) + 1.0)


# ------------------------------------------------------------------ GREEN + SSA
SSA_BAND_HZ, SSA_N_RC, SSA_PAIR_TOL_HZ, SSA_MASK_WIDTH_HZ = (0.8, 5.0), 10, 0.15, 0.3


def ssa_components(x: np.ndarray, n_rc: int = SSA_N_RC) -> np.ndarray:
    """First n_rc reconstructed components (n_rc x N): Hankel embedding L = N // 2, SVD, diagonal averaging."""
    x = np.asarray(x, float)
    n = x.size
    L = n // 2
    if L < 2:
        return np.zeros((0, n))
    k = n - L + 1
    traj = np.lib.stride_tricks.sliding_window_view(x, L).T
    u, s, vt = np.linalg.svd(traj, full_matrices=False)
    r = min(n_rc, int(np.sum(s > s[0] * 1e-12)) if s.size and s[0] > 0 else 0)
    out = np.zeros((r, n))
    counts = np.convolve(np.ones(L), np.ones(k))
    for i in range(r):
        out[i] = s[i] * np.convolve(u[:, i], vt[i]) / counts
    return out


def rc_dominant_freqs(rcs: np.ndarray, fs: float, band: tuple) -> np.ndarray:
    n = rcs.shape[1]
    nfft = max(n, int(2 ** np.ceil(np.log2(fs / 0.01))))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    p = np.abs(np.fft.rfft(rcs * np.hanning(n), nfft, axis=1)) ** 2
    sel = (f >= band[0]) & (f <= min(band[1], 0.95 * fs / 2))
    if not sel.any():
        return np.full(rcs.shape[0], np.nan)
    return f[sel][np.argmax(p[:, sel], axis=1)]


def _select_pairs(freqs: np.ndarray, tol: float) -> np.ndarray:
    """Keep RCs in a 2:1 frequency relation with another RC; none -> keep all."""
    keep = np.zeros(freqs.size, bool)
    for i, fi in enumerate(freqs):
        for j, fj in enumerate(freqs):
            if i != j and (abs(fj - 2 * fi) <= tol or abs(fi - 2 * fj) <= tol):
                keep[i] = True
    return keep if keep.any() else np.ones(freqs.size, bool)


def _green_norm(rgb: np.ndarray) -> np.ndarray:
    g = _rgb(rgb)[:, 1]
    m = g.mean()
    return g / m - 1.0 if m > MIN_MEAN else np.zeros_like(g)


def green_ssa_window(rgb: np.ndarray, fs: float, refine: bool = True) -> np.ndarray:
    """One window: GREEN, band-pass 0.8-5 Hz, SSA, 2:1 pair selection, optional spectral mask around the
    preliminary dominant frequency. Known limit (source D49): at 10 fps the 2nd harmonic of HR > ~142 bpm
    aliases, and the pair rule can then pick a wrong pair."""
    g = _green_norm(rgb)
    n = g.size
    if n < 2 * SSA_N_RC or not np.any(g):
        return np.zeros(n)
    y = bandpass2(g, fs, SSA_BAND_HZ)
    rcs = ssa_components(y)
    if rcs.shape[0] == 0:
        return np.zeros(n)
    freqs = rc_dominant_freqs(rcs, fs, SSA_BAND_HZ)
    pre = rcs[_select_pairs(freqs, SSA_PAIR_TOL_HZ)].sum(0)
    if not refine:
        return pre
    fr = rc_dominant_freqs(pre[None], fs, HR_BAND_HZ)[0]
    mask = np.abs(freqs - fr) <= SSA_MASK_WIDTH_HZ / 2
    return rcs[mask].sum(0) if mask.any() else pre


def green_ssa(rgb: np.ndarray, fs: float, win_s: float = 10.0) -> np.ndarray:
    return ola(green_ssa_window, rgb, fs, win_s)


def asf_project(rgb: np.ndarray, fs: float, project, win_s: float = 10.0) -> np.ndarray:
    """ASF on 10 s windows (overlap-added RGB), then a projection, e.g. dsp.pos / dsp.chrom."""
    return project(ola(lambda seg, _fs: asf(seg), rgb, fs, win_s), fs)


# ------------------------------------------------------------------ 2SR
def twosr(corr: np.ndarray, fs: float, stride_s: float = 1.0) -> np.ndarray:
    """2SR pulse (T,) from T x 3 x 3 skin-pixel correlation matrices C = V^T V / N (raw values, mean not removed).
    Stride l = round(stride_s * fs); u1's sign makes its components sum positive; sigma(SR'_2) = 0 gives p = SR'_1.
    Returns zeros if the input is unusable (rank-deficient, non-finite, shorter than one stride)."""
    c = np.asarray(corr, float)
    if c.ndim != 3 or c.shape[1:] != (3, 3):
        raise ValueError("corr must be T x 3 x 3")
    n = c.shape[0]
    out = np.zeros(n)
    length = max(2, round(stride_s * fs))
    if n < length or not np.all(np.isfinite(c)):
        return out
    lam, vec = np.linalg.eigh(0.5 * (c + np.transpose(c, (0, 2, 1))))
    lam, vec = lam[:, ::-1], vec[:, :, ::-1]
    if not np.all(lam[:, 2] > 0):
        return out
    u1 = vec[:, :, 0] * np.where(vec[:, :, 0].sum(1) < 0, -1.0, 1.0)[:, None]
    for tau in range(n - length + 1):
        k = slice(tau, tau + length)
        u2, u3 = vec[tau, :, 1], vec[tau, :, 2]
        a = np.sqrt(lam[k, 0] / lam[tau, 1]) * (u1[k] @ u2)
        b = np.sqrt(lam[k, 0] / lam[tau, 2]) * (u1[k] @ u3)
        sr = a[:, None] * u2[None, :] + b[:, None] * u3[None, :]
        s1, s2 = sr[:, 0], sr[:, 1]
        sd2 = float(np.std(s2))
        p = s1 - (float(np.std(s1)) / sd2) * s2 if sd2 > 0 else s1
        out[k] += p - p.mean()
    return out
