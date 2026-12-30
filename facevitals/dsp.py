"""Signal-processing primitives: resampling, despiking, codec-pumping comb, POS / CHROM / GREEN,
band-pass, windowed spectra, SNR, reference regression. Pure numpy/scipy (Raspberry-Pi friendly)."""
from __future__ import annotations

import numpy as np
from scipy import interpolate, signal
from numpy.lib.stride_tricks import sliding_window_view


# ------------------------------------------------------------------ conditioning
def fill_gaps(t: np.ndarray, x: np.ndarray, max_gap_s: float = 1.0):
    """Linear-fill NaN runs no longer than max_gap_s (per row = frame). Returns (x_filled, valid_mask)."""
    x = x.copy()
    bad = ~np.all(np.isfinite(x.reshape(len(x), -1)), axis=1)
    valid = ~bad
    if bad.any() and valid.sum() >= 2:
        idx = np.flatnonzero(valid)
        flat = x.reshape(len(x), -1)
        for c in range(flat.shape[1]):
            flat[bad, c] = np.interp(t[bad], t[idx], flat[idx, c])
        # runs longer than max_gap_s stay invalid
        run_start = None
        for i in range(len(bad) + 1):
            b = bad[i] if i < len(bad) else False
            if b and run_start is None:
                run_start = i
            elif not b and run_start is not None:
                t0 = t[run_start - 1] if run_start > 0 else t[run_start]
                t1 = t[i] if i < len(t) else t[-1]
                if t1 - t0 <= max_gap_s:
                    valid[run_start:i] = True
                run_start = None
        x = flat.reshape(x.shape)
    return x, valid


def resample_uniform(t: np.ndarray, x: np.ndarray, fs: float):
    """Cubic interpolation of x (T x ...) from true timestamps onto a uniform grid (docs/13 §10)."""
    keep = np.concatenate([[True], np.diff(t) > 0])
    t, x = t[keep], x[keep]
    tu = np.arange(t[0], t[-1] + 1e-9, 1.0 / fs)
    kind = "cubic" if len(t) > 4 else "linear"
    f = interpolate.interp1d(t, x, axis=0, kind=kind, bounds_error=False, fill_value=(x[0], x[-1]))
    return tu, f(tu)


def despike(x: np.ndarray, z: float = 12.0) -> np.ndarray:
    """Replace samples whose first difference is a gross outlier (blink at ROI edge, ROI jump, I-frame)."""
    x = x.copy()
    d = np.diff(x, axis=0)
    med = np.median(d, axis=0)
    mad = np.median(np.abs(d - med), axis=0) * 1.4826 + 1e-12
    bad = np.concatenate([[False], np.any(np.abs(d - med) > z * mad, axis=tuple(range(1, d.ndim)))])
    if bad.any() and (~bad).sum() > 4:
        idx = np.arange(len(x))
        flat = x.reshape(len(x), -1)
        for c in range(flat.shape[1]):
            flat[bad, c] = np.interp(idx[bad], idx[~bad], flat[~bad, c])
        x = flat.reshape(x.shape)
    return x


def detect_gop_period(ref: np.ndarray, periods=(2, 3, 4, 5, 6, 8), ratio: float = 5.0):
    """Find a codec frame-type pumping period P (samples) from a reference trace on the frame index:
    a narrow spectral peak at fs/P much stronger than the median (docs/14: x264 B-frames at 10 fps
    put a period-4 pumping at 2.5 Hz = 150 bpm, inside the HR band)."""
    r = ref - np.convolve(ref, np.ones(9) / 9, mode="same")
    r = r[8:-8] if len(r) > 40 else r
    if len(r) < 32:
        return None
    spec = np.abs(np.fft.rfft(r * np.hanning(len(r)))) ** 2
    freqs = np.fft.rfftfreq(len(r))                       # cycles / sample
    med = np.median(spec[1:]) + 1e-18
    best, best_ratio = None, ratio
    for P in periods:
        k = np.argmin(np.abs(freqs - 1.0 / P))
        v = spec[max(k - 1, 1):k + 2].max() / med
        if v > best_ratio:
            best, best_ratio = P, v
    return best


def gop_comb(x: np.ndarray, P: int, win: int) -> np.ndarray:
    """Remove a period-P additive pattern: subtract each phase's local mean offset (frame-index domain)."""
    x = x.astype(np.float64).copy()
    flat = x.reshape(len(x), -1)
    n = len(x)
    k = np.ones(max(3, win | 1))
    for c in range(flat.shape[1]):
        v = flat[:, c]
        base = np.convolve(v, k / k.size, mode="same")
        r = v - base
        off = np.zeros(n)
        for ph in range(P):
            m = (np.arange(n) % P == ph).astype(float)
            num = np.convolve(r * m, k, mode="same")
            den = np.convolve(m, k, mode="same") + 1e-9
            off += m * (num / den)
        flat[:, c] = v - off
    return flat.reshape(x.shape)


# ------------------------------------------------------------------ projections
def pos(rgb: np.ndarray, fs: float, win_s: float = 1.6) -> np.ndarray:
    """POS (Wang 2017 [06]): temporal normalisation per window, P=[[0,1,-1],[-2,1,1]], overlap-add, step 1."""
    N = len(rgb)
    l = max(2, int(np.ceil(win_s * fs)))
    if N < l:
        l = N
    W = sliding_window_view(rgb, l, axis=0)               # (N-l+1, 3, l)
    Cn = W / (W.mean(axis=2, keepdims=True) + 1e-12)
    s1 = Cn[:, 1] - Cn[:, 2]
    s2 = -2 * Cn[:, 0] + Cn[:, 1] + Cn[:, 2]
    h = s1 + (s1.std(1, keepdims=True) / (s2.std(1, keepdims=True) + 1e-12)) * s2
    h -= h.mean(1, keepdims=True)
    H = np.zeros(N)
    M = h.shape[0]
    for k in range(l):
        H[k:k + M] += h[:, k]
    return H


def chrom(rgb: np.ndarray, fs: float, win_s: float = 1.6, lo: float = 0.65, hi: float = 3.0) -> np.ndarray:
    """CHROM (de Haan & Jeanne 2013 [04]): per window, X=3R-2G, Y=1.5R+G-1.5B, band-passed, S=Xf-a*Yf,
    Hann overlap-add with 50 % overlap ([14 App.])."""
    N = len(rgb)
    l = max(4, int(np.ceil(win_s * fs)))
    l += l % 2
    if N < l:
        return pos(rgb, fs, win_s)
    step = l // 2
    starts = np.arange(0, N - l + 1, step)
    W = np.stack([rgb[s:s + l] for s in starts])          # (K, l, 3)
    Cn = W / (W.mean(axis=1, keepdims=True) + 1e-12)
    X = 3 * Cn[..., 0] - 2 * Cn[..., 1]
    Y = 1.5 * Cn[..., 0] + Cn[..., 1] - 1.5 * Cn[..., 2]
    sos = signal.butter(3, [lo, min(hi, 0.45 * fs)], "band", fs=fs, output="sos")
    pad = min(3 * 6, l - 1)
    Xf = signal.sosfiltfilt(sos, X, axis=1, padlen=pad)
    Yf = signal.sosfiltfilt(sos, Y, axis=1, padlen=pad)
    S = Xf - (Xf.std(1, keepdims=True) / (Yf.std(1, keepdims=True) + 1e-12)) * Yf
    S = (S - S.mean(1, keepdims=True)) * np.hanning(l)
    H = np.zeros(N)
    for i, s in enumerate(starts):
        H[s:s + l] += S[i]
    return H


def green(rgb: np.ndarray, fs: float) -> np.ndarray:
    g = rgb[:, 1]
    return g / (g.mean() + 1e-12) - 1.0


def bandpass(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    hi = min(hi, 0.45 * fs)
    sos = signal.butter(order, [lo, hi], "band", fs=fs, output="sos")
    x = signal.detrend(x, axis=0)
    padlen = min(3 * (2 * len(sos) + 1), len(x) - 1)
    return signal.sosfiltfilt(sos, x, axis=0, padlen=padlen)


def normalise_ref(x: np.ndarray) -> np.ndarray:
    """Relative change of a reference trace (x / mean - 1), per column."""
    return x / (np.nanmean(x, axis=0, keepdims=True) + 1e-12) - 1.0


# ------------------------------------------------------------------ spectra
def bpm_grid(lo: float, hi: float, step: float) -> np.ndarray:
    return np.arange(lo, hi + 1e-9, step)


def window_spectrum(x: np.ndarray, fs: float, grid: np.ndarray) -> np.ndarray:
    """Hann-windowed periodogram, zero-padded, interpolated onto the bpm grid, unit mass on the grid."""
    n = len(x)
    nfft = int(2 ** np.ceil(np.log2(max(n, 60.0 * fs / 0.5))))
    X = np.fft.rfft((x - x.mean()) * np.hanning(n), nfft)
    f = np.fft.rfftfreq(nfft, 1.0 / fs) * 60.0
    p = np.interp(grid, f, np.abs(X) ** 2)
    return p / (p.sum() + 1e-30)


def snr_db(grid: np.ndarray, p: np.ndarray, hr: float, fs: float) -> float:
    """de Haan / MTTS-CAN SNR [14 Eq. 13]: power in HR+-6 bpm (+ 2HR+-12 bpm only if below Nyquist-12)
    over the rest of the grid (docs/13 §4: the harmonic aliases at 10 fps when HR > 150)."""
    sig = np.abs(grid - hr) <= 6
    if 2 * hr < fs * 30 - 12:
        sig |= np.abs(grid - 2 * hr) <= 12
    return float(10 * np.log10((p[sig].sum() + 1e-30) / (p[~sig].sum() + 1e-30)))


def regress_out(s: np.ndarray, M: np.ndarray | None, ridge: float = 0.0, min_abs_corr: float = 0.0) -> np.ndarray:
    """Project the reference regressors M (n x k) out of signal s (n): least squares, or ridge with a
    penalty `ridge` relative to the regressors' (standardised) energy, so a few references cannot
    absorb the pulse itself.

    min_abs_corr > 0 gates the references first: only those with |corr(reference, s)| >= min_abs_corr in this
    window are used (origin/round1-preprocessing: background regression helped where face and background shared
    the artefact and should be inert where they did not; a reference that shares nothing only removes chance-
    correlated parts of the pulse window). Label-free; the threshold must be chosen on the development split."""
    if M is None or M.shape[1] == 0:
        return s
    M = M - M.mean(0)
    sd = M.std(0)
    keep = sd > 1e-12
    if not keep.any():
        return s
    Z = M[:, keep] / sd[keep]
    y = s - s.mean()
    if min_abs_corr > 0:
        ys = y.std()
        if ys <= 1e-12:
            return s
        r = np.abs(Z.T @ y) / (len(y) * ys)
        if not (r >= min_abs_corr).any():
            return s
        Z = Z[:, r >= min_abs_corr]
    if ridge > 0:
        A = Z.T @ Z + ridge * len(y) * np.eye(Z.shape[1])
        beta = np.linalg.solve(A, Z.T @ y)
    else:
        beta, *_ = np.linalg.lstsq(Z, y, rcond=None)
    return s - Z @ beta
