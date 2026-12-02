"""GREEN + singular spectrum analysis (Zhao, Lin, Chen & Li, CVPR Workshops 2018; local:
docs/references/Zhao_A_Novel_Framework_CVPR_2018_paper.pdf). Research phase 2, D48.

Per analysis window (the pipeline's 10 s window; causal):
1. G channel normalised as GREEN (divide by the window mean, subtract 1);
2. band-pass [0.8, 5] Hz (paper, Sec. 3.2), upper edge capped at 0.95 x Nyquist by ``bandpass``;
3. SSA (Sec. 3.3): Hankel embedding, SVD, first 10 eigentriples -> reconstructed components
   (RCs) by diagonal averaging;
4. RC selection (Sec. 3.3): keep RCs whose dominant frequency is in a 2:1 relation with another
   RC's; if none, keep all 10 ("in case of information loss");
5. spectral masking (Sec. 3.5, ``refine=True``): reference f_r = dominant frequency of the
   preliminary signal; keep RCs with dominant frequency in f_r +- omega1 / 2 (Eq. 2); if none,
   keep the preliminary signal.
Parameters the paper does not state (our fixed D48 choices): Butterworth order 2; embedding
length L = floor(N / 2); the SSA segment is the whole analysis window (no overlap-add across
windows); RC dominant frequency = Hann periodogram peak over the filter band, zero-padded to
<= 0.01 Hz bins; 2:1 tolerance 0.15 Hz; f_r searched in the HR band; omega1 = 0.3 Hz.
"""

from __future__ import annotations

import numpy as np

from facevitals.rppg.classical.green import green
from facevitals.signal.filters import HR_BAND_HZ, bandpass

__all__ = ["SSA_BAND_HZ", "green_ssa", "green_ssa_select", "rc_dominant_freqs", "ssa_components"]

SSA_BAND_HZ = (0.8, 5.0)
N_RC = 10
PAIR_TOL_HZ = 0.15
MASK_WIDTH_HZ = 0.3
_NYQ = 0.95


def ssa_components(x: np.ndarray, n_rc: int = N_RC) -> np.ndarray:
    """First ``n_rc`` reconstructed components (n_rc x N), sorted by singular value."""
    x = np.asarray(x, float)
    n = x.size
    L = n // 2
    if L < 2:
        return np.zeros((0, n))
    k = n - L + 1
    traj = np.lib.stride_tricks.sliding_window_view(x, L).T  # L x K Hankel matrix
    u, s, vt = np.linalg.svd(traj, full_matrices=False)
    r = min(n_rc, int(np.sum(s > s[0] * 1e-12)) if s.size and s[0] > 0 else 0)
    out = np.zeros((r, n))
    counts = np.convolve(np.ones(L), np.ones(k))  # anti-diagonal lengths
    for i in range(r):
        # diagonal averaging of s_i u_i v_i^T: anti-diagonal sums (a + b = t) are a convolution
        out[i] = s[i] * np.convolve(u[:, i], vt[i]) / counts
    return out


def rc_dominant_freqs(rcs: np.ndarray, fs: float, band: tuple[float, float]) -> np.ndarray:
    n = rcs.shape[1]
    nfft = max(n, int(2 ** np.ceil(np.log2(fs / 0.01))))
    f = np.fft.rfftfreq(nfft, 1 / fs)
    p = np.abs(np.fft.rfft(rcs * np.hanning(n), nfft, axis=1)) ** 2
    hi = min(band[1], _NYQ * fs / 2)
    sel = (f >= band[0]) & (f <= hi)
    if not sel.any():
        return np.full(rcs.shape[0], np.nan)
    return f[sel][np.argmax(p[:, sel], axis=1)]


def _select_pairs(freqs: np.ndarray, tol: float) -> np.ndarray:
    keep = np.zeros(freqs.size, bool)
    for i, fi in enumerate(freqs):
        for j, fj in enumerate(freqs):
            if i != j and (abs(fj - 2 * fi) <= tol or abs(fi - 2 * fj) <= tol):
                keep[i] = True
    return keep if keep.any() else np.ones(freqs.size, bool)


def _ssa(rgb: np.ndarray, fs: float, refine: bool) -> np.ndarray:
    g = green(rgb, fs)
    n = g.size
    if n < 2 * N_RC or not np.any(g):
        return np.zeros(n)
    y = bandpass(g, fs, (SSA_BAND_HZ[0], min(SSA_BAND_HZ[1], _NYQ * fs / 2)), order=2)
    rcs = ssa_components(y)
    if rcs.shape[0] == 0:
        return np.zeros(n)
    freqs = rc_dominant_freqs(rcs, fs, SSA_BAND_HZ)
    pre = rcs[_select_pairs(freqs, PAIR_TOL_HZ)].sum(0)
    if not refine:
        return pre
    fr = rc_dominant_freqs(pre[None], fs, HR_BAND_HZ)[0]
    mask = np.abs(freqs - fr) <= MASK_WIDTH_HZ / 2
    return rcs[mask].sum(0) if mask.any() else pre


def green_ssa(rgb: np.ndarray, fs: float) -> np.ndarray:
    """GREEN + SSA RC selection + spectral masking (the paper's full framework, D48 choices)."""
    return _ssa(rgb, fs, refine=True)


def green_ssa_select(rgb: np.ndarray, fs: float) -> np.ndarray:
    """GREEN + SSA RC selection only (the paper's "filter+SSA" ablation)."""
    return _ssa(rgb, fs, refine=False)
