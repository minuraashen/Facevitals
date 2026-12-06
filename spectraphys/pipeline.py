"""SpectraPhys-Lite signal processing: vectorised projections -> batched Welch spectra + coherence -> candidates -> features.

Everything after the regional arrays is closed-form / batched NumPy (no per-window or per-region Python loops):
  * POS/CHROM/OMIT are linear in the raw RGB of a window, h_w(t) = k_w . X_t - k_w . mu_w, with k_w a closed-form
    function of the window mean and 3x3 covariance (rolling sums). Overlap-add is then two box filters over windows.
  * All spectra are rfft calls on [methods*regions*segments, nfft] batches; cross-region coherence is one einsum over
    the Welch segments (a single unaveraged FFT would give trivial coherence 1)."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

EPS = 1e-8
METHODS = ("pos", "chrom", "omit")


@dataclass
class SPConfig:
    fs: float = 20.0               # internal rate (Hz)
    proj_win_s: float = 1.6
    seg_s: float = 10.0            # Welch segment length
    seg_hop_s: float = 5.0
    nfft: int = 1024
    bpm_lo: float = 42.0
    bpm_hi: float = 180.0
    cand_per_est: int = 4
    merge_bpm: float = 3.0
    max_cand: int = 16
    detrend_s: float = 1.6
    min_cnt: float = 6.0
    use_methods: tuple = METHODS
    band_lo_hz: float = 0.65
    band_hi_hz: float = 3.2
    filt_order: int = 4
    causal: bool = False           # False: zero-phase (offline clip); True: causal IIR (streaming)
    min_valid_frac: float = 0.3
    regress: bool = False          # ridge-regress background-illumination and rigid-motion references out of every pulse signal
    ridge: float = 0.05


# ----------------------------------------------------------------------------- resampling
def resample_box(t: np.ndarray, X: np.ndarray, w: np.ndarray, fs: float):
    """Validity-weighted box (area) average of X[T,...] onto a uniform grid: anti-aliased decimation. Returns
    (Y[N,...], valid[N]) with gaps held from the last valid sample."""
    t0 = t[0]
    n = int(np.floor((t[-1] - t0) * fs)) + 1
    edges = t0 + (np.arange(n + 1) - 0.5) / fs
    idx = np.searchsorted(t, edges)
    Xw = np.nan_to_num(X) * w.reshape((-1,) + (1,) * (X.ndim - 1))
    cs = np.concatenate([np.zeros((1,) + X.shape[1:], X.dtype), np.cumsum(Xw, 0)], 0)
    cw = np.concatenate([[0.0], np.cumsum(w)])
    num, den = cs[idx[1:]] - cs[idx[:-1]], cw[idx[1:]] - cw[idx[:-1]]
    ok = den > 0
    Y = num / np.maximum(den, 1e-9).reshape((-1,) + (1,) * (X.ndim - 1))
    last = np.maximum.accumulate(np.where(ok, np.arange(n), -1))
    first = int(np.argmax(ok)) if ok.any() else 0
    last[last < 0] = first
    return Y[last].astype(np.float32), ok


def prepare(rec: dict, cfg: SPConfig) -> dict:
    """rec: regional cache arrays. Returns uniform-rate arrays: C[R,N,3], motion[N,4], quality inputs."""
    t = rec["t"]
    reg, cnt = rec["reg_mean"], rec["reg_cnt"]
    w = ((cnt >= cfg.min_cnt) & np.isfinite(reg[..., 0])).astype(np.float32)           # [T,R]
    T, R = w.shape
    wall = np.maximum(w.max(1), 0.0)
    Xin = np.concatenate([reg.reshape(T, -1), rec["motion"], rec["bg"].reshape(T, -1), cnt, rec["reg_sat"],
                          rec["track_conf"][:, None], w], axis=1)
    Y, ok = resample_box(t, Xin, np.ones(T, np.float32), cfg.fs)
    # per-region gap handling: regions are resampled with their own weights
    Cr = np.zeros((R, Y.shape[0], 3), np.float32)
    vr = np.zeros((R, Y.shape[0]), np.float32)
    Xr = reg.transpose(1, 0, 2)                                                       # [R,T,3]
    for r in range(R):                                                                # R=8, cheap (resample only)
        y, okr = resample_box(t, Xr[r], w[:, r], cfg.fs)
        Cr[r], vr[r] = y, okr
    o = 0
    o += R * 3
    mot = Y[:, o:o + 4]; o += 4
    bg = Y[:, o:o + 9].reshape(-1, 3, 3); o += 9
    cn = Y[:, o:o + R].T; o += R
    sat = Y[:, o:o + R].T; o += R
    tc = Y[:, o]
    # regions that are (almost) never valid carry no signal: substitute the best valid region (explicit, never NaN)
    good = vr.mean(1) >= cfg.min_valid_frac
    if good.any() and not good.all():
        best = int(np.argmax(np.where(good, vr.mean(1) * cn.mean(1), -1)))
        for r in np.where(~good)[0]:
            Cr[r], cn[r], sat[r] = Cr[best], cn[best], sat[best]
            vr[r] = 0.0
    return dict(C=Cr, valid=vr, motion=mot, bg=bg, cnt=cn, sat=sat, track=tc, N=Y.shape[0], usable=bool(good.any()))


# ----------------------------------------------------------------------------- projections
def _box_sum_over_windows(a: np.ndarray, L: int, N: int) -> np.ndarray:
    """a[...,W,...] per-window quantity (axis=-2 or -1 handled by caller as last window axis). Returns sums over the
    windows containing each sample t: windows w in [t-L+1, t] ∩ [0, W-1]. a: [R,W,K] -> [R,N,K]."""
    W = a.shape[1]
    cs = np.concatenate([np.zeros_like(a[:, :1]), np.cumsum(a, 1)], 1)
    t = np.arange(N)
    hi = np.minimum(t, W - 1) + 1
    lo = np.maximum(t - L + 1, 0)
    return cs[:, hi] - cs[:, lo]


def projections(C: np.ndarray, L: int, methods=METHODS) -> dict:
    """C[R,N,3] RGB regional means -> {method: pulse[R,N]} with overlap-add (closed form, rolling sums)."""
    R, N, _ = C.shape
    W = N - L + 1
    X = C.astype(np.float64)
    cs = np.concatenate([np.zeros((R, 1, 3)), np.cumsum(X, 1)], 1)
    mu = (cs[:, L:] - cs[:, :W]) / L                                                # [R,W,3]
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    prod = np.stack([X[..., a] * X[..., b] for a, b in pairs], -1)                  # [R,N,6]
    cp = np.concatenate([np.zeros((R, 1, 6)), np.cumsum(prod, 1)], 1)
    ex = (cp[:, L:] - cp[:, :W]) / L
    cov = np.zeros((R, W, 3, 3))
    for j, (a, b) in enumerate(pairs):
        c = ex[..., j] - mu[..., a] * mu[..., b]
        cov[..., a, b] = c; cov[..., b, a] = c
    inv = 1.0 / np.maximum(mu, 1e-6)
    ones = np.ones((R, W))
    zeros = np.zeros((R, W))
    out = {}
    cnt = np.minimum(np.arange(N), W - 1) + 1 - np.maximum(np.arange(N) - L + 1, 0)

    def overlap_add(k):                                                              # k[R,W,3]
        kmu = (k * mu).sum(-1, keepdims=True)
        a = _box_sum_over_windows(k, L, N) * X
        h = a.sum(-1) - _box_sum_over_windows(kmu, L, N)[..., 0]
        return h / cnt
    if "pos" in methods:
        a1 = np.stack([zeros, inv[..., 1], -inv[..., 2]], -1)
        a2 = np.stack([-2 * inv[..., 0], inv[..., 1], inv[..., 2]], -1)
        v1 = np.einsum("rwi,rwij,rwj->rw", a1, cov, a1)
        v2 = np.einsum("rwi,rwij,rwj->rw", a2, cov, a2)
        alpha = np.sqrt(np.maximum(v1, 0.0) / (np.maximum(v2, 0.0) + EPS))[..., None]   # rolling-sum rounding can give v<0
        out["pos"] = overlap_add(a1 + alpha * a2)
    if "chrom" in methods:
        b1 = np.stack([3 * inv[..., 0], -2 * inv[..., 1], zeros], -1)
        b2 = np.stack([1.5 * inv[..., 0], inv[..., 1], -1.5 * inv[..., 2]], -1)
        v1 = np.einsum("rwi,rwij,rwj->rw", b1, cov, b1)
        v2 = np.einsum("rwi,rwij,rwj->rw", b2, cov, b2)
        alpha = np.sqrt(np.maximum(v1, 0.0) / (np.maximum(v2, 0.0) + EPS))[..., None]
        out["chrom"] = overlap_add(b1 - alpha * b2)
    if "omit" in methods:                                   # QR of the 3xL window: first Q column = first sample direction
        s = X[:, :W]
        s = s / np.maximum(np.linalg.norm(s, axis=-1, keepdims=True), EPS)
        k = np.zeros((R, W, 3)); k[..., 1] = 1.0
        k = k - s[..., 1:2] * s
        out["omit"] = overlap_add(k)
    if "green" in methods:
        k = np.stack([zeros, inv[..., 1], zeros], -1)
        out["green"] = overlap_add(k)
    return out


def detrend(x: np.ndarray, n: int) -> np.ndarray:
    """Subtract a centred moving average (box, cumsum) along the last axis."""
    cs = np.concatenate([np.zeros(x.shape[:-1] + (1,)), np.cumsum(x, -1)], -1)
    N = x.shape[-1]
    t = np.arange(N)
    lo, hi = np.maximum(t - n // 2, 0), np.minimum(t + n // 2 + 1, N)
    return x - (cs[..., hi] - cs[..., lo]) / (hi - lo)


# ----------------------------------------------------------------------------- spectra
def segment_starts(N: int, seg: int, hop: int) -> np.ndarray:
    if N <= seg:
        return np.array([0])
    s = np.arange(0, N - seg + 1, hop)
    if s[-1] + seg < N - hop // 2:
        s = np.append(s, N - seg)
    return s


def welch_batch(x: np.ndarray, seg: int, hop: int, nfft: int):
    """x[...,N] -> segment FFTs [..., S, F] (Hann, mean removed). One batched rfft."""
    N = x.shape[-1]
    seg = min(seg, N)
    st = segment_starts(N, seg, hop)
    idx = st[:, None] + np.arange(seg)[None]
    s = x[..., idx]                                                                  # [..., S, seg]
    s = (s - s.mean(-1, keepdims=True)) * np.hanning(seg)
    return np.fft.rfft(s, n=nfft, axis=-1), st


def band_index(fs: float, nfft: int, lo: float, hi: float):
    f = np.fft.rfftfreq(nfft, 1 / fs) * 60.0
    m = (f >= lo) & (f <= hi)
    return f[m], np.where(m)[0]


def peaks_topk(s: np.ndarray, k: int):
    """Vectorised local maxima of s[E,F]; returns idx[E,k] (ordered by height, -1 if absent)."""
    m = np.zeros_like(s, bool)
    m[:, 1:-1] = (s[:, 1:-1] > s[:, :-2]) & (s[:, 1:-1] >= s[:, 2:])
    sc = np.where(m, s, -np.inf)
    k = min(k, s.shape[1])
    idx = np.argpartition(-sc, k - 1, axis=1)[:, :k]
    val = np.take_along_axis(sc, idx, 1)
    o = np.argsort(-val, 1)
    idx, val = np.take_along_axis(idx, o, 1), np.take_along_axis(val, o, 1)
    return np.where(np.isfinite(val), idx, -1)


def quad_interp(s: np.ndarray, i: np.ndarray, step: float) -> np.ndarray:
    """Sub-bin location (BPM offset) of a peak at index i of s (quadratic through three points)."""
    i = np.clip(i, 1, len(s) - 2)
    a, b, c = s[i - 1], s[i], s[i + 1]
    d = a - 2 * b + c
    off = np.where(np.abs(d) > 1e-12, 0.5 * (a - c) / d, 0.0)
    return np.clip(off, -0.5, 0.5) * step


def bandpass_batch(x: np.ndarray, fs: float, lo: float, hi: float, order: int = 4, causal: bool = False) -> np.ndarray:
    """Linear detrend + one batched Butterworth band-pass along the last axis (second-order sections, padded
    zero-phase). The linear detrend before filtering removes the edge transients that otherwise leak low-frequency
    energy into the pulse band (the cause of the ~30 BPM single-estimator errors found in V2 Phase 1)."""
    from scipy.signal import butter, detrend as sp_detrend, sosfilt, sosfiltfilt
    sos = butter(order, [lo, min(hi, 0.45 * fs)], btype="band", fs=fs, output="sos")
    x = sp_detrend(x, axis=-1)
    if causal:
        return sosfilt(sos, x, axis=-1).astype(np.float64)
    pad = min(3 * (2 * len(sos) + 1), x.shape[-1] - 1)
    return sosfiltfilt(sos, x, axis=-1, padlen=pad).astype(np.float64)


def build_refs(P: dict, cfg: SPConfig, mv: np.ndarray) -> np.ndarray:
    """Artefact references [k,N] with no cardiac content: POS and normalised green of the three background/frame traces
    (illumination, white balance, codec) and the four rigid-motion derivatives; band-passed like the pulse signals."""
    fs = cfg.fs
    bg = P["bg"].astype(np.float64)                                    # [N,3 traces,3 rgb]
    L = int(round(cfg.proj_win_s * fs))
    refs = []
    if bg.shape[0] > L + 2 and np.isfinite(bg).all():
        refs.append(projections(bg.transpose(1, 0, 2), L, ("pos",))["pos"])
        g = bg[..., 1].T
        refs.append(g / np.maximum(g.mean(1, keepdims=True), 1e-6) - 1.0)
    refs.append(mv)
    R = np.concatenate([r.reshape(-1, r.shape[-1]) for r in refs], 0)
    return bandpass_batch(R, fs, cfg.band_lo_hz, cfg.band_hi_hz, cfg.filt_order, cfg.causal)


def regress_out(Z: np.ndarray, refs: np.ndarray, ridge: float) -> np.ndarray:
    """Ridge least-squares removal of the reference subspace from Z[...,N] (one batched solve, closed form)."""
    N = Z.shape[-1]
    B = refs - refs.mean(1, keepdims=True)
    sd = B.std(1, keepdims=True)
    B = (B / np.maximum(sd, 1e-12))[sd[:, 0] > 1e-9]
    if B.shape[0] == 0:
        return Z
    Zc = Z - Z.mean(-1, keepdims=True)
    G = B @ B.T / N + ridge * np.eye(B.shape[0])
    coef = np.linalg.solve(G, (B @ Zc.reshape(-1, N).T) / N)            # [k, M*R]
    return Z - (B.T @ coef).T.reshape(Z.shape)
