"""Shared-graph, batched re-implementation of the repository classical estimator (facevitals.hr.estimate).

Same mathematics, stage by stage, with every unique intermediate computed once:
  * filter designs cached; all band-passes in ONE batched sosfiltfilt call (signals and references together);
  * CHROM/POS for all ROIs together; references built once;
  * per-window ridge regression of the references: one batched solve for all windows and all (method, ROI) signals;
  * window spectra: one batched rFFT; interpolation onto the bpm grid via precomputed gather weights;
  * SNR-softmax ROI weighting and geometric fusion vectorised over windows;
  * Viterbi: max-plus transition as a sliding-window maximum (no Python loop over offsets).
The ten estimator variants (window lengths, method subsets, ROI subsets) reuse the per-(method, ROI, window-length)
spectra, so only the cheap fusion differs between them."""
from __future__ import annotations

from dataclasses import replace
from functools import lru_cache

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from facevitals import dsp
from facevitals import hr as H
from facevitals.config import BackEndConfig

IDX = H.IDX


@lru_cache(maxsize=32)
def _sos(order: int, lo: float, hi: float, fs: float):
    return signal.butter(order, [lo, hi], "band", fs=fs, output="sos")


def bandpass_rows(X: np.ndarray, fs: float, lo: float, hi: float, order: int = 4) -> np.ndarray:
    """Same as dsp.bandpass applied to every row of X[S,N] (detrend + zero-phase SOS), in one call."""
    hi = min(hi, 0.45 * fs)
    sos = _sos(order, lo, hi, fs)
    X = signal.detrend(X, axis=-1)
    padlen = min(3 * (2 * len(sos) + 1), X.shape[-1] - 1)
    return signal.sosfiltfilt(sos, X, axis=-1, padlen=padlen)


def pos_rows(rgb: np.ndarray, win_s: float, fs: float) -> np.ndarray:
    """dsp.pos for rgb[R,N,3] -> [R,N] (identical arithmetic, batched over ROIs)."""
    R, N, _ = rgb.shape
    l = max(2, int(np.ceil(win_s * fs)))
    l = min(l, N)
    W = sliding_window_view(rgb, l, axis=1)                                    # [R, M, 3, l]
    Cn = W / (W.mean(axis=3, keepdims=True) + 1e-12)
    s1 = Cn[:, :, 1] - Cn[:, :, 2]
    s2 = -2 * Cn[:, :, 0] + Cn[:, :, 1] + Cn[:, :, 2]
    h = s1 + (s1.std(2, keepdims=True) / (s2.std(2, keepdims=True) + 1e-12)) * s2
    h = h - h.mean(2, keepdims=True)
    M = h.shape[1]
    H_ = np.zeros((R, N))
    for k in range(l):
        H_[:, k:k + M] += h[:, :, k]
    return H_


def chrom_rows(rgb: np.ndarray, win_s: float, fs: float, lo: float, hi: float) -> np.ndarray:
    """dsp.chrom for rgb[R,N,3] -> [R,N] (identical arithmetic, batched over ROIs and windows)."""
    R, N, _ = rgb.shape
    l = max(4, int(np.ceil(win_s * fs)))
    l += l % 2
    if N < l:
        return pos_rows(rgb, win_s, fs)
    step = l // 2
    starts = np.arange(0, N - l + 1, step)
    idx = starts[:, None] + np.arange(l)[None]
    W = rgb[:, idx]                                                            # [R,K,l,3]
    Cn = W / (W.mean(axis=2, keepdims=True) + 1e-12)
    X = 3 * Cn[..., 0] - 2 * Cn[..., 1]
    Y = 1.5 * Cn[..., 0] + Cn[..., 1] - 1.5 * Cn[..., 2]
    sos = _sos(3, lo, min(hi, 0.45 * fs), fs)
    pad = min(3 * 6, l - 1)
    Xf = signal.sosfiltfilt(sos, X, axis=2, padlen=pad)
    Yf = signal.sosfiltfilt(sos, Y, axis=2, padlen=pad)
    S = Xf - (Xf.std(2, keepdims=True) / (Yf.std(2, keepdims=True) + 1e-12)) * Yf
    S = (S - S.mean(2, keepdims=True)) * np.hanning(l)
    out = np.zeros((R, N))
    for i, s in enumerate(starts):
        out[:, s:s + l] += S[:, i]
    return out


def build_refs_fast(R, Mo, fs, cfg, lo, hi):
    """Matches H.estimate.build_refs for cfg.regress in {bg, motion} (the frozen configuration)."""
    sigs = []
    if "bg" in cfg.regress:
        xs = [R[:, IDX[r]] for r in ("bg_l", "bg_r", "frame")]
        keep = [x for x in xs if np.ptp(x) > 0]
        if keep:
            P = pos_rows(np.stack(keep), cfg.proj_win_s, fs)
            G = np.stack([dsp.normalise_ref(x)[:, 1] for x in keep])
            for p, g in zip(P, G):                                            # same ordering as the original (pos, green per trace)
                sigs += [p, g]
    if "motion" in cfg.regress:
        scale = np.nanmedian(Mo[:, 2]) + 1e-9
        mo = np.column_stack([Mo[:, 0] / scale, Mo[:, 1] / scale, Mo[:, 2] / scale, Mo[:, 3]])
        for k in range(4):
            sigs.append(mo[:, k] - mo[:, k].mean())
    if not sigs:
        return None
    return bandpass_rows(np.stack(sigs), fs, lo, hi).T                       # [N, k]


@lru_cache(maxsize=32)
def _interp_weights(n: int, fs: float, glo: float, ghi: float, gstep: float):
    nfft = int(2 ** np.ceil(np.log2(max(n, 60.0 * fs / 0.5))))
    f = np.fft.rfftfreq(nfft, 1.0 / fs) * 60.0
    grid = dsp.bpm_grid(glo, ghi, gstep)
    j = np.clip(np.searchsorted(f, grid) - 1, 0, len(f) - 2)
    w = (grid - f[j]) / (f[j + 1] - f[j])
    return nfft, grid, j, w


def window_spectra_batch(x: np.ndarray, fs: float, glo: float, ghi: float, gstep: float) -> np.ndarray:
    """x[..., n] -> normalised Hann periodograms interpolated on the grid [..., K] (dsp.window_spectrum, batched)."""
    n = x.shape[-1]
    nfft, grid, j, w = _interp_weights(n, fs, glo, ghi, gstep)
    X = np.fft.rfft((x - x.mean(-1, keepdims=True)) * np.hanning(n), nfft, axis=-1)
    P = np.abs(X) ** 2
    p = P[..., j] * (1 - w) + P[..., j + 1] * w
    return p / (p.sum(-1, keepdims=True) + 1e-30)


def snr_db_batch(grid, P, fs):
    """dsp.snr_db at each spectrum's own peak, vectorised over leading axes."""
    hr = grid[np.argmax(P, -1)]
    sig = np.abs(grid - hr[..., None]) <= 6
    if True:
        use2 = (2 * hr < fs * 30 - 12)[..., None]
        sig = sig | (use2 & (np.abs(grid - 2 * hr[..., None]) <= 12))
    num = (P * sig).sum(-1) + 1e-30
    den = (P * ~sig).sum(-1) + 1e-30
    return 10 * np.log10(num / den)


def viterbi_fast(grid, logE, sigma_bpm, jump):
    """Same recursion as H._viterbi; the offset loop becomes a sliding-window max-plus operation."""
    T, K = logE.shape
    step = grid[1] - grid[0]
    sig = sigma_bpm / step
    offs = np.arange(-int(4 * sig) - 1, int(4 * sig) + 2)
    logtr = np.log(np.exp(-0.5 * (offs / sig) ** 2) / (np.sqrt(2 * np.pi) * sig) + jump / K)
    logjump = np.log(jump / K)
    m = int(offs.max())
    D = logE[0].copy()
    back = np.zeros((T, K), np.int32)
    ks = np.arange(K)
    for t in range(1, T):
        pad = np.full(K + 2 * m, -np.inf)
        pad[m:m + K] = D
        # candidate for state k and offset o comes from source k-o  -> pad index (k - o + m)
        win = sliding_window_view(pad, 2 * m + 1)                              # [K, 2m+1] ascending source index k-m .. k+m
        cand = win[:, ::-1] + logtr[None, :]                                   # column j <-> offset offs[j] ascending (source k-o)
        j = cand.argmax(1)
        val = cand[ks, j]
        jv = D.max() + logjump
        take = val > jv
        arg = np.where(take, ks - offs[j], int(D.argmax()))
        D = np.where(take, val, jv) + logE[t]
        back[t] = arg
    path = np.zeros(T, np.int32)
    path[-1] = int(D.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return grid[path]


def spectra_for_window(sig_rows, Mref, fs, nwin, hop, ridge, glo, ghi, gstep):
    """Regress references per window and compute window spectra. sig_rows [S,N]; returns spec [S,W,K], starts."""
    S, N = sig_rows.shape
    starts = np.arange(0, max(N - nwin, 0) + 1, hop)
    if len(starts) == 0:
        starts = np.array([0])
    idx = starts[:, None] + np.arange(nwin)[None]
    Xw = sig_rows[:, idx]                                                       # [S,W,n]
    if Mref is not None:
        Mw = Mref[idx]                                                          # [W,n,k]
        Mc = Mw - Mw.mean(1, keepdims=True)
        sd = Mc.std(1, keepdims=True)
        keep = sd > 1e-12
        Z = np.where(keep, Mc / np.where(keep, sd, 1.0), 0.0)
        A = np.einsum("wnk,wnl->wkl", Z, Z) + ridge * nwin * np.eye(Z.shape[2])[None]
        y = Xw - Xw.mean(-1, keepdims=True)
        rhs = np.einsum("wnk,swn->wks", Z, y)
        beta = np.linalg.solve(A, rhs)                                          # [W,k,S]
        Xw = Xw - np.einsum("wnk,wks->swn", Z, beta)
    return window_spectra_batch(Xw, fs, glo, ghi, gstep), starts


def fuse_variant(spec, snr, rois_all, rois, methods, mweights, cfg):
    """spec [M_all, R_all, W, K]; snr [M_all, R_all, W]. Returns fused E [W,K] (geo or sum), vectorised over windows."""
    K = spec.shape[-1]
    ri = [rois_all.index(r) for r in rois]
    acc = np.zeros(spec.shape[2:])
    for m, mw in zip(methods, mweights):
        mi = METHODS.index(m)
        z = snr[mi][ri] / cfg.roi_softmax_db                                    # [R,W]
        w = np.exp(z - z.max(0, keepdims=True))
        w = w / w.sum(0, keepdims=True)
        if "skin" in rois:
            k = rois.index("skin")
            low = w[k] < cfg.skin_floor
            scaled = w * ((1 - cfg.skin_floor) / np.maximum(1 - w[k], 1e-9))[None]
            scaled[k] = cfg.skin_floor
            w = np.where(low[None], scaled, w)
        sp = spec[mi][ri]                                                       # [R,W,K]
        if cfg.fusion == "geo":
            q = sp / (sp.sum(-1, keepdims=True) + 1e-30)
            acc += mw * np.einsum("rw,rwk->wk", w, np.log(q + 1e-3 / K))
        else:
            acc += mw * np.einsum("rw,rwk->wk", w, sp)
    if cfg.fusion == "geo":
        acc = np.exp(acc - acc.max(-1, keepdims=True))
    return acc / (acc.sum(-1, keepdims=True) + 1e-30)


METHODS = ("chrom", "pos")
ALL_ROIS = ("skin", "lfh", "ufh", "rmal", "lmal")


def estimate_variants(tr: dict, cfg: BackEndConfig, variants: dict[str, dict], prep=None) -> dict:
    """variants: name -> BackEndConfig overrides. Returns name -> dict(E=window spectra of used windows, raw=clip HR, grid)."""
    prep = prep if prep is not None else H.prepare(tr, cfg)
    if prep is None:
        return {}
    fs, tu, R, Mo, valid, info = prep
    grid = dsp.bpm_grid(cfg.bpm_lo, cfg.bpm_hi, cfg.grid_bpm)
    lo, hi = cfg.band_lo_hz, cfg.band_hi_hz
    dur = tu[-1] - tu[0]
    # unique intermediates: per-(method, ROI) band-passed pulse signals and the reference matrix
    rgb = np.stack([R[:, IDX[r]] for r in ALL_ROIS])                           # [5,N,3]
    raw = np.stack([chrom_rows(rgb, cfg.proj_win_s, fs, 0.65, 3.0), pos_rows(rgb, cfg.proj_win_s, fs)])   # [2,5,N]
    bv = bandpass_rows(raw.reshape(-1, raw.shape[-1]), fs, lo, hi).reshape(raw.shape)
    Mref = build_refs_fast(R, Mo, fs, cfg, lo, hi)
    cache, out = {}, {}
    for name, ov in variants.items():
        c = replace(cfg, **ov)
        win = min(c.win_s, max(dur - 1.0, 4.0))
        nwin = int(round(win * fs)); hop = int(round(c.hop_s * fs))
        if (nwin, hop) not in cache:                                            # spectra + SNR per window length, reused by every variant
            sp, starts = spectra_for_window(bv.reshape(-1, bv.shape[-1]), Mref, fs, nwin, hop, c.regress_ridge, c.bpm_lo, c.bpm_hi, c.grid_bpm)
            sp = sp.reshape(2, 5, len(starts), -1)
            cache[(nwin, hop)] = (sp, snr_db_batch(grid, sp, fs), starts, nwin)
        sp, snr, starts, nwin = cache[(nwin, hop)]
        missing = info.get("missing_rois", [])
        rois = tuple(r for r in c.rois if r not in missing) or ("skin",)
        E = fuse_variant(sp, snr, list(ALL_ROIS), rois, c.methods, c.method_weights, c)
        idx = starts[:, None] + np.arange(nwin)[None]
        wvalid = valid[idx].mean(1)
        use = wvalid >= 0.7
        if not use.any():
            use = np.ones(len(starts), bool)
        Eu = E[use]
        post = Eu / Eu.sum(1, keepdims=True)
        track = viterbi_fast(grid, np.log(post + 1e-12), c.track_sigma_bpm, c.track_jump)
        out[name] = dict(E=Eu, raw=float(np.median(track)) if c.clip_estimator == "track_median" else float(grid[np.argmax(Eu.mean(0))]), grid=grid)
    return out
