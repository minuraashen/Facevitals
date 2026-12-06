"""HAPSD experiments: harmonic-aware scoring, frequency-selective conditional spectra, cross-spectral consensus, posterior aggregation.
All variants start from the SAME batched per-window pulse signals as the shared-graph repository estimator, so differences between
variants are due only to the spectral estimation / selection step. No labels are used here."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

from facevitals import dsp
from facevitals import hr as H

from . import fastrepo as F

ROIS = F.ALL_ROIS
METH = F.METHODS


def stack(tr: dict, cfg):
    prep = H.prepare(tr, cfg)
    if prep is None:
        return None
    fs, tu, R, Mo, valid, info = prep
    grid = dsp.bpm_grid(cfg.bpm_lo, cfg.bpm_hi, cfg.grid_bpm)
    lo, hi = cfg.band_lo_hz, cfg.band_hi_hz
    rgb = np.stack([R[:, F.IDX[r]] for r in ROIS])
    raw = np.stack([F.chrom_rows(rgb, cfg.proj_win_s, fs, 0.65, 3.0), F.pos_rows(rgb, cfg.proj_win_s, fs)])
    bv = F.bandpass_rows(raw.reshape(-1, raw.shape[-1]), fs, lo, hi).reshape(raw.shape)           # [2,5,N]
    Mref = F.build_refs_fast(R, Mo, fs, cfg, lo, hi)
    dur = tu[-1] - tu[0]
    win = min(cfg.win_s, max(dur - 1.0, 4.0)); nwin = int(round(win * fs)); hop = int(round(cfg.hop_s * fs))
    N = bv.shape[-1]
    starts = np.arange(0, max(N - nwin, 0) + 1, hop)
    if len(starts) == 0:
        starts = np.array([0])
    idx = starts[:, None] + np.arange(nwin)[None]
    wvalid = valid[idx].mean(1)
    use = wvalid >= 0.7
    if not use.any():
        use = np.ones(len(starts), bool)
    return dict(cfg=cfg, fs=fs, grid=grid, bv=bv, Mref=Mref, nwin=nwin, hop=hop, starts=starts, idx=idx, use=use, Mo=Mo, info=info, dur=dur)


def regressed(S):
    """Time-domain ridge-regressed windows [2,5,W,n] (the repository's regression, batched)."""
    sig = S["bv"].reshape(-1, S["bv"].shape[-1])
    Xw = sig[:, S["idx"]]
    Mref, cfg, nwin = S["Mref"], S["cfg"], S["nwin"]
    if Mref is not None:
        Mw = Mref[S["idx"]]
        Mc = Mw - Mw.mean(1, keepdims=True); sd = Mc.std(1, keepdims=True); keep = sd > 1e-12
        Z = np.where(keep, Mc / np.where(keep, sd, 1.0), 0.0)
        A = np.einsum("wnk,wnl->wkl", Z, Z) + cfg.regress_ridge * nwin * np.eye(Z.shape[2])[None]
        y = Xw - Xw.mean(-1, keepdims=True)
        beta = np.linalg.solve(A, np.einsum("wnk,swn->wks", Z, y))
        Xw = Xw - np.einsum("wnk,wks->swn", Z, beta)
    return Xw.reshape(2, 5, len(S["starts"]), nwin)


def spectra_from_windows(S, Xw):
    cfg = S["cfg"]
    return F.window_spectra_batch(Xw, S["fs"], cfg.bpm_lo, cfg.bpm_hi, cfg.grid_bpm)             # [2,5,W,K]


def fuse_geo(S, sp):
    cfg = S["cfg"]; grid = S["grid"]
    snr = F.snr_db_batch(grid, sp, S["fs"])
    return F.fuse_variant(sp, snr, list(ROIS), tuple(ROIS), METH, (0.7, 0.3), cfg)


def clip_from_E(S, E, how="viterbi"):
    """Recording-level HR from per-window spectra E[W,K]. Returns (hr, Eu)."""
    grid, cfg = S["grid"], S["cfg"]
    Eu = E[S["use"]]
    post = Eu / Eu.sum(1, keepdims=True)
    if how == "viterbi":
        return float(np.median(F.viterbi_fast(grid, np.log(post + 1e-12), cfg.track_sigma_bpm, cfg.track_jump))), Eu
    if how == "peak_median":
        return float(np.median(grid[np.argmax(Eu, 1)])), Eu
    step = grid[1] - grid[0]; sig = cfg.track_sigma_bpm / step
    offs = np.arange(-int(4 * sig) - 1, int(4 * sig) + 2); tr = np.exp(-0.5 * (offs / sig) ** 2); tr /= tr.sum()
    def pred(a):                                                      # banded transition = convolution with the Gaussian kernel (+ uniform jump floor)
        b = np.convolve(a, tr, mode="same")
        return (1 - cfg.track_jump) * b + cfg.track_jump / len(a)
    T = len(post); al = np.zeros_like(post); be = np.ones_like(post)
    a = post[0] / post[0].sum(); al[0] = a
    for t in range(1, T):
        a = pred(a) * post[t]; a /= a.sum(); al[t] = a
    for t in range(T - 2, -1, -1):
        b = pred(be[t + 1] * post[t + 1]); be[t] = b / b.sum()
    g = al * be; g /= g.sum(1, keepdims=True)
    if how == "fb_map_median":
        return float(np.median(grid[np.argmax(g, 1)])), Eu
    m = g.mean(0); c = np.cumsum(m / m.sum())                           # fb_post_median: median of the time-averaged smoothed posterior
    return float(grid[np.searchsorted(c, 0.5)]), Eu


# ------------------------------------------------------------------ E2 harmonic-aware scoring on the fused spectrum
def harmonic_score(E, grid, w2, w3, nu):
    """Score(f) = E(f) * penalty(f/2)  +  w2 E(2f) + w3 E(3f);  penalty = 1/(1 + nu * E(f/2)/max E).  Harmonics beyond the grid are 0.
    The penalty implements the hypothesis 'f is the 2nd harmonic of f/2' (evidence at f/2); the sums implement 'f is the fundamental'."""
    def at(mult):
        return np.stack([np.interp(grid * mult, grid, e, left=0.0, right=0.0) for e in E])
    out = E.copy()
    if nu > 0:
        out = out / (1 + nu * at(0.5) / E.max(1, keepdims=True))
    if w2 > 0:
        out = out + w2 * at(2.0)
    if w3 > 0:
        out = out + w3 * at(3.0)
    return out / out.sum(1, keepdims=True)


# ------------------------------------------------------------------ E3 frequency-selective conditional spectrum
def conditional_spectra(S, lam0, smooth_bpm=8.0, floor=0.02, use_regressed=False):
    """S_cond(f) = S_pp - S_pz (S_zz + lam I)^-1 S_zp per window, cross-spectra smoothed over +-smooth_bpm (frequency averaging replaces
    the unavailable repeated snapshots); lam = lam0 * mean eigenvalue (trace/k); result floored at floor*S_pp. Returns [2,5,W,K]."""
    cfg, fs, grid = S["cfg"], S["fs"], S["grid"]
    nwin = S["nwin"]; Xw = (regressed(S) if use_regressed else S["bv"].reshape(-1, S["bv"].shape[-1])[:, S["idx"]].reshape(2, 5, len(S["starts"]), nwin))
    Xw = Xw.reshape(10, len(S["starts"]), nwin)
    Mw = S["Mref"][S["idx"]]
    Mc = Mw - Mw.mean(1, keepdims=True); sd = Mc.std(1, keepdims=True); keep = sd > 1e-12
    Z = np.where(keep, Mc / np.where(keep, sd, 1.0), 0.0)                             # [W,n,k]
    nfft, _, j, w = F._interp_weights(nwin, fs, cfg.bpm_lo, cfg.bpm_hi, cfg.grid_bpm)
    fb = np.fft.rfftfreq(nfft, 1 / fs) * 60.0
    band = np.where((fb >= cfg.bpm_lo - 12) & (fb <= cfg.bpm_hi + 12))[0]
    han = np.hanning(nwin)
    y = Xw - Xw.mean(-1, keepdims=True)
    Xf = np.fft.rfft(y * han, nfft, axis=-1)[..., band]                               # [S,W,F]
    Zf = np.fft.rfft(np.transpose(Z, (0, 2, 1)) * han, nfft, axis=-1)[..., band]      # [W,k,F]
    m = max(int(round(smooth_bpm / (fb[1] - fb[0]))), 1)
    sm = lambda a: uniform_filter1d(a, size=m, axis=-1, mode="nearest")
    Spp = sm(np.abs(Xf) ** 2)                                                         # [S,W,F]
    Szz = sm(Zf[:, :, None, :] * np.conj(Zf[:, None, :, :]))                          # [W,k,k,F]
    Spz = sm(Xf[:, :, None, :] * np.conj(Zf[None]))                                   # [S,W,k,F]
    k = Z.shape[2]
    trc = np.real(np.trace(Szz, axis1=1, axis2=2)) / k                                # [W,F]
    A = Szz + (lam0 * trc)[:, None, None, :] * np.eye(k)[None, :, :, None]
    At = np.moveaxis(A, -1, 1)                                                        # [W,F,k,k]
    rhs = np.moveaxis(np.conj(Spz), (0, 3), (3, 1))                                   # [W,F,k,S]  (S_zp)
    b = np.linalg.solve(At, rhs)
    quad = np.real(np.einsum("swkf,wfks->swf", Spz, b))
    cond = np.maximum(Spp - quad, floor * Spp)
    # interpolate to the bpm grid (fb restricted to band): power on the grid
    fbb = fb[band]
    jj = np.clip(np.searchsorted(fbb, grid) - 1, 0, len(fbb) - 2)
    ww = (grid - fbb[jj]) / (fbb[jj + 1] - fbb[jj])
    P = cond[..., jj] * (1 - ww) + cond[..., jj + 1] * ww
    P = P / (P.sum(-1, keepdims=True) + 1e-30)
    return P.reshape(2, 5, len(S["starts"]), -1)


# ------------------------------------------------------------------ E4/E5 cross-region consensus (frequency-smoothed cross-spectral matrix across the 5 ROI signals)
def cross_spectral(S, Xw, smooth_bpm=8.0):
    cfg, fs, grid = S["cfg"], S["fs"], S["grid"]
    nwin = S["nwin"]
    nfft, _, _, _ = F._interp_weights(nwin, fs, cfg.bpm_lo, cfg.bpm_hi, cfg.grid_bpm)
    fb = np.fft.rfftfreq(nfft, 1 / fs) * 60.0
    band = np.where((fb >= cfg.bpm_lo - 12) & (fb <= cfg.bpm_hi + 12))[0]
    y = Xw - Xw.mean(-1, keepdims=True)
    Xf = np.fft.rfft(y * np.hanning(nwin), nfft, axis=-1)[..., band]                  # [M,R,W,F]
    m = max(int(round(smooth_bpm / (fb[1] - fb[0]))), 1)
    C = uniform_filter1d(Xf[:, :, None] * np.conj(Xf[:, None]), size=m, axis=-1, mode="nearest")   # [M,R,R,W,F]
    fbb = fb[band]
    jj = np.clip(np.searchsorted(fbb, grid) - 1, 0, len(fbb) - 2); ww = (grid - fbb[jj]) / (fbb[jj + 1] - fbb[jj])
    return C, jj, ww


def eigenmode_spectrum(S, Xw):
    """E5: dominant eigenvalue of the ROI cross-spectral matrix at each frequency (consensus physiological eigenmode)."""
    C, jj, ww = cross_spectral(S, Xw)
    Cm = np.moveaxis(C, (1, 2), (-2, -1))                                             # [M,W,F,R,R]
    lam = np.linalg.eigvalsh(Cm)[..., -1]                                             # [M,W,F]
    P = lam[..., jj] * (1 - ww) + lam[..., jj + 1] * ww
    P = P / (P.sum(-1, keepdims=True) + 1e-30)
    wm = np.array([0.7, 0.3])[:, None, None]
    return (wm * P).sum(0) / (wm * P).sum(0).sum(-1, keepdims=True)


def coherence_fusion(S, Xw, sp, gamma):
    """E4: per-frequency ROI weights = repository SNR-softmax weights x (mean coherence of the ROI with the others)^gamma (arithmetic fusion)."""
    C, jj, ww = cross_spectral(S, Xw)
    d = np.real(np.einsum("mrrwf->mrwf", C)) + 1e-30
    coh = np.abs(C) ** 2 / (d[:, :, None] * d[:, None])                                # [M,R,R,W,F]
    R = coh.shape[1]
    coh_r = (coh.sum(2) - 1.0) / (R - 1)
    coh_r = coh_r[..., jj] * (1 - ww) + coh_r[..., jj + 1] * ww                       # [M,R,W,K]
    snr = F.snr_db_batch(S["grid"], sp, S["fs"]) / S["cfg"].roi_softmax_db
    w = np.exp(snr - snr.max(1, keepdims=True)); w /= w.sum(1, keepdims=True)
    k = list(ROIS).index("skin"); low = w[:, k] < S["cfg"].skin_floor
    sc = w * ((1 - S["cfg"].skin_floor) / np.maximum(1 - w[:, k], 1e-9))[:, None]; sc[:, k] = S["cfg"].skin_floor
    w = np.where(low[:, None], sc, w)
    wf = w[..., None] * np.clip(coh_r, 1e-3, 1) ** gamma
    wf = wf / wf.sum(1, keepdims=True)
    Pm = (wf * sp).sum(1)                                                              # [M,W,K]
    wm = np.array([0.7, 0.3])[:, None, None]
    E = (wm * Pm).sum(0)
    return E / E.sum(-1, keepdims=True)


# ------------------------------------------------------------------ E7 regularised GEVD: cardiac energy relative to nuisance covariance
def gevd_spectrum(S, lam):
    """Per window and frequency, the largest generalised eigenvalue of (A(f), B(f) + lam*mean_eig(A) I): A = cross-spectral matrix of the
    regression-cleaned ROI signals (candidate cardiac energy), B = cross-spectral matrix of the component the reference regression REMOVED
    (motion / illumination nuisance, same ROI channels). The eigenvector is the ROI combination that maximises cardiac-to-nuisance energy."""
    clean = regressed(S)
    raw = S["bv"].reshape(-1, S["bv"].shape[-1])[:, S["idx"]].reshape(2, 5, len(S["starts"]), S["nwin"])
    A, jj, ww = cross_spectral(S, clean)
    B, _, _ = cross_spectral(S, raw - clean)
    Am, Bm = np.moveaxis(A, (1, 2), (-2, -1)), np.moveaxis(B, (1, 2), (-2, -1))                 # [M,W,F,R,R]
    R = Am.shape[-1]
    tr = np.real(np.trace(Am, axis1=-2, axis2=-1)) / R
    Bm = Bm + (lam * tr)[..., None, None] * np.eye(R)
    L = np.linalg.cholesky(Bm + 1e-12 * np.eye(R))
    Li = np.linalg.inv(L)
    Cm = Li @ Am @ np.conj(np.swapaxes(Li, -1, -2))
    Cm = 0.5 * (Cm + np.conj(np.swapaxes(Cm, -1, -2)))
    lam1 = np.linalg.eigvalsh(Cm)[..., -1]
    P = lam1[..., jj] * (1 - ww) + lam1[..., jj + 1] * ww
    P = P / (P.sum(-1, keepdims=True) + 1e-30)
    wm = np.array([0.7, 0.3])[:, None, None]
    E = (wm * P).sum(0)
    return E / E.sum(-1, keepdims=True)


# ------------------------------------------------------------------ E8 phase-consistent coherent integration
def coherent_spectrum(S, smooth_bpm=8.0):
    """Align each ROI's complex spectrum to the full-skin ROI by the phase of the frequency-smoothed cross-spectrum, normalise by ROI power
    and sum coherently; |sum|^2 keeps components with consistent inter-ROI phase and averages down incoherent noise."""
    cfg, fs, grid = S["cfg"], S["fs"], S["grid"]
    clean = regressed(S); nwin = S["nwin"]
    nfft, _, _, _ = F._interp_weights(nwin, fs, cfg.bpm_lo, cfg.bpm_hi, cfg.grid_bpm)
    fb = np.fft.rfftfreq(nfft, 1 / fs) * 60.0
    band = np.where((fb >= cfg.bpm_lo - 12) & (fb <= cfg.bpm_hi + 12))[0]
    y = clean - clean.mean(-1, keepdims=True)
    X = np.fft.rfft(y * np.hanning(nwin), nfft, axis=-1)[..., band]                         # [M,R,W,F]
    m = max(int(round(smooth_bpm / (fb[1] - fb[0]))), 1)
    k = list(ROIS).index("skin")
    Crs = uniform_filter1d(X * np.conj(X[:, k:k + 1]), size=m, axis=-1, mode="nearest")
    Srr = uniform_filter1d(np.abs(X) ** 2, size=m, axis=-1, mode="nearest") + 1e-30
    ph = np.exp(-1j * np.angle(Crs))
    Y = (X * ph / np.sqrt(Srr)).sum(1) / X.shape[1]                                          # [M,W,F]
    P = np.abs(Y) ** 2
    fbb = fb[band]
    jj = np.clip(np.searchsorted(fbb, grid) - 1, 0, len(fbb) - 2); ww = (grid - fbb[jj]) / (fbb[jj + 1] - fbb[jj])
    P = P[..., jj] * (1 - ww) + P[..., jj + 1] * ww
    P = P / (P.sum(-1, keepdims=True) + 1e-30)
    wm = np.array([0.7, 0.3])[:, None, None]
    E = (wm * P).sum(0)
    return E / E.sum(-1, keepdims=True)


# ------------------------------------------------------------------ diagnostics at the REFERENCE frequency (labels used only for diagnosis)
def stats_at(f_ref, grid, E_mean, roi_mean, coh_roi, coh_mot):
    near3 = np.abs(grid - f_ref) <= 3
    near5 = np.abs(grid - f_ref) <= 5
    band_w = grid[-1] - grid[0]
    out = dict(conc5=float(E_mean[near5].sum()), enrich=float(E_mean[near5].sum() / (near5.sum() / len(grid))),
               peakiness=float(E_mean[near3].mean() / (np.median(E_mean) + 1e-30)),
               roi_enrich=float(np.mean([r[near5].sum() / (near5.sum() / len(grid)) for r in roi_mean])),
               coh_roi=float(coh_roi[near3].mean()), coh_motion=float(coh_mot[near3].mean()))
    return out


def diag_recording(S):
    """Mean clean spectra, ROI coherence and motion coherence (frequency-smoothed, averaged over windows)."""
    cfg, fs, grid = S["cfg"], S["fs"], S["grid"]
    clean = regressed(S)
    sp = spectra_from_windows(S, clean)                                                      # [2,5,W,K]
    use = S["use"]
    roi_mean = (np.array([0.7, 0.3])[:, None, None, None] * sp[:, :, use]).sum(0).mean(1)    # [5,K]
    E = fuse_geo(S, sp)[use]
    E_mean = (E / E.sum(1, keepdims=True)).mean(0)
    C, jj, ww = cross_spectral(S, clean[:1])
    d = np.real(np.einsum("mrrwf->mrwf", C)) + 1e-30
    coh = np.abs(C) ** 2 / (d[:, :, None] * d[:, None])
    R = coh.shape[1]
    coh_roi = ((coh.sum((1, 2)) - R) / (R * (R - 1)))[0][use].mean(0)
    coh_roi = coh_roi[jj] * (1 - ww) + coh_roi[jj + 1] * ww
    # motion coherence between the skin signal and the four rigid-motion references (last 4 columns of the reference matrix)
    Mref = S["Mref"]
    if Mref is None or Mref.shape[1] < 4:
        coh_mot = np.zeros(len(grid))
    else:
        mot = Mref[S["idx"]][..., -4:]                                                       # [W,n,4]
        nwin = S["nwin"]; nfft, _, _, _ = F._interp_weights(nwin, fs, cfg.bpm_lo, cfg.bpm_hi, cfg.grid_bpm)
        fb = np.fft.rfftfreq(nfft, 1 / fs) * 60.0; band = np.where((fb >= cfg.bpm_lo - 12) & (fb <= cfg.bpm_hi + 12))[0]
        han = np.hanning(nwin)
        Xs = np.fft.rfft((clean[0, 0] - clean[0, 0].mean(-1, keepdims=True)) * han, nfft, axis=-1)[..., band]       # [W,F]
        Mf = np.fft.rfft((np.transpose(mot, (0, 2, 1)) - mot.mean(1)[:, :, None]) * han, nfft, axis=-1)[..., band]   # [W,4,F]
        m = max(int(round(8.0 / (fb[1] - fb[0]))), 1); sm = lambda a: uniform_filter1d(a, size=m, axis=-1, mode="nearest")
        c = np.abs(sm(Xs[:, None] * np.conj(Mf))) ** 2 / (sm(np.abs(Xs) ** 2)[:, None] * sm(np.abs(Mf) ** 2) + 1e-30)
        cm = c.max(1)[use].mean(0)
        fbb = fb[band]; j2 = np.clip(np.searchsorted(fbb, grid) - 1, 0, len(fbb) - 2); w2 = (grid - fbb[j2]) / (fbb[j2 + 1] - fbb[j2])
        coh_mot = cm[j2] * (1 - w2) + cm[j2 + 1] * w2
    return grid, E_mean, roi_mean, coh_roi, coh_mot


def gevd_beamformer(S, lam):
    """E7b: use the GEVD only as a spatial filter. w(f) = top generalised eigenvector (unit norm); the spectrum is the filtered cardiac power w^H A w
    (a power, unlike the eigenvalue ratio, which is dominated by bins with little nuisance)."""
    clean = regressed(S)
    raw = S["bv"].reshape(-1, S["bv"].shape[-1])[:, S["idx"]].reshape(2, 5, len(S["starts"]), S["nwin"])
    A, jj, ww = cross_spectral(S, clean)
    B, _, _ = cross_spectral(S, raw - clean)
    Am, Bm = np.moveaxis(A, (1, 2), (-2, -1)), np.moveaxis(B, (1, 2), (-2, -1))
    R = Am.shape[-1]
    tr = np.real(np.trace(Am, axis1=-2, axis2=-1)) / R
    Bm = Bm + (lam * tr)[..., None, None] * np.eye(R)
    L = np.linalg.cholesky(Bm + 1e-12 * np.eye(R)); Li = np.linalg.inv(L)
    Cm = Li @ Am @ np.conj(np.swapaxes(Li, -1, -2)); Cm = 0.5 * (Cm + np.conj(np.swapaxes(Cm, -1, -2)))
    _, V = np.linalg.eigh(Cm); v = V[..., -1]                                                  # [M,W,F,R]
    w = np.einsum("...ji,...j->...i", np.conj(Li), v)                                           # w = L^{-H} v
    w = w / (np.linalg.norm(w, axis=-1, keepdims=True) + 1e-30)
    P = np.real(np.einsum("...i,...ij,...j->...", np.conj(w), Am, w))
    P = P[..., jj] * (1 - ww) + P[..., jj + 1] * ww
    P = P / (P.sum(-1, keepdims=True) + 1e-30)
    wm = np.array([0.7, 0.3])[:, None, None]
    E = (wm * P).sum(0)
    return E / E.sum(-1, keepdims=True)
