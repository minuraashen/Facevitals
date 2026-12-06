"""Batched spectral analysis, cross-region/motion coherence, harmonic-aware candidate generation and ranker features."""
from __future__ import annotations

import numpy as np

from .pipeline import (SPConfig, band_index, bandpass_batch, build_refs, detrend, peaks_topk, prepare, projections, quad_interp, regress_out, welch_batch)

FEAT_NAMES = ["freq", "peak_power", "prominence", "peak_to_bg", "entropy", "coherence", "region_agree", "est_agree",
              "fundamental", "harm2", "half_freq", "motion_coh", "stability", "tracking", "skin_vis", "autocorr"]
EST_NAMES = ["pos", "chrom", "omit", "multi", "harmonic", "autocorr"]


def _smooth(a, k):
    k = max(int(k), 1)
    return np.convolve(a, np.ones(k) / k, mode="same")


def analyze(rec: dict, cfg: SPConfig | None = None, prep: dict | None = None, tm: dict | None = None, extra_freqs=None) -> dict | None:
    """tm: optional dict that receives per-stage wall times (ms) for latency profiling."""
    import time
    _t0 = time.perf_counter()
    def _lap(name):
        nonlocal _t0
        if tm is not None:
            now = time.perf_counter(); tm[name] = tm.get(name, 0.0) + (now - _t0) * 1e3; _t0 = now
    cfg = cfg or SPConfig()
    P = prep if prep is not None else prepare(rec, cfg)
    _lap('resample+regions')
    C, N, fs = P["C"], P["N"], cfg.fs
    if not P.get("usable", True):
        return None
    L = int(round(cfg.proj_win_s * fs))
    if N < max(L + 8, int(5 * fs)):
        return None
    meth = tuple(cfg.use_methods)
    pr = projections(C, L, meth)
    _lap('projections POS/CHROM/OMIT')
    Z = np.stack([pr[m] for m in meth])                                                 # [M,R,N]
    Z = bandpass_batch(Z, fs, cfg.band_lo_hz, cfg.band_hi_hz, cfg.filt_order, cfg.causal)
    mo = P["motion"].astype(np.float64)
    sc = np.maximum(mo[:, 2], 1.0)
    mv = np.stack([np.gradient(mo[:, 0]) * fs / sc, np.gradient(mo[:, 1]) * fs / sc, np.gradient(np.unwrap(mo[:, 3])) * fs,
                   np.gradient(mo[:, 2]) * fs / sc])
    _lap('detrend+bandpass')
    if cfg.regress:
        Z = regress_out(Z, build_refs(P, cfg, mv), cfg.ridge)
    _lap('artefact regression')
    M, R, _ = Z.shape
    seg, hop = int(cfg.seg_s * fs), int(cfg.seg_hop_s * fs)
    Xf, st = welch_batch(Z, seg, hop, cfg.nfft)                                          # [M,R,S,F]
    f_bpm, bi = band_index(fs, cfg.nfft, cfg.bpm_lo, cfg.bpm_hi)
    step = f_bpm[1] - f_bpm[0]
    Xb = Xf[..., bi]
    pw = (Xb.real ** 2 + Xb.imag ** 2)                                                   # [M,R,S,Fb]
    Pn_seg = pw / np.maximum(pw.sum(-1, keepdims=True), 1e-20)
    Pxx = Pn_seg.mean(2)                                                                 # [M,R,Fb] normalised per region
    # ---- cross-region coherence (Welch-averaged cross spectra of the first method, usually POS)
    S = Xb.shape[2]
    X0 = Xb[0]                                                                           # [R,S,Fb]
    Sxy = np.einsum("rsf,tsf->rtf", X0, X0.conj()) / S
    Sxx = np.real(np.einsum("rsf,rsf->rf", X0, X0.conj())) / S
    coh = np.abs(Sxy) ** 2 / np.maximum(Sxx[:, None] * Sxx[None], 1e-20)                 # [R,R,Fb]
    wv = (P["valid"].mean(1) > 0.5).astype(np.float64)
    pairw = wv[:, None] * wv[None] * (1 - np.eye(R))
    coh_f = (coh * pairw[..., None]).sum((0, 1)) / max(pairw.sum(), 1e-9)                # [Fb]
    reg_coh = (coh * pairw[..., None]).sum(1) / np.maximum(pairw.sum(1), 1e-9)[:, None]  # [R,Fb] coherence of r with others
    _lap('welch fft + coherence')
    # ---- region reliability (no reference HR; no absolute-brightness penalty)
    vfrac = P["valid"].mean(1)
    sat = P["sat"].mean(1)
    prom = Pxx[0].max(-1) * Pxx.shape[-1]                                                # peak / mean power
    pk = Pxx[0].argmax(-1)
    agree = np.array([np.mean(np.abs(f_bpm[pk] - f_bpm[pk[r]]) <= 4) for r in range(R)])
    qr = vfrac * (1 - np.clip(sat * 4, 0, 0.9)) * (prom / (1 + prom)) * (0.25 + agree)
    qr = qr * (wv > 0) + 1e-6
    w = qr / qr.sum()
    A = np.einsum("r,mrf->mf", w, Pxx)                                                   # per-method aggregated spectrum
    A_all = A.mean(0)
    A_all = A_all / A_all.sum()
    # ---- harmonic-sum spectrum and autocorrelation periodicity spectrum
    f2 = np.interp(2 * f_bpm, f_bpm, A_all, right=0.0)
    HSS = A_all + 0.5 * f2
    agg = np.einsum("r,rn->n", w, Z[0])
    ac = np.fft.irfft(np.abs(np.fft.rfft(agg - agg.mean(), n=2 * N)) ** 2)[:N]
    ac = ac / max(ac[0], 1e-12)
    lag = 60.0 * fs / f_bpm
    ACf = np.clip(np.interp(lag, np.arange(N), ac), 0, None)
    E = np.stack([A[0], A[min(1, M - 1)], A[min(2, M - 1)], A_all, HSS / HSS.sum(), ACf / max(ACf.sum(), 1e-12)])   # [6,Fb]
    _lap('region quality + aggregation + acf')
    # ---- candidates: top-k peaks per estimator, merged within tolerance (vectorised grouping)
    idx = peaks_topk(E, cfg.cand_per_est)
    rows = np.repeat(np.arange(E.shape[0]), idx.shape[1])
    ii, rr = idx.reshape(-1), rows
    okc = ii >= 0
    ii, rr = ii[okc], rr[okc]
    if len(ii) == 0:
        return None
    h = E[rr, ii] / E[rr].max(1)
    fr = f_bpm[ii] + quad_interp_rows(E, rr, ii, step)
    o = np.argsort(fr)
    fr, h, rr = fr[o], h[o], rr[o]
    grp = np.concatenate([[0], np.cumsum(np.diff(fr) > cfg.merge_bpm)])
    ng = grp[-1] + 1
    gs = np.bincount(grp, h, ng)
    gf = np.bincount(grp, h * fr, ng) / np.maximum(gs, 1e-12)
    nest = np.array([len(set(rr[grp == g])) for g in range(ng)]) if ng < 40 else np.bincount(grp, minlength=ng)
    keep = np.argsort(-gs)[:cfg.max_cand]
    cf, cs, cn = gf[keep], gs[keep], nest[keep]
    src = np.zeros(len(cf), np.int8)                                   # 0: SpectraPhys candidate, 1: externally supplied (e.g. repository estimates)
    if extra_freqs is not None and len(extra_freqs):
        ef = np.asarray(extra_freqs, float)
        ef = ef[(ef >= cfg.bpm_lo) & (ef <= cfg.bpm_hi) & np.isfinite(ef)]
        new = np.array([e for e in ef if np.all(np.abs(cf - e) > 1.5)])
        if len(new):
            cf = np.concatenate([cf, new]); cs = np.concatenate([cs, np.zeros(len(new))]); cn = np.concatenate([cn, np.zeros(len(new))])
            src = np.concatenate([src, np.ones(len(new), np.int8)])
    _lap('candidates')
    # ---- motion coherence between the aggregated pulse and rigid-motion derivatives (Welch-averaged)
    Xa, _ = welch_batch(agg[None], seg, hop, cfg.nfft)
    Xm, _ = welch_batch(mv, seg, hop, cfg.nfft)
    Xa, Xm = Xa[0][:, bi], Xm[:, :, bi]
    Saa = (np.abs(Xa) ** 2).mean(0)
    Smm = (np.abs(Xm) ** 2).mean(1)
    Sam = np.einsum("sf,msf->mf", Xa, Xm.conj()) / Xa.shape[0]
    mcoh = (np.abs(Sam) ** 2 / np.maximum(Saa[None] * Smm, 1e-20)).max(0)               # [Fb]
    # ---- features
    wide = max(int(round(2.0 / step)), 1)
    Aall_s, coh_s, mcoh_s = _smooth(A_all, 3), _smooth(coh_f, 2 * wide + 1), _smooth(mcoh, 2 * wide + 1)
    bgmed = np.median(A_all)
    ent = float(-(A_all * np.log(A_all + 1e-12)).sum() / np.log(len(A_all)))
    Aseg = (w[None, :, None] * Pn_seg.mean(0)[None].transpose(0, 1, 2)).sum(1) if False else np.einsum("r,rsf->sf", w, Pn_seg.mean(0))
    seg_pk = f_bpm[Aseg.argmax(-1)]
    cnt_n = P["cnt"].mean(1) / max(P["cnt"].mean(1).max(), 1.0)
    nr = len(cf)
    lm = lambda arr, f, wd: np.array([arr[(f_bpm >= x - wd) & (f_bpm <= x + wd)].max() if ((f_bpm >= x - wd) & (f_bpm <= x + wd)).any() else 0.0 for x in np.atleast_1d(f)])
    amax = A_all.max()
    fund = lm(A_all, cf, 2.5) / amax
    X16 = np.stack([
        (cf - 80.0) / 50.0,                                                              # 1 candidate frequency
        np.interp(cf, f_bpm, Aall_s) / amax,                                             # 2 normalised peak power
        np.clip(np.interp(cf, f_bpm, Aall_s) - bgmed, 0, None) / amax,                   # 3 prominence over the median background
        np.log1p(np.interp(cf, f_bpm, Aall_s) / (A_all.mean() + 1e-12)),                 # 4 peak-to-background ratio
        np.full(nr, ent),                                                                # 5 spectral entropy
        np.interp(cf, f_bpm, coh_s),                                                     # 6 cross-region coherence
        np.array([np.sum(w * (np.abs(f_bpm[Pxx[0].argmax(-1)] - x) <= 4)) for x in cf]),  # 7 region agreement
        cn / E.shape[0],                                                                 # 8 estimator agreement
        fund,                                                                            # 9 fundamental evidence
        lm(A_all, 2 * cf, 3.0) / amax * (2 * cf <= cfg.bpm_hi),                          # 10 second-harmonic evidence
        lm(A_all, cf / 2, 3.0) / amax * (cf / 2 >= cfg.bpm_lo),                          # 11 half-frequency evidence
        np.interp(cf, f_bpm, mcoh_s),                                                    # 12 motion coherence
        np.array([np.mean(np.abs(seg_pk - x) <= 5) for x in cf]),                        # 13 temporal stability
        np.full(nr, float(P["track"].mean())),                                           # 14 tracking reliability
        np.full(nr, float((vfrac * cnt_n).mean())),                                      # 15 skin visibility
        np.interp(cf, f_bpm, ACf / max(ACf.max(), 1e-12)),                               # 16 autocorrelation evidence
    ], 1).astype(np.float32)
    _lap('motion coherence + features')
    hr_est = {n: float(f_bpm[E[i].argmax()] + quad_interp(E[i], np.array([E[i].argmax()]), step)[0]) for i, n in enumerate(EST_NAMES)}
    return dict(freqs=cf, X=X16, score=cs, src=src, hr_est=hr_est, grid=f_bpm, spec=A_all.astype(np.float32), region_w=w)


def quad_interp_rows(E, rr, ii, step):
    out = np.zeros(len(ii))
    i = np.clip(ii, 1, E.shape[1] - 2)
    a, b, c = E[rr, i - 1], E[rr, i], E[rr, i + 1]
    d = a - 2 * b + c
    off = np.where(np.abs(d) > 1e-12, 0.5 * (a - c) / d, 0.0)
    return np.clip(off, -0.5, 0.5) * step
