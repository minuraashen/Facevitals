"""PhysRecover screening variants on the shared batched signals (cached traces, no labels):
 A  recording-level temporal aggregation of the Viterbi HR track        F  adaptive temporal support (window duration)
 D  pulse-preserving artefact regression (protected peaks / quality-dependent ridge / Huber)
 E  evidence-adaptive CHROM/POS weights                                  G  generalised power-mean regional fusion"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
from scipy.signal import find_peaks

from . import fastrepo as F
from . import hapsd as HP

BETA_SNR = 0.0


# ------------------------------------------------------------------ G / E : fusion with power mean and adaptive method weights
def fuse_power(S, sp, p=0.0, beta=0.0):
    cfg, grid, fs = S["cfg"], S["grid"], S["fs"]
    snr = F.snr_db_batch(grid, sp, fs)                                                       # [M,R,W]
    z = snr / cfg.roi_softmax_db
    w = np.exp(z - z.max(1, keepdims=True)); w = w / w.sum(1, keepdims=True)
    k = list(HP.ROIS).index("skin")
    low = w[:, k] < cfg.skin_floor
    sc = w * ((1 - cfg.skin_floor) / np.maximum(1 - w[:, k], 1e-9))[:, None]; sc[:, k] = cfg.skin_floor
    w = np.where(low[:, None], sc, w)                                                         # [M,R,W]
    prior = np.array([0.7, 0.3])[:, None]                                                     # [M,1]
    snr_m = (w * snr).sum(1)                                                                  # [M,W]
    a = prior * np.exp(beta * (snr_m - snr_m.max(0, keepdims=True)))
    a = a / a.sum(0, keepdims=True)                                                           # method weights per window
    K = sp.shape[-1]
    q = sp / (sp.sum(-1, keepdims=True) + 1e-30)
    if p == 0.0:
        acc = np.einsum("mw,mrw,mrwk->wk", a, w, np.log(q + 1e-3 / K)); acc = np.exp(acc - acc.max(-1, keepdims=True))
    else:
        acc = np.einsum("mw,mrw,mrwk->wk", a, w, q ** p) ** (1.0 / p)
    return acc / (acc.sum(-1, keepdims=True) + 1e-30)


# ------------------------------------------------------------------ D : regression variants
def _windows(S):
    sig = S["bv"].reshape(-1, S["bv"].shape[-1])
    Xw = sig[:, S["idx"]]                                                                     # [10,W,n]
    Mw = S["Mref"][S["idx"]]                                                                  # [W,n,k]
    Mc = Mw - Mw.mean(1, keepdims=True); sd = Mc.std(1, keepdims=True); keep = sd > 1e-12
    Z = np.where(keep, Mc / np.where(keep, sd, 1.0), 0.0)
    return Xw, Z


def regress_variant(S, mode="ridge", kappa=2.0, n_peaks=3):
    cfg, nwin = S["cfg"], S["nwin"]
    if S["Mref"] is None:
        return HP.regressed(S)
    Xw, Z = _windows(S)
    S_, W, n = Xw.shape; k = Z.shape[2]
    lam = cfg.regress_ridge * nwin
    y = Xw - Xw.mean(-1, keepdims=True)
    if mode == "protected":
        # candidate cardiac subspace from the UNREGRESSED fused spectrum (no labels): sin/cos at its top peaks; references are orthogonalised against it
        sp0 = F.window_spectra_batch(Xw, S["fs"], cfg.bpm_lo, cfg.bpm_hi, cfg.grid_bpm).reshape(2, 5, W, -1)
        E0 = HP.fuse_geo(S, sp0); grid = S["grid"]; t = np.arange(n) / S["fs"]
        Q = np.zeros((W, n, 2 * n_peaks))
        for w_ in range(W):
            idx, _ = find_peaks(E0[w_], distance=int(8 / (grid[1] - grid[0])))
            idx = idx[np.argsort(-E0[w_][idx])][:n_peaks] if len(idx) else np.array([int(E0[w_].argmax())])
            cols = []
            for i in idx:
                f = grid[i] / 60.0; cols += [np.cos(2 * np.pi * f * t), np.sin(2 * np.pi * f * t)]
            Q[w_, :, :len(cols)] = np.stack(cols, 1)
        Qo, _ = np.linalg.qr(Q)
        Zc = Z - np.einsum("wnq,wqk->wnk", Qo, np.einsum("wnq,wnk->wqk", Qo, Z))
        sd = Zc.std(1, keepdims=True); keep = sd > 1e-9
        Z = np.where(keep, (Zc - Zc.mean(1, keepdims=True)) / np.where(keep, sd, 1.0), 0.0)
        A = np.einsum("wnk,wnl->wkl", Z, Z) + lam * np.eye(k)[None]
        beta = np.linalg.solve(A, np.einsum("wnk,swn->wks", Z, y))
        res = Xw - np.einsum("wnk,wks->swn", Z, beta)
    elif mode == "qridge":
        rho = np.abs(np.einsum("wnk,swn->swk", Z, y) / (np.linalg.norm(Z, axis=1)[None] * np.linalg.norm(y, axis=-1)[..., None] + 1e-12)).max(-1)   # [S,W]
        A = np.einsum("wnk,wnl->wkl", Z, Z)[None] + (lam * (1 + kappa * rho))[..., None, None] * np.eye(k)[None, None]
        beta = np.linalg.solve(A, np.einsum("wnk,swn->swk", Z, y)[..., None])[..., 0]
        res = Xw - np.einsum("wnk,swk->swn", Z, beta)
    elif mode == "huber":
        wts = np.ones((S_, W, n))
        for _ in range(3):
            A = np.einsum("swn,wnk,wnl->swkl", wts, Z, Z) + lam * np.eye(k)[None, None]
            b = np.linalg.solve(A, np.einsum("swn,wnk,swn->swk", wts, Z, y)[..., None])[..., 0]
            r = y - np.einsum("wnk,swk->swn", Z, b)
            sg = 1.4826 * np.median(np.abs(r - np.median(r, -1, keepdims=True)), -1, keepdims=True) + 1e-12
            wts = np.minimum(1.0, 1.345 * sg / (np.abs(r) + 1e-12))
        res = Xw - np.einsum("wnk,swk->swn", Z, b)
    else:
        return HP.regressed(S)
    return res.reshape(2, 5, W, n)


# ------------------------------------------------------------------ A : temporal aggregation of the HR track
def track_info(S, E):
    grid, cfg = S["grid"], S["cfg"]
    Eu = E[S["use"]]; post = Eu / Eu.sum(1, keepdims=True)
    tr = F.viterbi_fast(grid, np.log(post + 1e-12), cfg.track_sigma_bpm, cfg.track_jump)
    t = (S["starts"][S["use"]] + S["nwin"] / 2) / S["fs"]
    pm = np.array([post[i][np.abs(grid - tr[i]) <= 5].sum() for i in range(len(tr))])      # window peak mass around the tracked HR (quality)
    return tr, t, pm


def theil_sen(t, y):
    if len(t) < 4:
        return 0.0, float(np.median(y))
    i, j = np.triu_indices(len(t), 1)
    sl = np.median((y[j] - y[i]) / (t[j] - t[i] + 1e-9))
    return float(sl), float(np.median(y - sl * t))


def wmedian(x, w):
    o = np.argsort(x); c = np.cumsum(w[o]) / w.sum()
    return float(x[o][np.searchsorted(c, 0.5)])


def aggregations(S, E):
    tr, t, pm = track_info(S, E); T = len(tr); thirds = max(T // 3, 1)
    sl, ic = theil_sen(t, tr); tc = t.mean(); te = t.max()
    sig = abs(sl) * (t.max() - t.min()) > 10.0                                              # trajectory changes by >10 BPM over the clip
    return {"whole-clip median (baseline)": float(np.median(tr)), "first third median": float(np.median(tr[:thirds])), "last third median": float(np.median(tr[-thirds:])),
            "first window": float(tr[0]), "last window": float(tr[-1]), "quality-weighted median": wmedian(tr, pm + 1e-6),
            "local-linear (Theil-Sen) at clip centre": float(ic + sl * tc), "local-linear (Theil-Sen) at clip end": float(ic + sl * te),
            "stationarity-gated (trend -> end estimate, else median)": float(ic + sl * te) if sig else float(np.median(tr))}, dict(first=float(tr[0]), last=float(tr[-1]), slope=sl, mid=float(np.median(tr)))
