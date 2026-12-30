"""Back end: cached traces -> heart rate.

Per window (frozen v2: 8 s, 1 s hop): CHROM/POS pulse per ROI -> reference regression (background, frame, head
motion; ridge) -> spectrum -> SNR-weighted fusion over ROIs and projections (full-skin floor; weighted mean or
geometric) -> optional population prior (exponent gamma, reported separately) -> Viterbi track (per-second HR)
and the clip HR (cfg.clip_estimator: time-averaged posterior, or the median of the track in v2).
Confidence features are returned for calibration. config.py defaults are overridden by config/method.json.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from . import dsp
from .config import BackEndConfig
from .roi import ALL_NAMES

IDX = {n: i for i, n in enumerate(ALL_NAMES)}
PROJ = {"chrom": dsp.chrom, "pos": dsp.pos, "green": lambda x, fs, w: dsp.green(x, fs)}   # green: benchmark only


@dataclass
class HRResult:
    clip_hr: float                     # final clip estimate (with prior if gamma > 0)
    clip_hr_raw: float                 # physics only (gamma = 0)
    t: np.ndarray                      # per-second time stamps (window centres, s)
    hr: np.ndarray                     # per-second HR track (bpm)
    window_peak: np.ndarray            # per-window argmax of the fused spectrum (no tracking)
    confidence: float = np.nan         # filled by the calibrator
    features: dict = field(default_factory=dict)
    flags: list = field(default_factory=list)
    grid: np.ndarray | None = None
    clip_spectrum: np.ndarray | None = None
    bvp_t: np.ndarray | None = None
    bvp: np.ndarray | None = None      # band-passed CHROM pulse of the full-skin ROI (processed_signal)
    fs: float = np.nan
    window_spectra: np.ndarray | None = None   # fused per-window spectra used for the clip estimate (T x K)


CLIP_MODES = ("posterior", "geo_time", "track_median")


def clip_from_spectra(E: np.ndarray, grid: np.ndarray, mu: float, sd: float, gamma: float,
                      mode: str = "posterior", sigma_bpm: float = 3.0, jump: float = 1e-3) -> float:
    """Clip HR from per-window spectra, posterior_t ~ E_t * prior^gamma (per-window normalised).
    mode "posterior": argmax of the time-averaged posterior; "geo_time": argmax of its geometric mean over
    windows (a peak must persist); "track_median": median of the Viterbi track. Lets evaluation re-fit the
    prior (mu, sd from training folds only) without re-running the front end."""
    lp = -0.5 * ((grid - mu) / sd) ** 2
    post = E * np.exp(gamma * (lp - lp.max()))
    post /= post.sum(1, keepdims=True)
    if mode == "geo_time":
        return float(grid[np.argmax(np.log(post + 1e-3 / len(grid)).mean(0))])
    if mode == "track_median":
        return float(np.median(_viterbi(grid, np.log(post + 1e-12), sigma_bpm, jump)))
    return float(grid[np.argmax(post.mean(0))])


def _viterbi(grid: np.ndarray, logE: np.ndarray, sigma_bpm: float, jump: float) -> np.ndarray:
    T, K = logE.shape
    step = grid[1] - grid[0]
    sig = sigma_bpm / step
    offs = np.arange(-int(4 * sig) - 1, int(4 * sig) + 2)
    logtr = np.log(np.exp(-0.5 * (offs / sig) ** 2) / (np.sqrt(2 * np.pi) * sig) + jump / K)
    logjump = np.log(jump / K)
    D = logE[0].copy()
    back = np.zeros((T, K), np.int32)
    for t in range(1, T):
        best = np.full(K, D.max() + logjump)            # a jump from the best state anywhere
        arg = np.full(K, int(D.argmax()))
        for o, lt in zip(offs, logtr):
            src = np.arange(K) - o
            ok = (src >= 0) & (src < K)
            cand = np.full(K, -np.inf)
            cand[ok] = D[src[ok]] + lt
            upd = cand > best
            best[upd], arg[upd] = cand[upd], src[upd]
        D = best + logE[t]
        back[t] = arg
    path = np.zeros(T, np.int32)
    path[-1] = int(D.argmax())
    for t in range(T - 1, 0, -1):
        path[t - 1] = back[t, path[t]]
    return grid[path]


def prepare(tr: dict, cfg: BackEndConfig):
    """Uniform-grid traces from a cached trace dict. Returns (fs, tu, rgb[T,R,3], motion[T,4], valid_frac, info)."""
    t, rgb, motion = tr["t"].astype(float), tr["rgb"].astype(float), tr["motion"].astype(float)
    info = {}
    alt = {"geometric": "fskin", "frozen": "skin_frozen"}       # skin-region ablation: swap the full-skin ROI
    if cfg.skin_roi in alt:
        key = alt[cfg.skin_roi]
        if key not in tr or len(tr[key]) != len(t):
            raise ValueError(f"skin_roi={cfg.skin_roi!r} needs traces with {key!r} (re-extract them)")
        rgb[:, IDX["skin"]] = tr[key]
    elif cfg.skin_roi != "gated":
        raise ValueError(f"unknown skin_roi {cfg.skin_roi!r}")
    native = 1.0 / np.median(np.diff(t)) if len(t) > 2 else np.nan
    fs = float(min(30.0, round(native)))
    info["fs_native"] = native
    sig_cols = [IDX[n] for n in ("skin",)]
    ok = np.all(np.isfinite(rgb[:, sig_cols, 0]), axis=1)
    info["face_frac"] = float(ok.mean()) if len(ok) else 0.0
    if ok.sum() < 3 * fs:
        return None
    # reference patches may be NaN when they fall outside the frame: fill them on their own, over time,
    # so they never invalidate frames where the face itself was measured
    for name in ("bg_l", "bg_r", "frame"):
        k = IDX[name]
        for c in range(3):
            col = rgb[:, k, c]
            good = np.isfinite(col)
            if good.sum() < 2:
                rgb[:, k, c] = 1.0
            elif not good.all():
                rgb[:, k, c] = np.interp(t, t[good], col[good])
    # signal ROIs other than the full-skin mask can be occluded (cap, hair, bindi): a sub-ROI measured in
    # under half of the face frames is dropped from the fusion; shorter gaps are interpolated over time
    missing = []
    for name in ("lfh", "ufh", "rmal", "lmal"):
        k = IDX[name]
        good = np.isfinite(rgb[:, k, 0]) & ok
        if good.sum() < 0.5 * ok.sum():
            missing.append(name)
            rgb[:, k, :] = np.where(ok[:, None], rgb[:, IDX["skin"], :], np.nan)
        elif (ok & ~good).any():
            for c in range(3):
                rgb[ok, k, c] = np.interp(t[ok], t[good], rgb[good, k, c])
    info["missing_rois"] = missing
    X = np.concatenate([rgb.reshape(len(t), -1), motion], axis=1)
    X, valid = dsp.fill_gaps(t, np.where(ok[:, None], X, np.nan), 1.0)
    first, last = np.flatnonzero(ok)[[0, -1]]
    X, t2, valid = X[first:last + 1], t[first:last + 1], valid[first:last + 1]
    if not np.isfinite(X).all():
        colmean = np.nanmean(np.where(np.isfinite(X), X, np.nan), axis=0, keepdims=True)
        X = np.where(np.isfinite(X), X, np.nan_to_num(colmean, nan=1.0))
    # codec frame-type pumping comb on the frame index, before resampling (C5, docs/14)
    # The pumping is a global quantiser effect: estimate its pattern on the background/frame references
    # (which carry no pulse) and regress that pattern out of the face signals later ("regress", default).
    # "comb" subtracts it from every trace directly (also removes a real pulse at fs/P: kept for comparison).
    P = None
    codec = None
    # on-device traces are computed from camera frames before any encoding: there is no codec pattern to find,
    # and a false detection would regress part of the pulse out (docs/14 §6.4)
    c5meta = (tr.get("meta") or {}).get("c5") or {}
    no_codec = isinstance(c5meta, dict) and c5meta.get("mode") == "on-device traces"
    info["codec_check"] = not no_codec
    if cfg.gop_comb != "off" and not no_codec:
        ref = X[:, IDX["frame"] * 3 + 1]
        # only periods whose fundamental fs/P falls inside the pulse band matter; out-of-band pumping
        # (e.g. period 3-8 at 30 fps = 3.75-10 Hz) is removed by the band-pass anyway
        inband = tuple(P_ for P_ in (2, 3, 4, 5, 6, 8) if cfg.band_lo_hz <= fs / P_ <= cfg.band_hi_hz)
        P = dsp.detect_gop_period(ref, periods=inband) if inband else None
        if P and cfg.gop_comb == "comb":
            X = dsp.gop_comb(X, P, win=int(2 * fs))
        elif P:
            cols = [IDX[n] * 3 + 1 for n in ("frame", "bg_l", "bg_r")]
            R0 = X[:, cols]
            codec = R0 - dsp.gop_comb(R0, P, win=int(2 * fs))      # the periodic codec component only
    info["gop_period"] = P
    if codec is not None:
        X = np.concatenate([X, codec], axis=1)
    tu, Xu = dsp.resample_uniform(t2, X, fs)
    if codec is not None:
        info["codec_refs"] = Xu[:, -codec.shape[1]:]
        Xu = Xu[:, :-codec.shape[1]]
    vu = np.interp(tu, t2, valid.astype(float)) > 0.5
    R = Xu[:, :rgb.shape[1] * 3].reshape(len(tu), rgb.shape[1], 3)
    Mo = Xu[:, rgb.shape[1] * 3:]
    R = dsp.despike(R)
    info["valid_frac"] = float(vu.mean())
    return fs, tu, R, Mo, vu, info


def estimate(tr: dict, cfg: BackEndConfig, keep_bvp: bool = True) -> HRResult | None:
    prep = prepare(tr, cfg)
    if prep is None:
        return None
    fs, tu, R, Mo, valid, info = prep
    grid = dsp.bpm_grid(cfg.bpm_lo, cfg.bpm_hi, cfg.grid_bpm)
    lo, hi = cfg.band_lo_hz, cfg.band_hi_hz
    dur = tu[-1] - tu[0]
    win = min(cfg.win_s, max(dur - 1.0, 4.0))
    nwin = int(round(win * fs))
    hop = int(round(cfg.hop_s * fs))
    starts = list(range(0, max(len(tu) - nwin, 0) + 1, hop)) or [0]

    # pulse signals per (method, roi), and projected references
    rois = tuple(r for r in cfg.rois if r not in info.get("missing_rois", [])) or ("skin",)
    bvps = {}
    for m in cfg.methods:
        for r in rois:
            bvps[(m, r)] = dsp.bandpass(PROJ[m](R[:, IDX[r]], fs, cfg.proj_win_s), fs, lo, hi)
    def build_refs(lo, hi):
        refs = []
        for tag, use_pos, use_green in (("bg", True, True), ("bg_pos", True, False), ("bg_green", False, True)):
            if tag not in cfg.regress:
                continue
            for r in ("bg_l", "bg_r", "frame"):
                x = R[:, IDX[r]]
                if np.ptp(x) > 0:
                    if use_pos:
                        refs.append(dsp.bandpass(dsp.pos(x, fs, cfg.proj_win_s), fs, lo, hi))
                    if use_green:
                        refs.append(dsp.bandpass(dsp.normalise_ref(x)[:, 1], fs, lo, hi))
        if "bg_chrom" in cfg.regress:
            for r in ("bg_l", "bg_r", "frame"):
                x = R[:, IDX[r]]
                if np.ptp(x) > 0:
                    refs.append(dsp.bandpass(dsp.chrom(x, fs, cfg.proj_win_s), fs, lo, hi))
        if "motion" in cfg.regress or "motion_d" in cfg.regress:
            scale = np.nanmedian(Mo[:, 2]) + 1e-9
            mo = np.column_stack([Mo[:, 0] / scale, Mo[:, 1] / scale, Mo[:, 2] / scale, Mo[:, 3]])
            for k in range(4):
                mk = mo[:, k] - mo[:, k].mean()
                if "motion" in cfg.regress:
                    refs.append(dsp.bandpass(mk, fs, lo, hi))
                if "motion_d" in cfg.regress:
                    refs.append(dsp.bandpass(np.gradient(mk) * fs, fs, lo, hi))
        if "skin_luma" in cfg.regress:                         # per-ROI brightness steps (exposure / shading)
            x = R[:, IDX["skin"]].mean(1)
            refs.append(dsp.bandpass(x / x.mean() - 1, fs, lo, hi))
        if info.get("codec_refs") is not None:                   # codec frame-type pumping (C5)
            for k in range(info["codec_refs"].shape[1]):
                refs.append(dsp.bandpass(info["codec_refs"][:, k], fs, lo, hi))
        return np.column_stack(refs) if refs else None

    Mref = build_refs(lo, hi)

    harm = None
    if cfg.harmonic_weight > 0:                           # 2nd-harmonic evidence from a wide-band copy
        hi_w = min(2 * hi + 0.2, 0.45 * fs)
        r0 = "skin" if "skin" in rois else rois[0]
        harm = dict(refs=build_refs(lo, hi_w), hi=hi_w,
                    bvp={m: dsp.bandpass(PROJ[m](R[:, IDX[r0]], fs, cfg.proj_win_s), fs, lo, hi_w)
                         for m in cfg.methods},
                    grid2=2 * grid, ok=(2 * grid) / 60.0 <= hi_w)
    T = len(starts)
    E = np.zeros((T, len(grid)))
    wpeak = np.zeros(T)
    roi_agree = np.zeros(T)
    snr_fused = np.zeros(T)
    wvalid = np.zeros(T)
    sub = [r for r in rois if r != "skin"]
    for i, s in enumerate(starts):
        sl = slice(s, s + nwin)
        Mw = Mref[sl] if Mref is not None else None
        spec, snrs = {}, {}
        for (m, r), b in bvps.items():
            x = dsp.regress_out(b[sl], Mw, cfg.regress_ridge, cfg.ref_min_corr)
            p = dsp.window_spectrum(x, fs, grid)
            spec[(m, r)] = p
            snrs[(m, r)] = dsp.snr_db(grid, p, grid[np.argmax(p)], fs)
        acc = np.zeros(len(grid))
        geo = cfg.fusion == "geo"
        for m, mw in zip(cfg.methods, cfg.method_weights):
            z = np.array([snrs[(m, r)] for r in rois]) / cfg.roi_softmax_db
            w = np.exp(z - z.max())
            w /= w.sum()
            if "skin" in rois:
                k = rois.index("skin")
                if w[k] < cfg.skin_floor:
                    w = w * (1 - cfg.skin_floor) / max(1 - w[k], 1e-9)
                    w[k] = cfg.skin_floor
            for r, wr in zip(rois, w):
                if geo:                                     # weighted geometric mean of normalised spectra
                    q = spec[(m, r)] / (spec[(m, r)].sum() + 1e-30)
                    acc += mw * wr * np.log(q + 1e-3 / len(grid))
                else:
                    acc += mw * wr * spec[(m, r)]
        if geo:
            acc = np.exp(acc - acc.max())
        if harm is not None:                                # add the 2nd-harmonic power at 2f (normalised)
            Mh = harm["refs"][sl] if harm["refs"] is not None else None
            h2 = np.zeros(len(grid))
            for m, mw in zip(cfg.methods, cfg.method_weights):
                xh = dsp.regress_out(harm["bvp"][m][sl], Mh, cfg.regress_ridge, cfg.ref_min_corr)
                ph = dsp.window_spectrum(xh, fs, harm["grid2"])
                h2 += mw * ph / (ph.sum() + 1e-30)
            # multiplicative: a candidate needs power at f AND at 2f (an additive term lets f/2 collect the
            # true pulse peak as its "harmonic" and jump to the sub-harmonic)
            h2 = h2 / (h2[harm["ok"]].mean() if harm["ok"].any() else 1.0)
            h2 = np.where(harm["ok"], h2, 1.0)                # no evidence above Nyquist: neutral
            acc = acc / (acc.sum() + 1e-30) * (h2 + 1e-3) ** cfg.harmonic_weight
        if cfg.coherence and len(sub) >= 2:                 # in-phase cross-spectral fusion (Architecture C)
            Xs = []
            for r in sub:
                x = dsp.regress_out(bvps[(cfg.methods[0], r)][sl], Mw, cfg.regress_ridge, cfg.ref_min_corr)
                n = len(x)
                nfft = int(2 ** np.ceil(np.log2(max(n, 60.0 * fs / 0.5))))
                F = np.fft.rfft((x - x.mean()) * np.hanning(n), nfft)
                f = np.fft.rfftfreq(nfft, 1 / fs) * 60
                Xs.append(np.interp(grid, f, F.real) + 1j * np.interp(grid, f, F.imag))
            cs = np.zeros(len(grid))
            for a in range(len(Xs)):
                for b in range(a + 1, len(Xs)):
                    cs += np.real(Xs[a] * np.conj(Xs[b]))
            cs = np.clip(cs, 0, None)
            if cs.sum() > 0:
                acc = 0.5 * acc / acc.sum() + 0.5 * cs / cs.sum()
        acc /= acc.sum() + 1e-30
        E[i] = acc
        wpeak[i] = grid[np.argmax(acc)]
        peaks = [grid[np.argmax(spec[(cfg.methods[0], r)])] for r in rois]
        roi_agree[i] = np.mean(np.abs(np.array(peaks) - wpeak[i]) <= 5)
        snr_fused[i] = dsp.snr_db(grid, acc, wpeak[i], fs)
        wvalid[i] = valid[sl].mean()

    wt = (np.array(starts) + nwin / 2) / fs + tu[0]
    use = wvalid >= 0.7
    if not use.any():
        use = np.ones(T, bool)
    Eu = E[use]
    logprior = -0.5 * ((grid - cfg.prior_mu) / cfg.prior_sd) ** 2
    mean_raw = Eu.mean(0)
    mode = cfg.clip_estimator if cfg.clip_estimator in CLIP_MODES else "posterior"
    clip_raw = clip_from_spectra(Eu, grid, cfg.prior_mu, cfg.prior_sd, 0.0, mode, cfg.track_sigma_bpm, cfg.track_jump)
    post = Eu * np.exp(cfg.prior_gamma * (logprior - logprior.max()))
    post /= post.sum(1, keepdims=True)
    mean_post = post.mean(0)
    track = _viterbi(grid, np.log(post + 1e-12), cfg.track_sigma_bpm, cfg.track_jump)
    if cfg.clip_estimator == "track_median":
        clip = float(np.median(track))
    elif cfg.clip_estimator == "first10":
        clip = float(np.median(track[: max(1, int(round(10 / cfg.hop_s)) - int(round(cfg.win_s / 2)))]))
    elif cfg.clip_estimator == "geo_time":
        clip = clip_from_spectra(Eu, grid, cfg.prior_mu, cfg.prior_sd, cfg.prior_gamma, "geo_time")
    elif cfg.clip_estimator == "last10":
        clip = float(np.median(track[-max(1, int(round(10 / cfg.hop_s)) - int(round(cfg.win_s / 2))):]))
    else:
        clip = float(grid[np.argmax(mean_post)])

    pk = np.abs(grid - clip) <= 5
    feats = dict(
        peak_mass=float(mean_post[pk].sum()),
        peak_mass_raw=float(mean_raw[np.abs(grid - clip_raw) <= 5].sum()),
        snr_clip=dsp.snr_db(grid, mean_raw, clip_raw, fs),
        snr_win_med=float(np.median(snr_fused[use])),
        roi_agree=float(roi_agree[use].mean()),
        track_sd=float(np.std(track)),
        win_consistency=float(np.mean(np.abs(wpeak[use] - clip_raw) <= 5)),
        motion_px=float(np.median(np.abs(np.diff(Mo[:, :2], axis=0)).sum(1)) / (np.nanmedian(Mo[:, 2]) + 1e-9)),
        # head motion per second (face-size units/s): independent of resolution AND frame rate (C4, C5)
        motion_s=float(np.median(np.abs(np.diff(Mo[:, :2], axis=0)).sum(1)) / (np.nanmedian(Mo[:, 2]) + 1e-9) * fs),
        duration=float(dur), fs=fs, valid_frac=info["valid_frac"], face_frac=info["face_frac"],
        n_windows=int(use.sum()), gop_period=info["gop_period"] or 0,
    )
    flags = []
    if dur < 8:
        flags.append("SHORT")
    if info["face_frac"] < 0.5:
        flags.append("NO_FACE")
    if info["gop_period"]:
        flags.append("CODEC_PATTERN_REGRESSED")
    res = HRResult(clip_hr=clip, clip_hr_raw=clip_raw, t=wt, hr=track, window_peak=wpeak, features=feats,
                   flags=flags, grid=grid, clip_spectrum=mean_post, fs=fs, window_spectra=Eu)
    if keep_bvp:
        res.bvp_t, res.bvp = tu, bvps[(cfg.methods[0], "skin" if "skin" in rois else rois[0])]
    return res
