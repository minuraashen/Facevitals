"""End-to-end classical rPPG branch on one preprocessing-cache clip.

Cache dict (npz-compatible): t[T], rgb[T,8,3] (order skin,lfh,ufh,rmal,lmal,bg_l,bg_r,frame; 0-255,
NaN when no face), cnt[T,8], motion[T,4] (face cx, cy, scale, roll).

Pipeline: per-ROI gap fill (<= max_gap_s) -> anti-alias low-pass -> uniform resample at fs ->
per-ROI POS (and/or CHROM) -> NLMS cancel against references (motion derivatives and bg_l/bg_r/frame
relative RGB change, none carrying pulse) -> band-pass -> per-window power spectra per region ->
quality-aware fusion IN THE SPECTRAL DOMAIN (sum_r q_r P_r / sum_r q_r), so inter-region phase
differences cannot cancel.

causal=True: every stage uses only past samples (sosfilt, causal projections, NLMS, causal reference
standardisation); a window's spectrum at time t uses samples <= t. causal=False is an OFFLINE,
NON-REAL-TIME variant (zero-phase sosfiltfilt filters, acausal overlap-add projections, global
reference standardisation) for analysis only.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from scipy import signal

from facevitals.dsp import fill_gaps, resample_uniform, bandpass as _zero_phase_bandpass
from dsp.pos import pos_offline
from dsp.chrom import chrom_offline, green_offline
from dsp.nlms import nlms_cancel
from dsp.spectral_fusion import (normalized_spectrum, spectral_features, motion_contamination,
                                 region_agreement, quality_score)

ROI_ORDER = ["skin", "lfh", "ufh", "rmal", "lmal", "bg_l", "bg_r", "frame"]
SIGNAL_ROIS = ["skin", "lfh", "ufh", "rmal", "lmal"]


@dataclass
class ClassicalConfig:
    band: tuple[float, float] = (0.7, 3.0)
    grid_lo: float = 40.0
    grid_hi: float = 180.0
    grid_step: float = 0.5
    methods: tuple[str, ...] = ("pos",)          # subset of ("pos", "chrom")
    rois: tuple[str, ...] = tuple(SIGNAL_ROIS)
    proj_win_s: float = 1.6
    bp_order: int = 3
    use_nlms: bool = True
    nlms_order: int = 3
    nlms_eta: float = 0.02
    nlms_gate_threshold: float = 0.0
    max_gap_s: float = 1.0
    ref_tau_s: float = 10.0
    quality_weights: dict | None = None
    half_width_bpm: float = 6.0
    motion_scale: float = 1.0

    @property
    def grid(self) -> np.ndarray:
        return np.arange(self.grid_lo, self.grid_hi + 1e-9, self.grid_step)


def _ema(x: np.ndarray, alpha: float) -> np.ndarray:
    """Causal exponential moving average along axis 0, initialised at x[0]."""
    b, a = [alpha], [1.0, -(1.0 - alpha)]
    zi = (1.0 - alpha) * x[0][None] * np.ones((1,) + x.shape[1:])
    return signal.lfilter(b, a, x, axis=0, zi=zi)[0]


def _standardise(x: np.ndarray, fs: float, tau_s: float, causal: bool) -> np.ndarray:
    """Zero-mean unit-variance columns; causal -> EMA statistics (time constant tau_s), else global."""
    if not causal:
        return (x - x.mean(0)) / (x.std(0) + 1e-9)
    al = 1.0 - np.exp(-1.0 / (tau_s * fs))
    m = _ema(x, al)
    v = _ema((x - m) ** 2, al)
    return np.clip((x - m) / np.sqrt(v + 1e-12), -5.0, 5.0)


def _lowpass(x: np.ndarray, fs: float, fc: float, causal: bool) -> np.ndarray:
    sos = signal.butter(4, fc, "low", fs=fs, output="sos")
    if causal:
        zi = signal.sosfilt_zi(sos)[:, :, None] * x[0][None, None]
        return signal.sosfilt(sos, x, axis=0, zi=zi)[0]
    return signal.sosfiltfilt(sos, x, axis=0, padlen=min(30, len(x) - 1))


class ClassicalBranch:
    def __init__(self, config: ClassicalConfig | None = None):
        self.cfg = config or ClassicalConfig()
        self.grid = self.cfg.grid

    # ------------------------------------------------------------ conditioning
    def prepare(self, cache: dict, fs: float, causal: bool) -> dict | None:
        cfg = self.cfg
        t = np.asarray(cache["t"], dtype=np.float64)
        rgb = np.asarray(cache["rgb"], dtype=np.float64)
        cnt = np.nan_to_num(np.asarray(cache["cnt"], dtype=np.float64))
        mot = np.asarray(cache["motion"], dtype=np.float64)
        if len(t) < 8:
            return None
        valid = np.ones(len(t), bool)
        filled = rgb.copy()
        for r in range(rgb.shape[1]):
            filled[:, r], v = fill_gaps(t, rgb[:, r], cfg.max_gap_s)
            if r in (0, 7):
                valid &= v
        mot_f, _ = fill_gaps(t, mot, cfg.max_gap_s)
        good = np.isfinite(filled.reshape(len(t), -1)).all(1) & np.isfinite(mot_f).all(1)
        if good.sum() < 8:
            return None
        for arr in (filled.reshape(len(t), -1), mot_f):
            m = np.nanmean(arr[good], axis=0)
            arr[~np.isfinite(arr)] = np.take(m, np.where(~np.isfinite(arr))[1])
        X = np.concatenate([filled.reshape(len(t), -1), mot_f, cnt, valid[:, None].astype(float)], axis=1)
        nat = 1.0 / np.median(np.diff(t))
        if nat > 1.2 * fs:                                    # anti-alias before decimation
            tn, Xn = resample_uniform(t, X, nat)
            Xn[:, :28] = _lowpass(Xn[:, :28], nat, 0.4 * fs, causal)
            tu, Xu = resample_uniform(tn, Xn, fs)
        else:
            tu, Xu = resample_uniform(t, X, fs)
        return {"t": tu, "rgb": Xu[:, :24].reshape(-1, 8, 3), "motion": Xu[:, 24:28],
                "cnt": Xu[:, 28:36], "valid": Xu[:, 36] > 0.99}

    def references(self, rgb: np.ndarray, motion: np.ndarray, fs: float, causal: bool) -> np.ndarray:
        """[T,13]: motion derivatives (cx,cy,scale)/scale-normalised + roll, and bg_l/bg_r/frame
        relative RGB change. Contains no skin signal, hence no pulse."""
        sc = np.maximum(motion[:, 2:3], 1e-6)
        d = np.diff(motion, axis=0, prepend=motion[:1]) * fs
        dm = np.concatenate([d[:, :3] / sc, d[:, 3:4]], axis=1)
        al = 1.0 - np.exp(-1.0 / (self.cfg.ref_tau_s * fs))
        bgs = []
        for r in (5, 6, 7):
            x = rgb[:, r]
            base = _ema(x, al) if causal else x.mean(0, keepdims=True)
            bgs.append(x / (base + 1e-9) - 1.0)
        return _standardise(np.concatenate([dm] + bgs, axis=1), fs, self.cfg.ref_tau_s, causal)

    def bandpass(self, x: np.ndarray, fs: float, causal: bool) -> np.ndarray:
        lo, hi = self.cfg.band
        if not causal:
            return _zero_phase_bandpass(x, fs, lo, hi)
        sos = signal.butter(self.cfg.bp_order, [lo, min(hi, 0.45 * fs)], "band", fs=fs, output="sos")
        return signal.sosfilt(sos, x - x[0], axis=0)

    # ------------------------------------------------------------ per-region BVP
    def region_bvp(self, prep: dict, fs: float, causal: bool, nlms: bool | None = None) -> dict[str, np.ndarray]:
        cfg = self.cfg
        use_nlms = cfg.use_nlms if nlms is None else nlms
        refs = self.references(prep["rgb"], prep["motion"], fs, causal) if use_nlms else None
        out = {}
        for m in cfg.methods:
            fn = pos_offline if m == "pos" else chrom_offline
            for roi in cfg.rois:
                p = fn(prep["rgb"][:, ROI_ORDER.index(roi)], fs, cfg.proj_win_s, causal=causal)
                if use_nlms:
                    p = nlms_cancel(p, refs, cfg.nlms_order, cfg.nlms_eta, gate_threshold=cfg.nlms_gate_threshold)
                out[f"{m}:{roi}"] = self.bandpass(p, fs, causal)
        return out

    # ------------------------------------------------------------ spectra
    def window_spectra(self, x: np.ndarray, fs: float, win_s: float, hop_s: float):
        """x [T] -> (spectra [K,bins], end indices [K]); windows end at sample index s+W-1."""
        W, hop = int(round(win_s * fs)), max(1, int(round(hop_s * fs)))
        if len(x) < W:
            return np.zeros((0, len(self.grid))), np.zeros(0, int)
        seg = sliding_window_view(x, W)[::hop]
        ends = np.arange(0, len(x) - W + 1, hop) + W - 1
        return normalized_spectrum(seg, fs, self.grid), ends

    def clip_hr(self, spectra: np.ndarray, quality: np.ndarray | None = None) -> float:
        """argmax of the quality-weighted mean window spectrum, restricted to the cardiac band."""
        if len(spectra) == 0:
            return float("nan")
        w = np.ones(len(spectra)) if quality is None else np.asarray(quality) + 1e-6
        mean = (w[:, None] * spectra).sum(0) / w.sum()
        inb = (self.grid >= 60 * self.cfg.band[0]) & (self.grid <= 60 * self.cfg.band[1])
        return float(self.grid[inb][np.argmax(mean[inb])])

    # ------------------------------------------------------------ main
    def process(self, cache_dict: dict, win_s: float = 10.0, hop_s: float = 1.0, fs: float = 20.0,
                causal: bool = True) -> dict:
        """Returns dict: t [K] window-end times, fs, t_uniform [Tu], grid, bvp [Tu] (first region),
        bvp_regions {name: [Tu]}, spectra [K,bins] (quality-fused), region_spectra {name: [K,bins]},
        quality [K] in [0,1], region_quality [K,R], coverage [K], hr [K] (peak of fused spectrum),
        clip_hr, causal. causal=False is the offline non-real-time variant."""
        cfg = self.cfg
        prep = self.prepare(cache_dict, fs, causal)
        nb = len(self.grid)
        empty = {"t": np.zeros(0), "fs": fs, "grid": self.grid, "spectra": np.zeros((0, nb)),
                 "quality": np.zeros(0), "hr": np.zeros(0), "clip_hr": float("nan"),
                 "region_spectra": {}, "region_quality": np.zeros((0, 0)), "coverage": np.zeros(0),
                 "bvp": np.zeros(0), "bvp_regions": {}, "t_uniform": np.zeros(0), "causal": causal}
        if prep is None:
            return empty
        bvps = self.region_bvp(prep, fs, causal)
        names = list(bvps)
        spec, ends = {}, None
        for n in names:
            spec[n], ends = self.window_spectra(bvps[n], fs, win_s, hop_s)
        K, R, W = len(ends), len(names), int(round(win_s * fs))
        if K == 0:
            return {**empty, "t_uniform": prep["t"], "bvp_regions": bvps, "bvp": bvps[names[0]]}
        # per-frame coverage (valid face x ROI pixel count vs its clip median), window means
        cs = np.concatenate([[0.0], np.cumsum(prep["valid"].astype(float))])
        vfrac = (cs[ends + 1] - cs[ends + 1 - W]) / W
        cov = np.zeros((K, R))
        for j, n in enumerate(names):
            c = prep["cnt"][:, ROI_ORDER.index(n.split(":")[1])]
            med = np.median(c[prep["valid"]]) if prep["valid"].any() else 1.0
            cc = np.concatenate([[0.0], np.cumsum(np.minimum(c / (med + 1e-9), 1.0))])
            cov[:, j] = vfrac * (cc[ends + 1] - cc[ends + 1 - W]) / W
        S = np.stack([spec[n] for n in names], axis=1)               # [K,R,bins]
        rq = np.zeros((K, R))
        fused = np.zeros((K, nb))
        qual = np.zeros(K)
        for k in range(K):
            mc = motion_contamination(prep["motion"][ends[k] + 1 - W:ends[k] + 1], fs, cfg.motion_scale)
            ag = region_agreement(S[k], self.grid)
            for j in range(R):
                f = spectral_features(S[k, j], self.grid, cfg.half_width_bpm)
                rq[k, j] = quality_score({**f, "motion": mc, "coverage": cov[k, j], "agreement": ag},
                                         cfg.quality_weights)
            fused[k] = (rq[k, :, None] * S[k]).sum(0) / (rq[k].sum() + 1e-12)
            f = spectral_features(fused[k], self.grid, cfg.half_width_bpm)
            qual[k] = quality_score({**f, "motion": mc, "coverage": cov[k].mean(), "agreement": ag},
                                    cfg.quality_weights)
        return {"t": prep["t"][ends], "fs": fs, "grid": self.grid, "t_uniform": prep["t"],
                "bvp": bvps[names[0]], "bvp_regions": bvps, "spectra": fused,
                "region_spectra": {n: spec[n] for n in names}, "quality": qual, "region_quality": rq,
                "coverage": cov.mean(1), "hr": self.grid[np.argmax(fused, axis=1)],
                "clip_hr": self.clip_hr(fused, qual), "causal": causal}


def textbook_baselines(cache_dict: dict, win_s: float = 10.0, hop_s: float = 1.0, fs: float = 20.0,
                       causal: bool = True, config: ClassicalConfig | None = None, roi: str = "skin") -> dict:
    """Clip-level HR (bpm; peak of the mean window spectrum within the 0.7-3 Hz band) on one ROI for the
    ablation entries A0_green, A1_pos, A2_chrom, A3_pos_nlms. Same conditioning as ClassicalBranch."""
    br = ClassicalBranch(config)
    prep = br.prepare(cache_dict, fs, causal)
    if prep is None:
        return {k: float("nan") for k in ("A0_green", "A1_pos", "A2_chrom", "A3_pos_nlms")}
    x = prep["rgb"][:, ROI_ORDER.index(roi)]
    cfg = br.cfg
    refs = br.references(prep["rgb"], prep["motion"], fs, causal)
    p_pos = pos_offline(x, fs, cfg.proj_win_s, causal=causal)
    sigs = {"A0_green": green_offline(x, fs), "A1_pos": p_pos,
            "A2_chrom": chrom_offline(x, fs, cfg.proj_win_s, causal=causal),
            "A3_pos_nlms": nlms_cancel(p_pos, refs, cfg.nlms_order, cfg.nlms_eta,
                                       gate_threshold=cfg.nlms_gate_threshold)}
    return {k: br.clip_hr(br.window_spectra(br.bandpass(v, fs, causal), fs, win_s, hop_s)[0])
            for k, v in sigs.items()}
