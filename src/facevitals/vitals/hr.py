"""Window -> HR per method (first baseline, D23).

For each method and each ROI the buffer reports ready: ``extract_waveform`` (short holes
bridged, optional detrend, as configured) -> HR frequency by the configured estimator
(periodogram peak, Welch peak or peak counting) -> bpm, plus a periodogram spectral SNR (a quality
feature only; no threshold is applied until thresholds are fitted on development data).
The method's HR combines the usable ROIs (``roi_combination``, D29 comparison):
- ``median``: median of the per-ROI HRs (D23 first run);
- ``best_snr``: HR of the ROI with the highest spectral SNR in this window;
- ``snr_weighted``: per-ROI HRs averaged with weights 10^(SNR_dB / 10) (power ratio);
- ``spectrum_mean``: each ROI's band periodogram normalised to unit sum, the spectra
  averaged on a common frequency grid, one peak taken (evidence combined before deciding;
  always periodogram-based);
- ``forehead`` / ``left_cheek`` / ``right_cheek``: that ROI only (information, e.g. masks).
A ROI with NaN SNR gets weight 0 / is never "best"; if no usable ROI has a finite SNR,
``best_snr`` and ``snr_weighted`` fall back to the median.

Validity (``VitalResult``, only OK carries a value):
- ``NO_FACE``: no target locked yet; ``TARGET_LOST``: the target was lost;
- ``UNSUPPORTED_SAMPLING``: buffer fps outside the supported range;
- ``WARMING_UP``: less than one window since the last reset;
- ``INSUFFICIENT_SAMPLES``: window ready but no ROI usable;
- ``OUT_OF_RANGE``: combined HR outside ``output_range_bpm``;
- ``LOW_QUALITY``: an otherwise OK value failing an active quality threshold (D30,
  ``vitals/quality.py``). Quality features are recorded for every update either way.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from facevitals.buffer import BufferState, BufferWindow
from facevitals.contracts import Validity, VitalParameter, VitalResult
from facevitals.rppg.classical import METHODS, extract_waveform
from facevitals.signal.detrend import DETRENDS
from facevitals.signal.filters import HR_BAND_HZ
from facevitals.signal.spectrum import (
    SPECTRAL_METHODS,
    band_spectrum,
    estimate_frequency,
    peak_dominance_db,
    spectral_snr_db,
)
from facevitals.vitals.quality import QualityGate

__all__ = ["ROI_COMBINATIONS", "HrEstimator", "HrUpdate", "RoiHr", "combine_rois"]

ROI_COMBINATIONS = ("median", "best_snr", "snr_weighted", "spectrum_mean", "forehead", "left_cheek", "right_cheek")


def combine_rois(rows: Sequence[RoiHr], mode: str = "median", spectra: Mapping | None = None) -> float:
    """One HR (bpm) from the per-ROI results; NaN when nothing usable. ``spectra`` maps ROI name
    to (freqs Hz, power) and is needed only for ``spectrum_mean``."""
    use = [r for r in rows if r.usable and np.isfinite(r.bpm)]
    if mode in ("forehead", "left_cheek", "right_cheek"):
        use = [r for r in use if r.roi == mode]
        return use[0].bpm if use else float("nan")
    if not use:
        return float("nan")
    bpm = np.array([r.bpm for r in use])
    snr = np.array([r.snr_db for r in use])
    if mode == "median":
        return float(np.median(bpm))
    if mode in ("best_snr", "snr_weighted"):
        if not np.isfinite(snr).any():
            return float(np.median(bpm))
        if mode == "best_snr":
            return float(bpm[np.nanargmax(snr)])
        w = np.where(np.isfinite(snr), 10.0 ** (np.nan_to_num(snr, nan=-np.inf) / 10.0), 0.0)
        return float(np.sum(w * bpm) / np.sum(w))
    if mode == "spectrum_mean":
        specs = [spectra[r.roi] for r in use if spectra and spectra.get(r.roi) is not None]
        if not specs:
            return float("nan")
        grid = specs[0][0]
        total = np.zeros_like(grid)
        for f, p in specs:
            total += np.interp(grid, f, p / p.sum())
        return float(grid[np.argmax(total)] * 60.0)
    raise ValueError(f"unknown roi_combination {mode!r}; choose from {ROI_COMBINATIONS}")


@dataclass(frozen=True)
class RoiHr:
    roi: str
    bpm: float  # NaN when unusable
    snr_db: float
    filled_frac: float
    usable: bool
    reason: str | None
    snr_fund_db: float = float("nan")  # fundamental-only SNR (D30)
    peak_dominance_db: float = float("nan")


@dataclass(frozen=True)
class HrUpdate:
    output_timestamp_s: float
    results: dict[str, VitalResult]  # per method
    per_roi: dict[str, tuple[RoiHr, ...]] = field(default_factory=dict)  # per method
    buffer_state: str = ""
    dropped_frames: int = 0
    effective_fps: float = float("nan")
    quality: dict[str, dict[str, float]] = field(default_factory=dict)  # per method, D30 features
    quality_failures: dict[str, tuple[str, ...]] = field(default_factory=dict)  # per method


class HrEstimator:
    def __init__(self, methods: Sequence[str] = ("green", "pos", "chrom"),
                 band_hz: tuple[float, float] = HR_BAND_HZ,
                 output_range_bpm: tuple[float, float] = (40.0, 180.0),
                 max_gap_s: float = 0.5, max_fill_frac: float = 0.1,
                 pos_window_s: float = 1.6, detrend: str = "none", detrend_cutoff_hz: float = 0.5,
                 spectral_method: str = "periodogram", welch_segment_s: float = 5.0,
                 welch_overlap: float = 0.5, bandpass_order: int = 2, roi_combination: str = "median",
                 quality: Mapping | None = None, config_version: str = "unversioned"):
        unknown = set(methods) - set(METHODS)
        if unknown:
            raise ValueError(f"unknown methods {sorted(unknown)}")
        self.methods = tuple(methods)
        self.band = (float(band_hz[0]), float(band_hz[1]))
        self.output_range = (float(output_range_bpm[0]), float(output_range_bpm[1]))
        self.max_gap_s, self.max_fill_frac = float(max_gap_s), float(max_fill_frac)
        self.method_kwargs = {"pos": {"window_s": float(pos_window_s)}}
        if detrend not in DETRENDS or spectral_method not in SPECTRAL_METHODS:
            raise ValueError(f"detrend must be one of {DETRENDS}, spectral_method one of {SPECTRAL_METHODS}")
        self.detrend, self.detrend_cutoff_hz = detrend, float(detrend_cutoff_hz)
        if int(bandpass_order) != bandpass_order or not 1 <= bandpass_order <= 8:
            raise ValueError(f"bandpass_order must be an integer in 1..8, got {bandpass_order}")
        self.bandpass_order = int(bandpass_order)
        if roi_combination not in ROI_COMBINATIONS:
            raise ValueError(f"roi_combination must be one of {ROI_COMBINATIONS}, got {roi_combination!r}")
        self.roi_combination = roi_combination
        self.gate = QualityGate(quality)
        self.spectral_method = spectral_method
        self.welch_segment_s, self.welch_overlap = float(welch_segment_s), float(welch_overlap)
        self.config_version = config_version

    @classmethod
    def from_config(cls, cfg: Mapping) -> HrEstimator:
        hr, rp, buf = cfg.get("hr", {}), cfg.get("rppg", {}), cfg.get("buffer", {})
        return cls(methods=rp.get("methods", ("green", "pos", "chrom")),
                   band_hz=tuple(hr.get("band_hz", HR_BAND_HZ)),
                   output_range_bpm=tuple(hr.get("output_range_bpm", (40, 180))),
                   max_gap_s=buf.get("max_gap_s", 0.5), max_fill_frac=buf.get("max_fill_frac", 0.1),
                   pos_window_s=rp.get("pos_window_s", 1.6),
                   detrend=rp.get("detrend", "none"), detrend_cutoff_hz=rp.get("detrend_cutoff_hz", 0.5),
                   bandpass_order=rp.get("bandpass_order", 2),
                   roi_combination=hr.get("roi_combination", "median"),
                   quality=cfg.get("quality") or {},
                   spectral_method=hr.get("spectral_method", "periodogram"),
                   welch_segment_s=hr.get("welch_segment_s", 5.0), welch_overlap=hr.get("welch_overlap", 0.5),
                   config_version=str(cfg.get("config_version", "unversioned")))

    def _invalid(self, t: float, validity: Validity, start: float, end: float) -> dict[str, VitalResult]:
        return {m: VitalResult(VitalParameter.HR, None, None, start, end, t, validity, m, self.config_version)
                for m in self.methods}

    def estimate(self, bw: BufferWindow, output_timestamp_s: float, face: str = "tracking") -> HrUpdate:
        """``face``: "tracking", "no_face" (never locked) or "target_lost" (from the target state)."""
        t = float(output_timestamp_s)
        win = bw.window
        start = end = t
        if win is not None:
            start, end = float(win.timestamps_s[0]), float(win.timestamps_s[-1])
        common = {"buffer_state": bw.state.value, "dropped_frames": bw.dropped_frames,
                  "effective_fps": bw.effective_fps}
        if face != "tracking" or win is None:
            validity = {"no_face": Validity.NO_FACE, "target_lost": Validity.TARGET_LOST}.get(face, Validity.WARMING_UP)
            return HrUpdate(t, self._invalid(t, validity, start, end), **common)
        if bw.state is BufferState.UNSUPPORTED_SAMPLING:
            return HrUpdate(t, self._invalid(t, Validity.UNSUPPORTED_SAMPLING, start, end), **common)
        if bw.state is not BufferState.READY:
            return HrUpdate(t, self._invalid(t, Validity.WARMING_UP, start, end), **common)

        results, per_roi, combined_by = {}, {}, {}
        for m in self.methods:
            rows, spectra = [], {}
            for k, roi in enumerate(win.roi_ids):
                if not bw.roi_ready[k]:
                    rows.append(RoiHr(roi.value, float("nan"), float("nan"), float("nan"), False, "roi_not_ready"))
                    continue
                wave = extract_waveform(win, m, roi, band=self.band, max_gap_s=self.max_gap_s,
                                        max_fill_frac=self.max_fill_frac, detrend=self.detrend,
                                        detrend_cutoff_hz=self.detrend_cutoff_hz, bandpass_order=self.bandpass_order,
                                        **self.method_kwargs.get(m, {}))
                if not wave.valid.all() or wave.metadata.get("flat"):
                    reason = "flat" if wave.metadata.get("flat") else wave.metadata.get("reason", "invalid")
                    rows.append(RoiHr(roi.value, float("nan"), float("nan"),
                                      float(wave.metadata.get("filled_frac", np.nan)), False, reason))
                    continue
                fs = wave.metadata["fs_hz"]
                f = estimate_frequency(wave.values, fs, self.spectral_method, self.band,
                                       self.welch_segment_s, self.welch_overlap)
                snr = spectral_snr_db(wave.values, fs, f, self.band)
                snr_f = spectral_snr_db(wave.values, fs, f, self.band, harmonic=False)
                dom = peak_dominance_db(wave.values, fs, f, self.band)
                if self.roi_combination == "spectrum_mean":
                    spectra[roi.value] = band_spectrum(wave.values, fs, self.band)
                ok = bool(np.isfinite(f))
                rows.append(RoiHr(roi.value, f * 60.0 if ok else float("nan"), snr,
                                  float(wave.metadata["filled_frac"]), ok, None if ok else "no_peak", snr_f, dom))
            per_roi[m] = tuple(rows)
            combined = combine_rois(rows, self.roi_combination, spectra)
            combined_by[m] = combined
            if not np.isfinite(combined):
                validity, value = Validity.INSUFFICIENT_SAMPLES, None
            else:
                value = combined
                validity = Validity.OK if self.output_range[0] <= value <= self.output_range[1] else Validity.OUT_OF_RANGE
                if validity is not Validity.OK:
                    value = None
            results[m] = VitalResult(VitalParameter.HR, value, win.target_id, start, end, t, validity, m,
                                     self.config_version)
        quality, failures = {}, {}
        diff = abs(combined_by.get("chrom", np.nan) - combined_by.get("pos", np.nan))
        for m in self.methods:
            quality[m] = _features(per_roi[m], win, diff)
            failures[m] = tuple(self.gate.failures(m, quality[m]))
            r = results[m]
            if r.validity is Validity.OK and failures[m]:
                results[m] = VitalResult(VitalParameter.HR, None, r.target_id, start, end, t, Validity.LOW_QUALITY,
                                         m, self.config_version)
        return HrUpdate(t, results, per_roi, quality=quality, quality_failures=failures, **common)


def _features(rows: Sequence[RoiHr], win, method_diff: float) -> dict[str, float]:
    use = [r for r in rows if r.usable]
    bpm = [r.bpm for r in use]

    def med(v):
        v = np.array(v, float)
        return float(np.nanmedian(v)) if np.isfinite(v).any() else float("nan")

    vis = float("nan")
    if win.visibility is not None and use:
        k = {roi.value: i for i, roi in enumerate(win.roi_ids)}
        per = np.array([np.nanmean(win.visibility[:, k[r.roi]]) for r in use], float)
        vis = float(np.nanmin(per)) if np.isfinite(per).any() else float("nan")
    motion = float("nan")
    if win.motion_px is not None and np.isfinite(win.motion_px).any():
        motion = float(np.nanmax(win.motion_px))
    return {"snr_fund_db": med([r.snr_fund_db for r in use]),
            "peak_dominance_db": med([r.peak_dominance_db for r in use]),
            "roi_spread_bpm": float(max(bpm) - min(bpm)) if len(bpm) >= 2 else float("nan"),
            "method_diff_bpm": float(method_diff),
            "motion_px": motion,
            "filled_frac": float(max(r.filled_frac for r in use)) if use else float("nan"),
            "visibility": vis,
            "n_rois": float(len(use))}
