"""Window -> HR per method (first baseline, D23).

For each method and each ROI the buffer reports ready: ``extract_waveform`` (short holes
bridged as configured) -> periodogram peak in the HR band -> bpm, plus a spectral SNR (a quality
feature only; no threshold is applied until thresholds are fitted on development data).
The method's HR is the **median of the usable ROIs' HRs** (first-run choice; the ROI
combination comparison reuses the per-ROI values kept in ``RoiHr``).

Validity (``VitalResult``, only OK carries a value):
- ``NO_FACE``: no target locked yet; ``TARGET_LOST``: the target was lost;
- ``UNSUPPORTED_SAMPLING``: buffer fps outside the supported range;
- ``WARMING_UP``: less than one window since the last reset;
- ``INSUFFICIENT_SAMPLES``: window ready but no ROI usable;
- ``OUT_OF_RANGE``: combined HR outside ``output_range_bpm``.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field

import numpy as np

from facevitals.buffer import BufferState, BufferWindow
from facevitals.contracts import Validity, VitalParameter, VitalResult
from facevitals.rppg.classical import METHODS, extract_waveform
from facevitals.signal.filters import HR_BAND_HZ
from facevitals.signal.spectrum import dominant_frequency, spectral_snr_db

__all__ = ["HrEstimator", "HrUpdate", "RoiHr"]


@dataclass(frozen=True)
class RoiHr:
    roi: str
    bpm: float  # NaN when unusable
    snr_db: float
    filled_frac: float
    usable: bool
    reason: str | None


@dataclass(frozen=True)
class HrUpdate:
    output_timestamp_s: float
    results: dict[str, VitalResult]  # per method
    per_roi: dict[str, tuple[RoiHr, ...]] = field(default_factory=dict)  # per method
    buffer_state: str = ""
    dropped_frames: int = 0
    effective_fps: float = float("nan")


class HrEstimator:
    def __init__(self, methods: Sequence[str] = ("green", "pos", "chrom"),
                 band_hz: tuple[float, float] = HR_BAND_HZ,
                 output_range_bpm: tuple[float, float] = (40.0, 180.0),
                 max_gap_s: float = 0.5, max_fill_frac: float = 0.1,
                 pos_window_s: float = 1.6, config_version: str = "unversioned"):
        unknown = set(methods) - set(METHODS)
        if unknown:
            raise ValueError(f"unknown methods {sorted(unknown)}")
        self.methods = tuple(methods)
        self.band = (float(band_hz[0]), float(band_hz[1]))
        self.output_range = (float(output_range_bpm[0]), float(output_range_bpm[1]))
        self.max_gap_s, self.max_fill_frac = float(max_gap_s), float(max_fill_frac)
        self.method_kwargs = {"pos": {"window_s": float(pos_window_s)}}
        self.config_version = config_version

    @classmethod
    def from_config(cls, cfg: Mapping) -> HrEstimator:
        hr, rp, buf = cfg.get("hr", {}), cfg.get("rppg", {}), cfg.get("buffer", {})
        return cls(methods=rp.get("methods", ("green", "pos", "chrom")),
                   band_hz=tuple(hr.get("band_hz", HR_BAND_HZ)),
                   output_range_bpm=tuple(hr.get("output_range_bpm", (40, 180))),
                   max_gap_s=buf.get("max_gap_s", 0.5), max_fill_frac=buf.get("max_fill_frac", 0.1),
                   pos_window_s=rp.get("pos_window_s", 1.6),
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

        results, per_roi = {}, {}
        for m in self.methods:
            rows = []
            for k, roi in enumerate(win.roi_ids):
                if not bw.roi_ready[k]:
                    rows.append(RoiHr(roi.value, float("nan"), float("nan"), float("nan"), False, "roi_not_ready"))
                    continue
                wave = extract_waveform(win, m, roi, band=self.band, max_gap_s=self.max_gap_s,
                                        max_fill_frac=self.max_fill_frac, **self.method_kwargs.get(m, {}))
                if not wave.valid.all() or wave.metadata.get("flat"):
                    reason = "flat" if wave.metadata.get("flat") else wave.metadata.get("reason", "invalid")
                    rows.append(RoiHr(roi.value, float("nan"), float("nan"),
                                      float(wave.metadata.get("filled_frac", np.nan)), False, reason))
                    continue
                fs = wave.metadata["fs_hz"]
                f = dominant_frequency(wave.values, fs, self.band)
                snr = spectral_snr_db(wave.values, fs, f, self.band)
                ok = bool(np.isfinite(f))
                rows.append(RoiHr(roi.value, f * 60.0 if ok else float("nan"), snr,
                                  float(wave.metadata["filled_frac"]), ok, None if ok else "no_peak"))
            per_roi[m] = tuple(rows)
            bpm = [r.bpm for r in rows if r.usable]
            if not bpm:
                validity, value = Validity.INSUFFICIENT_SAMPLES, None
            else:
                value = float(np.median(bpm))
                validity = Validity.OK if self.output_range[0] <= value <= self.output_range[1] else Validity.OUT_OF_RANGE
                if validity is not Validity.OK:
                    value = None
            results[m] = VitalResult(VitalParameter.HR, value, win.target_id, start, end, t, validity, m,
                                     self.config_version)
        return HrUpdate(t, results, per_roi, **common)
