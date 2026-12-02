"""Heart rate from a pulse waveform, with the reasons it may refuse.

The estimate is the dominant spectral peak inside the physiological band. Two
details decide whether it is usable.

**Bin spacing is set by window length, not sampling rate.** A 20 s window gives
1/20 Hz = 3 bpm between bins; a 10 s window gives 6 bpm. Taking the largest bin
therefore cannot be accurate to 1 bpm however fast the camera runs, which is
why Verkruysse zero-padded. Here the peak is refined by fitting a parabola to
the three bins around it, which recovers the true frequency to well under a bin
for a clean sinusoid and costs nothing.

**A number is withheld unless the spectrum supports one.** Every refusal is a
named ``Validity``, never a quietly returned value: too few samples, a sampling
rate too low for the band, a peak outside the plausible range, or a spectrum
with no concentration at the peak.
"""

from __future__ import annotations

import numpy as np
from scipy import signal as sp

from ..contracts import Validity, VitalParameter, VitalResult, WaveformCandidate

__all__ = ["HeartRateEstimator", "SpectralPeak", "spectral_peak"]

# Below this the band's upper edge exceeds Nyquist and a peak there is aliased.
MIN_RATE_HZ = 6.0


class SpectralPeak:
    """A refined peak and how concentrated the spectrum is around it."""

    __slots__ = ("frequency_hz", "power_fraction", "snr_db")

    def __init__(self, frequency_hz: float, snr_db: float, power_fraction: float):
        self.frequency_hz = frequency_hz
        self.snr_db = snr_db
        self.power_fraction = power_fraction

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (f"SpectralPeak({self.frequency_hz:.4f} Hz, "
                f"{self.snr_db:.2f} dB, {self.power_fraction:.3f})")


def _parabolic(freqs: np.ndarray, power: np.ndarray, index: int) -> float:
    """Sub-bin peak location from the three bins around ``index``.

    A parabola through the log of three points is the standard refinement for a
    windowed sinusoid; on the bin edges there is no refinement to make.
    """
    if index <= 0 or index >= power.size - 1:
        return float(freqs[index])
    a, b, c = (float(np.log(max(power[i], 1e-30))) for i in (index - 1, index, index + 1))
    denominator = a - 2.0 * b + c
    if abs(denominator) < 1e-30:
        return float(freqs[index])
    offset = 0.5 * (a - c) / denominator
    offset = float(np.clip(offset, -0.5, 0.5))
    return float(freqs[index] + offset * (freqs[1] - freqs[0]))


def spectral_peak(
    values: np.ndarray,
    rate: float,
    low_hz: float = 0.7,
    high_hz: float = 3.0,
    harmonic_tolerance: float = 0.1,
) -> SpectralPeak | None:
    """Dominant frequency in the band, refined, with a concentration measure.

    ``snr_db`` follows de Haan & Jeanne (2013, eq. 19): the energy in narrow
    templates around the peak and its first harmonic, against everything else
    in the band. Theirs is centred on a *reference* heart rate, which makes it
    an evaluation metric; centring on the detected peak makes it usable at run
    time, at the cost of being optimistic about a peak that is merely sharp.
    """
    v = np.asarray(values, dtype=np.float64)
    if v.size < 8 or not np.isfinite(rate) or rate <= 0:
        return None
    v = v - v.mean()
    if not np.any(np.abs(v) > 0):
        return None

    # Zero-pad to at least 8x: this does not add information, it interpolates
    # the spectrum so the parabola has well-sampled neighbours.
    nfft = int(2 ** np.ceil(np.log2(max(v.size * 8, 256))))
    freqs, power = sp.periodogram(v, fs=rate, window="hann", nfft=nfft, scaling="spectrum")

    band = (freqs >= low_hz) & (freqs <= high_hz)
    if not band.any():
        return None
    band_power = power[band]
    band_freqs = freqs[band]
    peak_index = int(np.argmax(band_power))
    refined = _parabolic(band_freqs, band_power, peak_index)

    total = float(band_power.sum())
    if total <= 0:
        return None

    # Templates around the fundamental and its first harmonic.
    mask = np.abs(band_freqs - refined) <= harmonic_tolerance
    harmonic = np.abs(band_freqs - 2.0 * refined) <= harmonic_tolerance
    signal_power = float(band_power[mask | harmonic].sum())
    rest = max(total - signal_power, 1e-30)
    snr_db = 10.0 * np.log10(max(signal_power, 1e-30) / rest)
    return SpectralPeak(refined, snr_db, signal_power / total)


class HeartRateEstimator:
    """Turn a waveform into a ``VitalResult``, or into a reason there is none.

    Parameters
    ----------
    min_duration_s:
        Below this the window is reported ``WARMING_UP``. Frequency resolution
        is 1/duration, so a short window cannot separate neighbouring rates
        however clean it is.
    min_snr_db:
        Spectra flatter than this are ``LOW_QUALITY``. ``None`` disables the
        check, which is the honest default until a value has been fitted on
        development data; a threshold picked by eye would be tuned on the test
        set by accident.
    """

    def __init__(
        self,
        low_hz: float = 0.7,
        high_hz: float = 3.0,
        min_bpm: float = 40.0,
        max_bpm: float = 180.0,
        min_duration_s: float = 6.0,
        min_rate_hz: float = MIN_RATE_HZ,
        min_snr_db: float | None = None,
        config_version: str = "r1-classical-0.1",
    ) -> None:
        self.low_hz = float(low_hz)
        self.high_hz = float(high_hz)
        self.min_bpm = float(min_bpm)
        self.max_bpm = float(max_bpm)
        self.min_duration_s = float(min_duration_s)
        self.min_rate_hz = float(min_rate_hz)
        self.min_snr_db = min_snr_db
        self.config_version = config_version

    def _result(self, candidate, validity, value=None, quality=None, start=0.0, end=0.0):
        return VitalResult(
            parameter=VitalParameter.HR,
            value=value,
            target_id=candidate.target_id,
            window_start_s=start,
            window_end_s=end,
            output_timestamp_s=end,
            validity=validity,
            method=candidate.method,
            config_version=self.config_version,
            quality=quality,
        )

    def estimate(self, candidate: WaveformCandidate) -> VitalResult:
        """Heart rate for one waveform, or the reason it cannot be given."""
        t = candidate.timestamps_s
        if t.size < 2:
            return self._result(candidate, Validity.INSUFFICIENT_SAMPLES)

        start, end = float(t[0]), float(t[-1])
        duration = end - start
        rate = float(1.0 / np.median(np.diff(t)))

        if rate < self.min_rate_hz:
            # Nyquist sits below the top of the band, so a peak there is an
            # alias of something faster and reporting it would be a guess.
            return self._result(candidate, Validity.UNSUPPORTED_SAMPLING, start=start, end=end)
        if duration < self.min_duration_s:
            return self._result(candidate, Validity.WARMING_UP, start=start, end=end)

        peak = spectral_peak(candidate.values, rate, self.low_hz, self.high_hz)
        if peak is None:
            return self._result(candidate, Validity.LOW_QUALITY, start=start, end=end)

        bpm = peak.frequency_hz * 60.0
        quality = float(np.clip(peak.power_fraction, 0.0, 1.0))

        if not self.min_bpm <= bpm <= self.max_bpm:
            return self._result(candidate, Validity.OUT_OF_RANGE, quality=quality,
                                start=start, end=end)
        if self.min_snr_db is not None and peak.snr_db < self.min_snr_db:
            return self._result(candidate, Validity.LOW_QUALITY, quality=quality,
                                start=start, end=end)

        return self._result(candidate, Validity.OK, value=bpm, quality=quality,
                            start=start, end=end)
