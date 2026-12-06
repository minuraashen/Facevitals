"""Normalised-LMS adaptive noise canceller with a tap-delay line over reference channels.

    u(t) = [r(t), r(t-1), ..., r(t-order+1)] flattened   (order*n_ref taps)
    e(t) = p(t) - w(t)^T u(t)                            (cleaned output)
    w(t+1) = w(t) + eta * e(t) * u(t) / (||u(t)||^2 + eps)

Adaptation is gated: it happens only if gate > 0 and the instantaneous reference energy
||r(t)||^2 >= gate_threshold * (running mean of ||r||^2); this freezes the filter when the references
are quiet so it cannot learn spurious correlation with the pulse. Causal, one sample at a time.
The references MUST NOT contain cardiac content (motion derivatives, background/illumination);
``reference_pulse_leakage`` quantifies that.
"""
from __future__ import annotations

import numpy as np
from scipy import signal


class NLMS:
    def __init__(self, order: int, n_ref: int, eta: float = 0.05, eps: float = 1e-6,
                 gate_threshold: float = 0.0, level_rate: float = 0.01):
        self.order, self.n_ref = int(order), int(n_ref)
        self.eta, self.eps = float(eta), float(eps)
        self.gate_threshold, self.level_rate = float(gate_threshold), float(level_rate)
        self.reset()

    def reset(self) -> None:
        self.w = np.zeros(self.order * self.n_ref)
        self._buf = np.zeros((self.order, self.n_ref))
        self._level: float | None = None

    def step(self, p: float, u_vec: np.ndarray, gate: float = 1.0) -> float:
        """p: primary sample; u_vec [n_ref]: newest reference sample; gate: external gate (>0 adapts,
        value in (0,1] scales eta). Returns the cleaned sample e(t)."""
        u_vec = np.asarray(u_vec, dtype=np.float64)
        self._buf[1:] = self._buf[:-1]
        self._buf[0] = u_vec
        u = self._buf.ravel()
        e = float(p - self.w @ u)
        en = float(u_vec @ u_vec)
        if self._level is None:
            self._level = en
        adapt = gate > 0.0 and en >= self.gate_threshold * self._level
        self._level += self.level_rate * (en - self._level)
        if adapt:
            self.w += (self.eta * min(float(gate), 1.0) * e / (float(u @ u) + self.eps)) * u
        return e


def nlms_cancel(p: np.ndarray, refs: np.ndarray, order: int = 3, eta: float = 0.05, eps: float = 1e-6,
                gate_threshold: float = 0.0, gate: np.ndarray | None = None) -> np.ndarray:
    """p [T], refs [T,R] -> cleaned e [T] (causal). gate: optional per-sample external gate [T]."""
    p = np.asarray(p, dtype=np.float64)
    refs = np.asarray(refs, dtype=np.float64)
    if refs.ndim == 1:
        refs = refs[:, None]
    f = NLMS(order, refs.shape[1], eta, eps, gate_threshold)
    out = np.empty(len(p))
    for i in range(len(p)):
        out[i] = f.step(p[i], refs[i], 1.0 if gate is None else gate[i])
    return out


def reference_pulse_leakage(refs: np.ndarray, fs: float, band: tuple[float, float] = (0.7, 3.0),
                            pulse: np.ndarray | None = None, nperseg: int | None = None) -> dict:
    """Check that reference channels carry no cardiac content.

    Per channel (Welch PSD): ``in_out_ratio`` = mean PSD in `band` / mean PSD out of band (0.1 Hz to
    Nyquist excluding the band), and ``peak_to_median`` = max in-band PSD / median in-band PSD
    (a narrow cardiac line gives a large value, broadband motion ~ 3-5). If a pulse trace
    (e.g. a candidate BVP) is given, ``coherence`` = max magnitude-squared coherence with it in band.
    Returns dict with arrays per channel and scalar maxima ``max_in_out_ratio``,
    ``max_peak_to_median``, ``max_coherence`` (nan if no pulse). Values of in_out_ratio near or below 1
    and no narrow line mean the reference is not leaking the pulse.
    """
    refs = np.asarray(refs, dtype=np.float64)
    if refs.ndim == 1:
        refs = refs[:, None]
    nps = nperseg or min(len(refs), int(8 * fs))
    f, pxx = signal.welch(refs - refs.mean(0), fs=fs, nperseg=nps, axis=0)
    inb = (f >= band[0]) & (f <= band[1])
    outb = (f >= 0.1) & ~inb
    io = pxx[inb].mean(0) / (pxx[outb].mean(0) + 1e-30)
    ptm = pxx[inb].max(0) / (np.median(pxx[inb], axis=0) + 1e-30)
    coh = np.full(refs.shape[1], np.nan)
    if pulse is not None:
        for c in range(refs.shape[1]):
            fc, cxy = signal.coherence(refs[:, c], pulse, fs=fs, nperseg=nps)
            coh[c] = cxy[(fc >= band[0]) & (fc <= band[1])].max()
    return {"in_out_ratio": io, "peak_to_median": ptm, "coherence": coh,
            "max_in_out_ratio": float(io.max()), "max_peak_to_median": float(ptm.max()),
            "max_coherence": float(np.nanmax(coh)) if pulse is not None else float("nan")}
