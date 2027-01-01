"""F1+ (D96): F1-CHROM plus two ideas from HR v3, POS and tracking. Fixed signal processing, nothing fitted.

Everything up to the pulse signal is F1 unchanged: full-face region, 10 s window every 1 s, own CHROM,
smoothness-priors detrend, 0.7-3.0 Hz. Then, per window, CHROM and POS spectra are blended (weighted geometric
mean, 0.7 / 0.3); a Viterbi track follows the blended spectra over time; the clip HR is the median of the track.
A window without a valid F1 signal is skipped, and the track starts again after it (no bridging of lost faces).

v1.1 (D97, tested and not adopted) adds a movement check, used when movement measurements are given (``movement.py``). Per window:
little movement -> nothing changes (same as v1.0); clear movement -> the part of both pulse signals that matches
the head and background movement is removed; too much movement -> the window is skipped. If fewer than half of the
windows are left, there is no result.

Step 1 is in ``step1.py`` (not kept). Whether the result is safe to show is decided by ``checker.py`` (D112).

Chosen on 20 MCD-rPPG people; on 50 new ones it was better than F1-CHROM (D106). The method of the app (D107) until
the patch network took its place (D115); the app still uses it for the small live values.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np

from facevitals.buffer import BufferState, BufferWindow, SignalBuffer
from facevitals.contracts import RoiId
from facevitals.methods.f1_plus.movement import movement_columns, movement_index
from facevitals.rppg.classical import extract_waveform
from facevitals.rppg.classical.artefact import regress_out
from facevitals.runtime.pipeline import FrameRecord, SignalStage, apply_overrides, load_config
from facevitals.signal.tracking import viterbi, window_spectrum

__all__ = ["CONFIG_VERSION", "F1Plus", "F1PlusResult", "blend", "estimate_f1_plus", "f1_config", "follow"]

CONFIG_VERSION = "f1-plus-1.0"  # the candidate; passing movement measurements gives the 1.1 experiment
WEIGHTS = {"chrom": 0.7, "pos": 0.3}
FLOOR = 1e-3            # spread over the grid, so one empty bin cannot veto a peak
GRID = np.arange(42.0, 180.0 + 1e-9, 0.5)
TRACK_SIGMA_BPM, TRACK_JUMP = 3.0, 1e-3
CLEAR, TOO_MUCH = 0.01, 0.10  # movement index limits (eye distances), set without heart-rate labels (D97)
MIN_KEPT = 0.5  # share of windows that must survive the movement check


@dataclass(frozen=True)
class F1PlusResult:
    hr: float | None    # bpm; None = no result
    t: np.ndarray       # time of each valid 1 s update
    track: np.ndarray   # tracked HR at those times (bpm)
    reason: str = ""    # why there is no result: "no_signal" or "too_much_movement"
    cleaned: int = 0    # windows with clear movement, cleaned
    skipped: int = 0    # windows with too much movement


def f1_config() -> dict:
    """The frozen F1 settings: the Round 1 classical configuration on the full-face region."""
    return apply_overrides(load_config(), ["roi.ids=['full_skin']"])


def blend(spectra: dict[str, np.ndarray], weights: dict[str, float] = WEIGHTS) -> np.ndarray:
    """Weighted geometric mean of unit-sum spectra: a peak needs support from both methods."""
    g = sum(w * np.log(spectra[m] + FLOOR / GRID.size) for m, w in weights.items())
    p = np.exp(g - g.max())
    return p / p.sum()


def follow(t: np.ndarray, spec: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Tracked HR (bpm) at each update time; the track starts again after a missing update."""
    runs = np.split(np.arange(t.size), np.flatnonzero(np.diff(t) > 1.5 * dt) + 1)
    return np.concatenate([viterbi(GRID, np.log(spec[r] + 1e-12), TRACK_SIGMA_BPM, TRACK_JUMP) for r in runs])


class _Spectra:
    """Takes the place of the HR estimator in F1's ``SignalStage``: returns (time, blended spectrum) or None."""

    def __init__(self, cfg: dict, move: tuple[np.ndarray, np.ndarray] | None = None):
        self.move, self.cleaned, self.skipped = move, 0, 0
        self.wave: tuple[np.ndarray, np.ndarray] | None = None  # latest CHROM pulse signal (time, value), for display
        self.pair: np.ndarray | None = None  # latest CHROM and POS spectrum, before blending
        rp, buf = cfg["rppg"], cfg["buffer"]
        self.kw = {"band": tuple(cfg["hr"]["band_hz"]), "max_gap_s": buf["max_gap_s"],
                   "max_fill_frac": buf["max_fill_frac"], "detrend": rp["detrend"],
                   "detrend_cutoff_hz": rp["detrend_cutoff_hz"], "bandpass_order": rp["bandpass_order"]}
        self.extra = {"pos": {"window_s": rp["pos_window_s"]}, "chrom": {}}

    def estimate(self, bw: BufferWindow, t: float, face: str = "tracking") -> tuple[float, np.ndarray] | None:
        if face != "tracking" or bw.window is None or bw.state is not BufferState.READY or not bw.roi_ready[0]:
            return None
        waves = {m: extract_waveform(bw.window, m, RoiId.FULL_SKIN, **self.kw, **self.extra[m]) for m in WEIGHTS}
        if any(not w.valid.all() or w.metadata.get("flat") for w in waves.values()):
            return None
        fs, grid = waves["chrom"].metadata["fs_hz"], waves["chrom"].timestamps_s
        x = {m: w.values for m, w in waves.items()}
        if self.move is not None:
            ref = self._reference(grid)
            level = movement_index(ref, fs)
            if not level <= TOO_MUCH:  # also when the head could not be measured
                self.skipped += 1
                return None
            if level > CLEAR:
                self.cleaned += 1
                cols = movement_columns(ref, fs)
                x = {m: regress_out(v, cols) for m, v in x.items()}
        self.wave = grid, x["chrom"]
        s = {m: window_spectrum(v, fs, GRID) for m, v in x.items()}
        self.pair = np.stack([s["chrom"], s["pos"]])
        return float(t), blend(s)

    def _reference(self, grid: np.ndarray) -> np.ndarray:
        """Movement measurements of this window on the pulse's time grid; a column that is mostly missing stays NaN."""
        t, f = self.move
        k = slice(np.searchsorted(t, grid[0] - 1e-6), np.searchsorted(t, grid[-1] + 1e-6, side="right"))
        out = np.full((grid.size, f.shape[1]), np.nan)
        for j in range(f.shape[1]):
            ok = np.isfinite(f[k, j])
            if ok.size and ok.mean() >= 0.9:
                out[:, j] = np.interp(grid, t[k][ok], f[k, j][ok])
        return out


class F1Plus:
    """F1+ one frame record at a time; ``result`` may be asked at any moment and uses everything so far.

    ``move``: (times, movement rows) -> v1.1.
    """

    def __init__(self, cfg: dict | None = None, *, move: tuple[np.ndarray, np.ndarray] | None = None):
        cfg = cfg or f1_config()
        self.dt = float(cfg["hr"]["update_interval_s"])
        self.spectra = _Spectra(cfg, move)
        self.stage = SignalStage(SignalBuffer.from_config(cfg["buffer"], cfg["roi"]["ids"]), self.spectra, self.dt)
        self.updates: list[tuple[float, np.ndarray]] = []
        self.pairs: list[np.ndarray] = []  # CHROM and POS spectrum of each update, for the checker

    def push(self, record: FrameRecord) -> bool:
        """Add one frame; True when a new 1 s window was added."""
        u = self.stage.push(record)
        if u is not None:
            self.updates.append(u)
            self.pairs.append(self.spectra.pair)
        return u is not None

    def adjust(self, spec: np.ndarray) -> np.ndarray:
        """Change the window spectra (rows) before tracking; v1.0 leaves them as they are."""
        return spec

    def result(self) -> F1PlusResult:
        up, skipped = self.updates, self.spectra.skipped
        counts = {"cleaned": self.spectra.cleaned, "skipped": skipped}
        if not up or len(up) < MIN_KEPT * (len(up) + skipped):
            why = "too_much_movement" if skipped else "no_signal"
            return F1PlusResult(None, np.zeros(0), np.zeros(0), why, **counts)
        t, spec = np.array([u[0] for u in up]), np.array([u[1] for u in up])
        track = follow(t, self.adjust(spec), self.dt)
        return F1PlusResult(float(np.median(track)), t, track, "", **counts)


def estimate_f1_plus(records: Iterable[FrameRecord], cfg: dict | None = None, move: np.ndarray | None = None) -> F1PlusResult:
    """HR of one recording from its ``full_skin`` frame records; ``move``: movement, one row per record -> v1.1."""
    records = list(records)
    if move is not None and len(move) != len(records):
        raise ValueError("move needs one row per frame record")
    f = F1Plus(cfg, move=None if move is None else (np.array([r.timestamp_s for r in records]), np.asarray(move, float)))
    for r in records:
        f.push(r)
    return f.result()
