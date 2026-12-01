"""Bounded ring buffer of the designated target's ``RoiObservation`` records (D22).

One buffer, for the designated target only. Storage is allocated once
(``ceil(window_s * max_fps) + 1`` samples), so memory stays constant over any run; the oldest
sample is overwritten when full. Values are stored raw (NaN stays NaN, nothing is filled here).

Full reset (everything cleared, reason recorded):
- ``target_change`` / ``epoch_change``: a new lock may be a different person;
- ``no_target``: ``push(None)`` (SEARCHING / LOST);
- ``gap``: no observation for more than ``max_gap_s``;
- ``time_backwards``: timestamp not strictly increasing (stream restart).

Per-ROI restart: when one ROI's hole between two valid samples exceeds ``max_gap_s``, that
ROI restarts at the new valid sample; its older samples are marked invalid in the windows,
while the other ROIs keep their history. Shorter holes stay NaN here; the rPPG input step may
fill them (``facevitals.signal.gaps``).

``max_gap_s`` and ``window_s`` are provisional starting values, to be chosen by HR error.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum

import numpy as np

from facevitals.contracts import ROI_ORDER, ContractError, RoiId, RoiObservation, SignalWindow

__all__ = ["BufferState", "BufferWindow", "SignalBuffer"]

FPS_TOL = 0.02  # measured rates within 2 % of the limits count as supported


class BufferState(str, Enum):
    EMPTY = "empty"
    WARMING_UP = "warming_up"  # less than one window collected since the last reset
    READY = "ready"
    UNSUPPORTED_SAMPLING = "unsupported_sampling"  # effective fps < min_fps or > max_fps


@dataclass(frozen=True)
class BufferWindow:
    """A window plus what the buffer knows about it."""

    state: BufferState
    window: SignalWindow | None  # None when the buffer is empty
    roi_ready: np.ndarray  # K bool: ROI has an unbroken (no restart) span of one window, valid now
    roi_span_s: np.ndarray  # K: time since the ROI's last (re)start, 0 if currently broken
    effective_fps: float
    dropped_frames: int  # intervals > drop_factor x median interval inside the window
    last_reset: str | None
    resets: int


class SignalBuffer:
    def __init__(self, roi_ids: Sequence[str | RoiId] = ROI_ORDER, window_s: float = 20.0,
                 max_gap_s: float = 0.5, max_fps: float = 60.0, min_fps: float = 6.0,
                 drop_factor: float = 1.5):
        if not (window_s > 0 and max_gap_s > 0 and max_fps > min_fps > 0 and drop_factor > 1):
            raise ValueError("bad buffer parameters")
        self.roi_ids = tuple(RoiId(r) for r in roi_ids)
        self.window_s, self.max_gap_s = float(window_s), float(max_gap_s)
        self.max_fps, self.min_fps, self.drop_factor = float(max_fps), float(min_fps), float(drop_factor)
        # 2 % headroom: a nominal 60 fps stream measures 60.0x fps (FPS_TOL)
        k, c = len(self.roi_ids), math.ceil(window_s * max_fps * (1 + FPS_TOL)) + 1
        self.capacity = c
        self._t = np.zeros(c)
        self._seq = np.zeros(c, np.int64)
        self._mean = np.zeros((c, k, 3))
        self._std = np.zeros((c, k, 3))
        self._vis = np.zeros((c, k))
        self._valid = np.zeros((c, k), bool)
        self._motion = np.zeros(c)
        self.resets = 0
        self.last_reset: str | None = None
        self._clear()

    @classmethod
    def from_config(cls, cfg: Mapping, roi_ids: Sequence[str | RoiId] = ROI_ORDER) -> SignalBuffer:
        keys = {"observation_window_s": "window_s", "max_gap_s": "max_gap_s", "max_fps": "max_fps",
                "min_fps": "min_fps", "drop_factor": "drop_factor"}
        return cls(roi_ids, **{v: cfg[k] for k, v in keys.items() if k in cfg})

    # ------------------------------------------------------------------ state
    def _clear(self) -> None:
        k = len(self.roi_ids)
        self._head = 0  # next write position
        self._size = 0
        self._identity: tuple[int, int] | None = None
        self._roi_start = np.full(k, np.nan)  # timestamp of each ROI's current unbroken run
        self._last_valid = np.full(k, np.nan)

    def reset(self, reason: str) -> None:
        if self._size:
            self.resets += 1
            self.last_reset = reason
        self._clear()

    def __len__(self) -> int:
        return self._size

    @property
    def last_timestamp_s(self) -> float | None:
        return float(self._t[(self._head - 1) % self.capacity]) if self._size else None

    # ------------------------------------------------------------------ input
    def push(self, obs: RoiObservation | None, epoch: int = 0) -> str | None:
        """Add one observation. Returns the reset reason if this push caused a reset."""
        if obs is None:
            reason = "no_target" if self._size else None
            self.reset("no_target")
            return reason
        if obs.roi_ids != self.roi_ids:
            raise ContractError(f"ROI layout {obs.roi_ids} != buffer layout {self.roi_ids}")
        reason = None
        if self._size:
            last = self.last_timestamp_s
            if (obs.target_id, epoch) != self._identity:
                reason = "target_change" if obs.target_id != self._identity[0] else "epoch_change"
            elif obs.timestamp_s <= last:
                reason = "time_backwards"
            elif obs.timestamp_s - last > self.max_gap_s:
                reason = "gap"
            if reason:
                self.reset(reason)
        self._identity = (obs.target_id, epoch)

        i, t = self._head, obs.timestamp_s
        self._t[i], self._seq[i] = t, obs.sequence_id
        self._mean[i], self._std[i] = obs.mean_rgb, obs.spatial_std_rgb
        self._vis[i], self._valid[i] = obs.visibility, obs.valid
        self._motion[i] = np.nan if obs.motion_px is None else obs.motion_px
        self._head = (i + 1) % self.capacity
        self._size = min(self._size + 1, self.capacity)

        v = obs.valid
        hole = t - self._last_valid  # NaN when the ROI was never valid since the reset
        restart = v & ~(hole <= self.max_gap_s)
        self._roi_start[restart] = t
        self._last_valid[v] = t
        return reason

    # ------------------------------------------------------------------ output
    def _order(self, n: int) -> np.ndarray:
        return (self._head - n + np.arange(n)) % self.capacity

    def window(self, window_s: float | None = None) -> BufferWindow:
        """The last ``window_s`` seconds (default: the buffer's window) and the buffer state."""
        window_s = self.window_s if window_s is None else float(window_s)
        if window_s > self.window_s + 1e-9:
            raise ValueError(f"window {window_s} s exceeds the buffer length {self.window_s} s")
        k = len(self.roi_ids)
        if not self._size:
            return BufferWindow(BufferState.EMPTY, None, np.zeros(k, bool), np.zeros(k), float("nan"), 0,
                                self.last_reset, self.resets)
        idx = self._order(self._size)
        t_all = self._t[idx]
        t_last = t_all[-1]
        keep = t_all > t_last - window_s + 1e-6  # (t_last - window_s, t_last]
        idx, t = idx[keep], t_all[keep]

        dt = np.diff(t)
        med = float(np.median(dt)) if dt.size else float("nan")
        fps = 1.0 / med if dt.size else float("nan")
        dropped = int(np.sum(dt > self.drop_factor * med)) if dt.size else 0

        valid = self._valid[idx].copy()
        valid &= t[:, None] >= self._roi_start[None, :]  # samples before an ROI restart are cut off
        mean = self._mean[idx].copy()
        mean[~valid] = np.nan

        broken = ~(t_last - self._last_valid <= self.max_gap_s)
        roi_span = np.where(broken, 0.0, t_last - np.nan_to_num(self._roi_start, nan=t_last))
        # one window of samples spans window_s minus one interval
        need = window_s - (med if np.isfinite(med) else 0.0) - 1e-6
        span_all = float(t_last - t_all[0])

        if dt.size and not (self.min_fps * (1 - FPS_TOL) <= fps <= self.max_fps * (1 + FPS_TOL)):
            state = BufferState.UNSUPPORTED_SAMPLING
        elif span_all >= need and dt.size:
            state = BufferState.READY
        else:
            state = BufferState.WARMING_UP
        roi_ready = (roi_span >= need) & (state == BufferState.READY)

        win = SignalWindow(self._identity[0], self.roi_ids, t, mean, valid,
                           spatial_std_rgb=self._std[idx], visibility=self._vis[idx],
                           motion_px=self._motion[idx])
        return BufferWindow(state, win, roi_ready, roi_span, fps, dropped, self.last_reset, self.resets)
