"""Typed data contracts shared by acquisition, vision, ROI, signal and vitals modules.

Design rules enforced here (see AGENTS.md and docs/PROJECT_PLAN.md section 3):

* Frames are RGB uint8. OpenCV BGR must be converted explicitly via ``Frame.from_bgr``.
* Raw per-ROI RGB means are stored unnormalized and made read-only; method-specific
  transforms must produce new arrays.
* A ``SignalWindow`` holds exactly one target identity; mixing targets raises.
* A ``VitalResult`` carries a value only when its validity is ``OK``.
* Reference/ground-truth signals have no place in these records.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import numpy as np

__all__ = [
    "ROI_ORDER",
    "ContractError",
    "FaceTrack",
    "Frame",
    "RoiId",
    "RoiObservation",
    "SignalWindow",
    "Validity",
    "VitalParameter",
    "VitalResult",
    "WaveformCandidate",
]


class ContractError(ValueError):
    """Raised when a record violates its data contract."""


def _readonly(array: np.ndarray) -> np.ndarray:
    array.flags.writeable = False
    return array


def _finite(value: float, name: str) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ContractError(f"{name} must be finite, got {value!r}")
    return value


class RoiId(str, Enum):
    """Fixed facial ROI identities. Left/right are the *subject's* anatomical sides.

    Note: the AiPEX rppg_biases dataset names cheeks from the viewer's side; adapters must map.
    """

    FOREHEAD = "forehead"
    LEFT_CHEEK = "left_cheek"
    RIGHT_CHEEK = "right_cheek"
    # Experiment 2 (spatial extraction) candidates; not part of ROI_ORDER / the default config.
    GLABELLA = "glabella"
    NASAL_DORSUM = "nasal_dorsum"
    SKIN_POOLED = "skin_pooled"      # derived: pixel-weighted pool of forehead + both cheeks
    PATCH_POOLED = "patch_pooled"    # derived: pixel-weighted pool of all patches
    PATCH_00 = "patch_00"
    PATCH_01 = "patch_01"
    PATCH_02 = "patch_02"
    PATCH_03 = "patch_03"
    PATCH_04 = "patch_04"
    PATCH_05 = "patch_05"
    PATCH_06 = "patch_06"
    PATCH_07 = "patch_07"
    PATCH_08 = "patch_08"
    PATCH_09 = "patch_09"
    PATCH_10 = "patch_10"
    PATCH_11 = "patch_11"
    PATCH_12 = "patch_12"
    PATCH_13 = "patch_13"
    PATCH_14 = "patch_14"
    PATCH_15 = "patch_15"
    PATCH_16 = "patch_16"
    PATCH_17 = "patch_17"
    PATCH_18 = "patch_18"
    PATCH_19 = "patch_19"
    PATCH_20 = "patch_20"
    FULL_SKIN = "full_skin"          # D50 research: face oval minus eyes/brows/lips (MediaPipe 478 mask)


ROI_ORDER: tuple[RoiId, ...] = (RoiId.FOREHEAD, RoiId.LEFT_CHEEK, RoiId.RIGHT_CHEEK)


@dataclass(frozen=True)
class Frame:
    """One captured or decoded video frame.

    ``rgb`` is H x W x 3 uint8 in RGB order. The array is marked read-only (not copied, to
    avoid per-frame allocation at 720p).
    """

    rgb: np.ndarray
    timestamp_s: float
    sequence_id: int
    source_id: str
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.rgb, np.ndarray) or self.rgb.dtype != np.uint8:
            raise ContractError("Frame.rgb must be a uint8 numpy array")
        if self.rgb.ndim != 3 or self.rgb.shape[2] != 3 or 0 in self.rgb.shape[:2]:
            raise ContractError(f"Frame.rgb must be HxWx3 with H,W>0, got {self.rgb.shape}")
        object.__setattr__(self, "timestamp_s", _finite(self.timestamp_s, "timestamp_s"))
        if self.sequence_id < 0:
            raise ContractError("sequence_id must be non-negative")
        _readonly(self.rgb)

    @classmethod
    def from_bgr(
        cls,
        bgr: np.ndarray,
        timestamp_s: float,
        sequence_id: int,
        source_id: str,
        metadata: Mapping[str, Any] | None = None,
    ) -> Frame:
        """Build a frame from an OpenCV-style BGR image (explicit channel reorder)."""
        if not isinstance(bgr, np.ndarray) or bgr.ndim != 3 or bgr.shape[2] != 3:
            raise ContractError("BGR input must be HxWx3")
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        return cls(rgb, timestamp_s, sequence_id, source_id, dict(metadata or {}))

    @property
    def height(self) -> int:
        return int(self.rgb.shape[0])

    @property
    def width(self) -> int:
        return int(self.rgb.shape[1])


@dataclass(frozen=True)
class FaceTrack:
    """A tracked face in original-frame pixel coordinates."""

    track_id: int
    timestamp_s: float
    bbox_xywh: tuple[float, float, float, float]
    confidence: float
    is_designated_target: bool
    landmarks_xy: np.ndarray | None = None  # N x 2, original-frame pixels
    landmark_scheme: str | None = None  # how to read landmarks_xy, e.g. mediapipe_478, dlib_68

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_s", _finite(self.timestamp_s, "timestamp_s"))
        if len(self.bbox_xywh) != 4:
            raise ContractError("bbox_xywh must have 4 values")
        x, y, w, h = (_finite(v, "bbox") for v in self.bbox_xywh)
        if w <= 0 or h <= 0:
            raise ContractError("bbox width and height must be positive")
        object.__setattr__(self, "bbox_xywh", (x, y, w, h))
        if not 0.0 <= self.confidence <= 1.0:
            raise ContractError("confidence must be in [0, 1]")
        if self.landmarks_xy is not None:
            lm = np.array(self.landmarks_xy, dtype=np.float64)
            if lm.ndim != 2 or lm.shape[1] != 2 or not np.all(np.isfinite(lm)):
                raise ContractError("landmarks_xy must be a finite N x 2 array")
            object.__setattr__(self, "landmarks_xy", _readonly(lm))
            if self.landmark_scheme is None:
                raise ContractError("landmark_scheme is required when landmarks_xy is given")


@dataclass(frozen=True)
class RoiObservation:
    """Per-frame spatial statistics for the K fixed ROIs of one target.

    ``mean_rgb`` holds raw channel means on the 0-255 scale (DC level preserved, no
    normalization). ``spatial_std_rgb`` lets us reproduce the organizer SpO2 baseline (B0)
    from the same buffers. Invalid ROIs carry NaN statistics.
    """

    target_id: int
    timestamp_s: float
    sequence_id: int
    roi_ids: tuple[RoiId, ...]
    mean_rgb: np.ndarray  # K x 3
    spatial_std_rgb: np.ndarray  # K x 3
    valid_pixel_count: np.ndarray  # K
    visibility: np.ndarray  # K, fraction of the ROI polygon that is visible skin, [0, 1]
    valid: np.ndarray  # K, bool
    motion_px: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "timestamp_s", _finite(self.timestamp_s, "timestamp_s"))
        k = len(self.roi_ids)
        if k == 0 or len(set(self.roi_ids)) != k:
            raise ContractError("roi_ids must be non-empty and unique")
        object.__setattr__(self, "roi_ids", tuple(RoiId(r) for r in self.roi_ids))

        mean = np.array(self.mean_rgb, dtype=np.float64)
        std = np.array(self.spatial_std_rgb, dtype=np.float64)
        count = np.array(self.valid_pixel_count, dtype=np.int64)
        vis = np.array(self.visibility, dtype=np.float64)
        valid = np.array(self.valid, dtype=bool)

        if mean.shape != (k, 3) or std.shape != (k, 3):
            raise ContractError(f"mean_rgb and spatial_std_rgb must be ({k}, 3)")
        if count.shape != (k,) or vis.shape != (k,) or valid.shape != (k,):
            raise ContractError(f"per-ROI vectors must have shape ({k},)")
        if np.any(count < 0):
            raise ContractError("valid_pixel_count must be non-negative")
        if np.any((vis < 0) | (vis > 1)):
            raise ContractError("visibility must be in [0, 1]")
        if np.any(valid & (count == 0)):
            raise ContractError("a valid ROI must have at least one pixel")
        v_mean, v_std = mean[valid], std[valid]
        if not (np.all(np.isfinite(v_mean)) and np.all(np.isfinite(v_std))):
            raise ContractError("valid ROIs must have finite statistics")
        if np.any((v_mean < 0) | (v_mean > 255)) or np.any(v_std < 0):
            raise ContractError("valid means must lie in [0, 255] and std must be >= 0")
        mean[~valid] = np.nan
        std[~valid] = np.nan

        for name, arr in (
            ("mean_rgb", mean),
            ("spatial_std_rgb", std),
            ("valid_pixel_count", count),
            ("visibility", vis),
            ("valid", valid),
        ):
            object.__setattr__(self, name, _readonly(arr))


@dataclass(frozen=True)
class SignalWindow:
    """Time-ordered raw ROI RGB means for one target (T samples x K ROIs x 3 channels).

    The optional per-sample extras come from the same ``RoiObservation`` records: spatial std
    (SpO2 baseline B0, D5), visibility and target motion (quality step). ``motion_px`` is NaN
    where it was not measured.
    """

    target_id: int
    roi_ids: tuple[RoiId, ...]
    timestamps_s: np.ndarray  # T, strictly increasing
    mean_rgb: np.ndarray  # T x K x 3, raw, NaN where invalid
    valid: np.ndarray  # T x K, bool
    spatial_std_rgb: np.ndarray | None = None  # T x K x 3
    visibility: np.ndarray | None = None  # T x K, [0, 1]
    motion_px: np.ndarray | None = None  # T, NaN where unknown

    def __post_init__(self) -> None:
        ts = np.array(self.timestamps_s, dtype=np.float64)
        mean = np.array(self.mean_rgb, dtype=np.float64)
        valid = np.array(self.valid, dtype=bool)
        k = len(self.roi_ids)
        t = ts.shape[0] if ts.ndim == 1 else -1
        if t < 1:
            raise ContractError("timestamps_s must be a non-empty 1-D array")
        if not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0):
            raise ContractError("timestamps_s must be finite and strictly increasing")
        if mean.shape != (t, k, 3) or valid.shape != (t, k):
            raise ContractError(f"expected mean_rgb ({t}, {k}, 3) and valid ({t}, {k})")
        if not np.all(np.isfinite(mean[valid])):
            raise ContractError("valid samples must be finite")
        for name, shape in (("spatial_std_rgb", (t, k, 3)), ("visibility", (t, k)), ("motion_px", (t,))):
            extra = getattr(self, name)
            if extra is None:
                continue
            extra = np.array(extra, dtype=np.float64)
            if extra.shape != shape:
                raise ContractError(f"{name} must have shape {shape}, got {extra.shape}")
            object.__setattr__(self, name, _readonly(extra))
        if self.visibility is not None and np.any((self.visibility < 0) | (self.visibility > 1)):
            raise ContractError("visibility must be in [0, 1]")
        object.__setattr__(self, "roi_ids", tuple(RoiId(r) for r in self.roi_ids))
        object.__setattr__(self, "timestamps_s", _readonly(ts))
        object.__setattr__(self, "mean_rgb", _readonly(mean))
        object.__setattr__(self, "valid", _readonly(valid))

    @classmethod
    def from_observations(cls, observations: Sequence[RoiObservation]) -> SignalWindow:
        """Stack observations. Raises if targets or ROI layouts differ (no target switching)."""
        if not observations:
            raise ContractError("cannot build a window from zero observations")
        first = observations[0]
        for obs in observations[1:]:
            if obs.target_id != first.target_id:
                raise ContractError(
                    f"target switch inside window: {first.target_id} -> {obs.target_id}"
                )
            if obs.roi_ids != first.roi_ids:
                raise ContractError("ROI layout changed inside window")
        return cls(
            target_id=first.target_id,
            roi_ids=first.roi_ids,
            timestamps_s=np.array([o.timestamp_s for o in observations]),
            mean_rgb=np.stack([o.mean_rgb for o in observations]),
            valid=np.stack([o.valid for o in observations]),
            spatial_std_rgb=np.stack([o.spatial_std_rgb for o in observations]),
            visibility=np.stack([o.visibility for o in observations]),
            motion_px=np.array([np.nan if o.motion_px is None else o.motion_px for o in observations]),
        )

    @property
    def n_samples(self) -> int:
        return int(self.timestamps_s.shape[0])

    @property
    def duration_s(self) -> float:
        return float(self.timestamps_s[-1] - self.timestamps_s[0])

    @property
    def max_gap_s(self) -> float:
        return float(np.max(np.diff(self.timestamps_s))) if self.n_samples > 1 else 0.0

    @property
    def effective_fps(self) -> float:
        """Robust sampling rate from the median inter-sample interval (NaN if T < 2)."""
        if self.n_samples < 2:
            return float("nan")
        return float(1.0 / np.median(np.diff(self.timestamps_s)))

    def roi_index(self, roi: RoiId) -> int:
        return self.roi_ids.index(RoiId(roi))


@dataclass(frozen=True)
class WaveformCandidate:
    """A pulse waveform produced by one method on one ROI (or ROI combination)."""

    target_id: int
    method: str
    roi_ids: tuple[RoiId, ...]
    timestamps_s: np.ndarray
    values: np.ndarray
    valid: np.ndarray
    quality: float | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        ts = np.array(self.timestamps_s, dtype=np.float64)
        vals = np.array(self.values, dtype=np.float64)
        valid = np.array(self.valid, dtype=bool)
        if ts.ndim != 1 or vals.shape != ts.shape or valid.shape != ts.shape:
            raise ContractError("timestamps_s, values and valid must be equal-length 1-D arrays")
        if ts.size and (not np.all(np.isfinite(ts)) or np.any(np.diff(ts) <= 0)):
            raise ContractError("timestamps_s must be finite and strictly increasing")
        if not np.all(np.isfinite(vals[valid])):
            raise ContractError("valid waveform samples must be finite")
        if not self.method:
            raise ContractError("method name is required")
        object.__setattr__(self, "roi_ids", tuple(RoiId(r) for r in self.roi_ids))
        object.__setattr__(self, "timestamps_s", _readonly(ts))
        object.__setattr__(self, "values", _readonly(vals))
        object.__setattr__(self, "valid", _readonly(valid))


class VitalParameter(str, Enum):
    HR = "hr"
    SPO2 = "spo2"
    SBP = "sbp"
    DBP = "dbp"


UNITS: dict[VitalParameter, str] = {
    VitalParameter.HR: "bpm",
    VitalParameter.SPO2: "%",
    VitalParameter.SBP: "mmHg",
    VitalParameter.DBP: "mmHg",
}


class Validity(str, Enum):
    """Why a result is or is not reportable. Only ``OK`` may carry a value."""

    OK = "ok"
    WARMING_UP = "warming_up"
    NO_FACE = "no_face"
    TARGET_LOST = "target_lost"
    LOW_QUALITY = "low_quality"
    INSUFFICIENT_SAMPLES = "insufficient_samples"
    DROPPED_FRAMES = "dropped_frames"
    UNSUPPORTED_SAMPLING = "unsupported_sampling"
    OUT_OF_RANGE = "out_of_range"
    STALE = "stale"
    NOT_IMPLEMENTED = "not_implemented"


@dataclass(frozen=True)
class VitalResult:
    parameter: VitalParameter
    value: float | None
    target_id: int | None
    window_start_s: float
    window_end_s: float
    output_timestamp_s: float
    validity: Validity
    method: str
    config_version: str
    quality: float | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "parameter", VitalParameter(self.parameter))
        object.__setattr__(self, "validity", Validity(self.validity))
        start = _finite(self.window_start_s, "window_start_s")
        end = _finite(self.window_end_s, "window_end_s")
        out = _finite(self.output_timestamp_s, "output_timestamp_s")
        if end < start:
            raise ContractError("window_end_s must be >= window_start_s")
        if out < end:
            raise ContractError("output_timestamp_s cannot precede the window end (no look-ahead)")
        if self.validity is Validity.OK:
            if self.value is None:
                raise ContractError("an OK result must carry a value")
            object.__setattr__(self, "value", _finite(self.value, "value"))
        elif self.value is not None:
            raise ContractError(f"a {self.validity.value} result must not carry a value")
        if self.quality is not None and not 0.0 <= self.quality <= 1.0:
            raise ContractError("quality must be in [0, 1]")

    @property
    def unit(self) -> str:
        return UNITS[self.parameter]

    @property
    def is_valid(self) -> bool:
        return self.validity is Validity.OK
