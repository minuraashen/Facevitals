"""Config-driven HR pipeline, the same code for video files and live cameras (D23).

Two stages:
- ``FrontendStage``: frame -> detector -> tracker -> target -> landmarks -> ROI statistics,
  giving one ``FrameRecord`` per frame (the slow, vision part);
- ``SignalStage``: ``FrameRecord`` -> buffer -> HR every ``update_interval_s`` (the fast part).

A ``FrameRecord`` holds only numbers (no pixels), so the frontend output of a clip can be cached
(``runtime.roi_cache``) and replayed through ``SignalStage`` for every rPPG-side comparison. Live
and replayed runs go through the same ``SignalStage`` code, so they give identical outputs.
"""

from __future__ import annotations

import copy
import dataclasses
import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass
from pathlib import Path

import yaml

from facevitals.buffer import SignalBuffer
from facevitals.contracts import Frame, RoiObservation
from facevitals.roi import RoiExtractor
from facevitals.vision.detectors import DETECTORS, create_detector
from facevitals.vision.frontend import FaceFrontend, FrontendResult
from facevitals.vision.landmarks import LANDMARK_MODELS, CropMargin, create_landmark_model
from facevitals.vision.lowlight import LowLightConfig, LowLightGate, enhance_for_detection
from facevitals.vision.models import MODELS
from facevitals.vision.target import TargetSelector
from facevitals.vision.tracking import create_tracker
from facevitals.vitals import HrEstimator, HrUpdate

__all__ = ["FRONTEND_CODE_VERSION", "FrameRecord", "FrontendStage", "HrPipeline", "SignalStage",
           "apply_overrides", "frontend_key", "load_config"]

# Bump when frontend code changes the numbers it produces (invalidates ROI caches).
FRONTEND_CODE_VERSION = "frontend-1"
DEFAULT_CONFIG = Path("configs/deployment/round1_classical.yaml")


def load_config(path: str | Path = DEFAULT_CONFIG) -> dict:
    return yaml.safe_load(Path(path).read_text())


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Return a copy of ``cfg`` with ``section.key=value`` overrides (value parsed as YAML).

    Only existing keys can be overridden, so a typo fails loudly instead of being ignored.
    """
    out = copy.deepcopy(cfg)
    for item in overrides:
        path, sep, raw = item.partition("=")
        if not sep or not path:
            raise ValueError(f"override {item!r} must look like section.key=value")
        keys = path.split(".")
        node = out
        for k in keys[:-1]:
            if not isinstance(node.get(k), dict):
                raise KeyError(f"override {item!r}: no config section {k!r}")
            node = node[k]
        if keys[-1] not in node:
            raise KeyError(f"override {item!r}: no config key {path!r}")
        node[keys[-1]] = yaml.safe_load(raw)
    return out


@dataclass(frozen=True)
class FrameRecord:
    """What the signal stage needs from one frame. ``obs`` is None when there is no target."""

    timestamp_s: float
    sequence_id: int
    target_id: int | None
    epoch: int
    target_state: str  # TargetState value
    obs: RoiObservation | None

    @property
    def face(self) -> str:
        if self.target_state == "locked":
            return "tracking"
        if self.target_state == "lost" or self.epoch > 0:
            return "target_lost"
        return "no_face"


def frontend_key(cfg: Mapping) -> tuple[str, dict]:
    """Hash of everything that changes the frontend numbers: settings, model files, code version."""
    v = cfg["vision"]
    models = {}
    for kind, table, name in (("detector", DETECTORS, v["detector"]), ("landmarks", LANDMARK_MODELS, v["landmark_model"])):
        m = getattr(table[name], "MODEL", None)
        models[kind] = {"name": name, "model": m, "sha256": MODELS[m].sha256 if m else None}
    desc = {"vision": v, "roi": cfg["roi"], "models": models, "code": FRONTEND_CODE_VERSION}
    blob = json.dumps(desc, sort_keys=True, default=str).encode()
    return hashlib.sha256(blob).hexdigest()[:12], desc


class FrontendStage:
    def __init__(self, frontend: FaceFrontend, extractor: RoiExtractor, low_light: LowLightConfig | None = None):
        self.frontend, self.extractor = frontend, extractor
        self.low_light = low_light  # D71; None = off (default, frozen configs)
        self.gate = LowLightGate(low_light) if low_light is not None else None
        self._dark_max = extractor.dark_max
        self.low_light_frames = self.low_light_switches = 0

    @classmethod
    def from_config(cls, cfg: Mapping) -> FrontendStage:
        v = cfg["vision"]
        detector = create_detector(v["detector"], v.get("detector_input_max_side", 320))
        tracker = create_tracker(v["tracker"], iou_threshold=v.get("tracker_iou_threshold", 0.3),
                                 min_hits=v.get("tracker_min_hits", 3),
                                 max_missed_s=v.get("tracker_max_missed_s", 1.0))
        selector = TargetSelector(designation_window_s=v.get("designation_window_s", 1.0),
                                  reacquire_window_s=v.get("reacquire_window_s", 2.0),
                                  gate_iou=v.get("reacquire_gate_iou", 0.3))
        margin = CropMargin(**v["landmark_crop_margin"]) if "landmark_crop_margin" in v else None
        landmarks = create_landmark_model(v["landmark_model"], margin, v.get("landmark_crop_max_side", 320))
        fe = FaceFrontend(detector, tracker, selector, v.get("detect_every_n_frames", 1), landmark_model=landmarks)
        return cls(fe, RoiExtractor.from_config(cfg["roi"]), LowLightConfig.from_config(v.get("low_light")))

    def process(self, frame: Frame) -> tuple[FrontendResult, FrameRecord]:
        det_frame = frame
        if self.gate is not None:
            if self.gate.update(frame.rgb):  # mode switch: treat as a target change (D71)
                self.low_light_switches += 1
                self.frontend.reset()
                self.extractor.reset()
            if self.gate.active:
                self.low_light_frames += 1
                det_frame = dataclasses.replace(frame, rgb=enhance_for_detection(frame.rgb, self.low_light))
            # at a few DN a zero is a photon count, not clipping: dark rule off in low-light mode
            self.extractor.dark_max = -1 if self.gate.active else self._dark_max
        r = self.frontend.process(det_frame)
        obs = self.extractor.process(frame, r.target_id, r.target, r.target_epoch)  # raw pixels only
        rec = FrameRecord(frame.timestamp_s, frame.sequence_id, r.target_id, r.target_epoch,
                          r.target_state.value, obs)
        return r, rec

    def reset(self) -> None:
        self.frontend.reset()
        self.extractor.reset()
        if self.gate is not None:
            self.gate.reset()
            self.extractor.dark_max = self._dark_max

    def close(self) -> None:
        self.frontend.detector.close()
        if self.frontend.landmark_model is not None:
            self.frontend.landmark_model.close()


class SignalStage:
    def __init__(self, buffer: SignalBuffer, estimator: HrEstimator, update_interval_s: float = 1.0):
        if not update_interval_s > 0:
            raise ValueError("update_interval_s must be > 0")
        self.buffer, self.estimator, self.update_interval_s = buffer, estimator, float(update_interval_s)
        self._next: float | None = None

    @classmethod
    def from_config(cls, cfg: Mapping) -> SignalStage:
        return cls(SignalBuffer.from_config(cfg["buffer"], cfg["roi"]["ids"]), HrEstimator.from_config(cfg),
                   cfg.get("hr", {}).get("update_interval_s", 1.0))

    def reset(self) -> None:
        self.buffer.reset("manual")
        self._next = None

    def push(self, rec: FrameRecord) -> HrUpdate | None:
        """Add one frame; returns an HR update when one is due (first frame, then every interval)."""
        self.buffer.push(rec.obs, rec.epoch)
        t, dt = rec.timestamp_s, self.update_interval_s
        restart = self._next is not None and t < self._next - 2 * dt  # stream went back in time
        if self._next is not None and not restart and t < self._next - 1e-9:
            return None
        # keep a regular grid (1 s, 2 s, ...) unless a long pause or a restart breaks it
        on_grid = self._next is not None and not restart and t < self._next + dt
        self._next = self._next + dt if on_grid else t + dt
        return self.estimator.estimate(self.buffer.window(), t, rec.face)

    def replay(self, records: Iterable[FrameRecord]) -> Iterator[HrUpdate]:
        for rec in records:
            u = self.push(rec)
            if u is not None:
                yield u


class HrPipeline:
    """Frame in, (frontend result, frame record, HR update or None) out."""

    def __init__(self, frontend: FrontendStage, signal: SignalStage):
        self.frontend, self.signal = frontend, signal

    @classmethod
    def from_config(cls, cfg: Mapping) -> HrPipeline:
        return cls(FrontendStage.from_config(cfg), SignalStage.from_config(cfg))

    def process(self, frame: Frame) -> tuple[FrontendResult, FrameRecord, HrUpdate | None]:
        r, rec = self.frontend.process(frame)
        return r, rec, self.signal.push(rec)

    def reset(self) -> None:
        self.frontend.reset()
        self.signal.reset()

    def close(self) -> None:
        self.frontend.close()
