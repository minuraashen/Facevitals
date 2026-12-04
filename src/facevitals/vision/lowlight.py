"""Low-light frontend mode (D71): detection-only enhancement for C1-level frames.

The gate decides per frame, with hysteresis, whether the frame is low-light from the 99th percentile
of luma. In low-light mode the copy given to the detector and the landmark model is blurred
(matched to the detector downscale), stretched and contrast-equalised (CLAHE on L*). The rPPG signal
is never measured on the enhanced copy: callers keep using the raw frame for ROI statistics.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import cv2
import numpy as np

__all__ = ["LowLightConfig", "LowLightGate", "enhance_for_detection", "frame_p99_luma"]

_LUMA = np.array([0.299, 0.587, 0.114], np.float32)


@dataclass(frozen=True)
class LowLightConfig:
    enter_p99: float = 40.0
    exit_p99: float = 60.0
    stretch_p99_to: float = 220.0
    clahe_clip: float = 2.0
    clahe_tiles: int = 8
    blur_ref_side: float = 320.0  # sigma = max(1, long side / blur_ref_side)

    @classmethod
    def from_config(cls, cfg: Mapping | None) -> LowLightConfig | None:
        if not cfg or not cfg.get("enabled", False):
            return None
        return cls(**{k: v for k, v in cfg.items() if k != "enabled"})


def frame_p99_luma(rgb: np.ndarray, step: int = 8) -> float:
    sub = np.asarray(rgb[::step, ::step], np.float32)
    return float(np.percentile(sub @ _LUMA, 99))


class LowLightGate:
    """Hysteresis gate: enter below ``enter_p99``, leave above ``exit_p99``."""

    def __init__(self, cfg: LowLightConfig):
        if not cfg.enter_p99 < cfg.exit_p99:
            raise ValueError("enter_p99 must be below exit_p99")
        self.cfg, self.active, self._started = cfg, False, False

    def update(self, rgb: np.ndarray) -> bool:
        """Update with one frame; returns True when the mode switched on this frame."""
        p = frame_p99_luma(rgb)
        if not self._started:
            self._started, self.active = True, p < self.cfg.enter_p99
            return False
        new = (p < self.cfg.enter_p99) if not self.active else not (p > self.cfg.exit_p99)
        switched, self.active = new != self.active, new
        return switched

    def reset(self) -> None:
        self.active, self._started = False, False


def enhance_for_detection(rgb: np.ndarray, cfg: LowLightConfig) -> np.ndarray:
    """Blurred, stretched, CLAHE-equalised uint8 RGB copy for detection and landmarks only."""
    h, w = rgb.shape[:2]
    sigma = max(1.0, max(h, w) / cfg.blur_ref_side)
    x = cv2.GaussianBlur(np.asarray(rgb, np.float32), (0, 0), sigma)
    p = float(np.percentile(x[::4, ::4] @ _LUMA, 99))
    y = np.clip(x * (cfg.stretch_p99_to / max(p, 1e-3)), 0, 255).astype(np.uint8)
    lab = cv2.cvtColor(y, cv2.COLOR_RGB2LAB)
    clahe = cv2.createCLAHE(clipLimit=cfg.clahe_clip, tileGridSize=(cfg.clahe_tiles, cfg.clahe_tiles))
    lab[..., 0] = clahe.apply(np.ascontiguousarray(lab[..., 0]))
    return np.ascontiguousarray(cv2.cvtColor(lab, cv2.COLOR_LAB2RGB))
