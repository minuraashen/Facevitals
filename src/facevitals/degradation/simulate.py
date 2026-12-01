"""Per-frame constraint simulations following the official recipes (section 2.2).

* C4 resolution: MATLAB ``imresize(..., 'bicubic')`` to VGA / QVGA. MATLAB antialiases when
  shrinking; Pillow's BICUBIC resize does the same (OpenCV ``INTER_CUBIC`` does not), so it is
  used here. The aspect ratio is kept and the frame fits inside the target size (``<=640x480``).
* C1 low light: ``im2double`` + multiplicative gain, then ``imnoise(I, 'poisson')``. The
  document gives no gain value; we use ``gain = target_lux / baseline_lux`` = 50 / 300 (an
  assumption: linear sensor response, no auto-exposure). For uint8 images MATLAB's Poisson
  noise uses the pixel value as the mean, reproduced here.

Every output is a simulated clip and must be tagged ``simulated`` with its parent ID.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

__all__ = ["C1_DEFAULT_GAIN", "C4_SIZES", "low_light", "resize_c4"]

C4_SIZES = {"vga": (640, 480), "qvga": (320, 240)}
C1_DEFAULT_GAIN = 50.0 / 300.0


def resize_c4(rgb: np.ndarray, target: str | tuple[int, int]) -> tuple[np.ndarray, float]:
    """Bicubic, antialiased downscale to fit inside ``target`` (w, h). Returns (image, scale)."""
    tw, th = C4_SIZES[target] if isinstance(target, str) else target
    h, w = rgb.shape[:2]
    # orientation-aware: a portrait frame fits inside the rotated box
    if h > w:
        tw, th = th, tw
    scale = min(tw / w, th / h, 1.0)
    if scale == 1.0:
        return rgb, 1.0
    size = (max(1, round(w * scale)), max(1, round(h * scale)))
    return np.asarray(Image.fromarray(rgb).resize(size, Image.Resampling.BICUBIC)), scale


def low_light(rgb: np.ndarray, gain: float = C1_DEFAULT_GAIN, poisson: bool = True,
              rng: np.random.Generator | None = None) -> np.ndarray:
    """Brightness attenuation by ``gain`` followed by Poisson (shot) noise on the uint8 scale."""
    if not 0 < gain <= 1:
        raise ValueError("gain must be in (0, 1]")
    dim = rgb.astype(np.float64) * gain
    if poisson:
        dim = (rng or np.random.default_rng()).poisson(dim)
    return np.clip(np.rint(dim), 0, 255).astype(np.uint8)
