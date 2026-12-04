"""Per-frame constraint simulations following the official recipes (section 2.2).

* C4 resolution: MATLAB ``imresize(..., 'bicubic')`` to VGA / QVGA. MATLAB antialiases when
  shrinking; Pillow's BICUBIC resize does the same (OpenCV ``INTER_CUBIC`` does not), so it is
  used here. The aspect ratio is kept and the frame fits inside the target size (``<=640x480``).
* C1 low light: ``im2double`` + multiplicative gain, then ``imnoise(I, 'poisson')``. The
  official documents give no gain value (only baseline >= 300 lux and C1 <= 50 lux). We use
  ``gain = target_lux / baseline_lux`` = 50 / 2000 (decision of 2026-12-04, D70): 2000 lux is the
  organizer "Bright" level from the training session as used by the team's main pipeline
  (``facevitals/config.py`` C1Config), not a figure from the official PDFs. Until 2026-12-04 the
  gain was 50 / 300. As in the official recipe, the gain multiplies the stored (gamma-encoded)
  pixel values directly, which is darker than applying it in linear light. For uint8 images
  MATLAB's Poisson noise uses the pixel value as the mean, reproduced here.

Every output is a simulated clip and must be tagged ``simulated`` with its parent ID.
"""

from __future__ import annotations

import numpy as np
from PIL import Image

__all__ = ["C1_DEFAULT_GAIN", "C1_LIN", "C4_SIZES", "low_light", "low_light_linear", "low_light_linear_gpu", "resize_c4"]

C4_SIZES = {"vga": (640, 480), "qvga": (320, 240)}
C1_DEFAULT_GAIN = 50.0 / 2000.0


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


# ---------------------------------------------------------------- C1 in linear light (D73)
C1_LIN = {"lux": 50.0, "baseline_lux": 2000.0, "e_per_dn": 40.0, "read_noise_e": 3.0}


def _srgb_to_lin(x: np.ndarray) -> np.ndarray:
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


_LUT_LIN = _srgb_to_lin(np.arange(256) / 255.0).astype(np.float32)
_LUT_SRGB16 = np.round(_lin_to_srgb(np.arange(65536) / 65535.0) * 255.0).astype(np.uint8)


def low_light_linear(rgb: np.ndarray, rng: np.random.Generator, lux: float = C1_LIN["lux"],
                     baseline_lux: float = C1_LIN["baseline_lux"], e_per_dn: float = C1_LIN["e_per_dn"],
                     read_noise_e: float = C1_LIN["read_noise_e"]) -> np.ndarray:
    """C1 as the team's main pipeline defines it (D73): linear-light gain lux / baseline_lux, shot noise
    (Gaussian approximation of Poisson on electrons) plus read noise, fixed exposure, back to sRGB uint8."""
    if not 0 < lux <= baseline_lux:
        raise ValueError("lux must be in (0, baseline_lux]")
    g = lux / baseline_lux
    lin = _LUT_LIN[np.asarray(rgb, np.uint8)]
    e_full = 255.0 * e_per_dn
    mean_e = lin * np.float32(g * e_full)
    sd = np.sqrt(mean_e + np.float32(read_noise_e ** 2))
    electrons = np.maximum(mean_e + sd * rng.standard_normal(mean_e.shape, dtype=np.float32), 0)
    idx = np.clip(electrons / e_full * 65535.0, 0, 65535).astype(np.uint16)
    return _LUT_SRGB16[idx]


class LowLightLinearGPU:
    """``low_light_linear`` on the Mac GPU (PyTorch MPS; CUDA or CPU fall-backs), D74. Same model and
    parameters; a different (seeded, reproducible) random stream from the NumPy version."""

    def __init__(self, seed: int, device: str | None = None, **params):
        import torch

        self.torch = torch
        self.device = device or ("mps" if torch.backends.mps.is_available() else
                                 "cuda" if torch.cuda.is_available() else "cpu")
        p = C1_LIN | params
        if not 0 < p["lux"] <= p["baseline_lux"]:
            raise ValueError("lux must be in (0, baseline_lux]")
        self.e_full = 255.0 * p["e_per_dn"]
        self.scale = p["lux"] / p["baseline_lux"] * self.e_full
        self.read_var = p["read_noise_e"] ** 2
        self.lut_lin = torch.from_numpy(_LUT_LIN).to(self.device)
        self.lut_srgb = torch.from_numpy(_LUT_SRGB16.astype(np.int16)).to(self.device)  # values <= 255
        self.gen = torch.Generator(device=self.device)
        self.gen.manual_seed(int(seed))

    def __call__(self, rgb: np.ndarray) -> np.ndarray:
        t = self.torch
        x = t.from_numpy(np.array(rgb, dtype=np.uint8, copy=True)).to(self.device).long()
        mean_e = self.lut_lin[x] * self.scale
        noise = t.randn(mean_e.shape, generator=self.gen, device=self.device, dtype=t.float32)
        e = t.clamp(mean_e + t.sqrt(mean_e + self.read_var) * noise, min=0)
        idx = t.clamp(e / self.e_full * 65535.0, 0, 65535).long()
        return self.lut_srgb[idx].to(t.uint8).cpu().numpy()


def low_light_linear_gpu(rgb: np.ndarray, sim: LowLightLinearGPU) -> np.ndarray:
    return sim(rgb)
