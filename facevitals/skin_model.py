"""Frozen per-subject skin model, ported from the teammate branch `origin/round1-preprocessing`
(src/facevitals/roi/skin_model.py, Pasidu Nethmina, Dec 2026).

Wang et al. (2017, V-A) pick skin pixels with a learned one-class classifier rather than a colour rule. Two reasons
carry over to us:
- a fixed colour rule is calibrated for one skin tone (Wang notes masks degrading "with dark skin-tone");
- a decision re-made every frame changes the pixel set over time, and that jitter lands on a signal whose
  modulation is under 1 % of the mean. The source branch measured +22 % excess G jitter for a per-frame colour
  gate and -10 % for a frozen model (organizer data, 400 frames; to be re-measured on public data).

So the model is fitted once, on the subject's face-oval pixels at the first good landmark keyframe, then frozen.
A Mahalanobis ellipsoid on (r, g) chromaticity replaces the OC-SVM (no worse on the source branch's test clip,
numpy only). Brightness is off by default: it rejected shadowed skin and widened the lit/shadow gap without
improving rejection of forehead marks. Dark neutral hair is therefore not rejected by colour; geometry (face
oval, holes) has to exclude it.

Our default skin ROI keeps the adaptive YCrCb gate; the frozen-model variant is stored beside it ("skin_frozen")
and selected with BackEndConfig.skin_roi = "frozen" for the ablation.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


def skin_features(pixels: np.ndarray) -> np.ndarray:
    """N x 3 RGB -> N x 3 features: chromaticity r, g and brightness (sum / 765)."""
    v = np.asarray(pixels, dtype=np.float64)
    if v.ndim != 2 or v.shape[1] != 3:
        raise ValueError(f"expected N x 3 RGB pixels, got {v.shape}")
    total = v.sum(axis=1, keepdims=True)
    total = np.where(total <= 1e-9, 1.0, total)
    return np.hstack([(v / total)[:, :2], total / 765.0])


@dataclass(frozen=True)
class SkinModel:
    """Frozen ellipsoid in feature space. Evaluates; never adapts."""

    centre: np.ndarray
    inv_cov: np.ndarray
    threshold: float
    n_train: int
    columns: tuple = (0, 1)

    MIN_TRAIN = 200

    @classmethod
    def fit(cls, pixels: np.ndarray, quantile: float = 0.995, use_brightness: bool = False) -> "SkinModel":
        """Fit to pixels believed to be skin. Median centre (robust to a few contaminated pixels); the boundary is
        the `quantile` of the training distances, so no normality is assumed."""
        columns = (0, 1, 2) if use_brightness else (0, 1)
        f = skin_features(pixels)[:, columns]
        if len(f) < cls.MIN_TRAIN:
            raise ValueError(f"need at least {cls.MIN_TRAIN} training pixels, got {len(f)}")
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must lie in (0, 1)")
        centre = np.median(f, axis=0)
        d = f - centre
        cov = np.atleast_2d(np.cov(d.T)) + np.eye(f.shape[1]) * 1e-12
        inv = np.linalg.inv(cov)
        dist = np.einsum("ij,jk,ik->i", d, inv, d)
        return cls(centre, inv, float(np.quantile(dist, quantile)), len(f), columns)

    def distance(self, pixels: np.ndarray) -> np.ndarray:
        """Squared Mahalanobis distance of each pixel from the skin centre."""
        d = skin_features(pixels)[:, list(self.columns)] - self.centre
        return np.einsum("ij,jk,ik->i", d, self.inv_cov, d)

    def keep(self, pixels: np.ndarray) -> np.ndarray:
        """True where a pixel looks like this subject's skin."""
        return self.distance(pixels) <= self.threshold
