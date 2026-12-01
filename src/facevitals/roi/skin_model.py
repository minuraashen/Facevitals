"""A skin model fitted once per subject and then held fixed.

Wang et al. (2017, V-A) select skin pixels with a learned classifier, an OC-SVM,
rather than a rule in colour space. That choice matters twice over:

* A rule in colour space is calibrated for one skin tone. Wang records masks
  degrading "with dark skin-tone" (VI-5), and the fixed YCrCb window the
  organizer baseline uses fails the same way, which is what C2 tests.
* A decision re-made every frame makes the measured pixel set vary over time.
  Cardiac modulation is under 1 % of the mean, so that jitter lands squarely on
  the signal. Measured on SRMC_N, a per-frame gate carried 22 % more jitter than
  its pixel count alone predicts; a frozen model carried none.

So the model is **fitted once** on skin the pipeline is confident about, then
frozen. Afterwards it only evaluates, never adapts.

A Mahalanobis ellipsoid replaces the OC-SVM here. Benchmarked against one on the
same clip it was no worse — jitter 0.286 % against 0.328 %, both below what
their pixel counts predict — and it needs only numpy, which matters for a
Raspberry Pi target.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

__all__ = ["SkinModel", "skin_features"]


def skin_features(pixels: np.ndarray) -> np.ndarray:
    """Map N x 3 RGB to N x 3 features: chromaticity r, g, and brightness.

    Dividing by the pixel's own sum removes overall illumination, so shading
    across a forehead does not look like a different material while a bindi or
    an ash line still does. Brightness is kept as a third, weaker coordinate so
    that hair and deep shadow remain separable.
    """
    values = np.asarray(pixels, dtype=np.float64)
    if values.ndim != 2 or values.shape[1] != 3:
        raise ValueError(f"expected N x 3 RGB pixels, got {values.shape}")
    total = values.sum(axis=1, keepdims=True)
    total = np.where(total <= 1e-9, 1.0, total)
    return np.hstack([(values / total)[:, :2], total / 765.0])


@dataclass(frozen=True)
class SkinModel:
    """Frozen ellipsoid in feature space. Evaluates; never adapts."""

    centre: np.ndarray
    inv_cov: np.ndarray
    threshold: float
    n_train: int

    MIN_TRAIN = 200

    @classmethod
    def fit(cls, pixels: np.ndarray, quantile: float = 0.995) -> SkinModel:
        """Fit to pixels believed to be skin.

        ``quantile`` is taken from the *training* distances rather than from a
        chi-square table, so the boundary makes no assumption that the features
        are normally distributed.
        """
        features = skin_features(pixels)
        if len(features) < cls.MIN_TRAIN:
            raise ValueError(
                f"need at least {cls.MIN_TRAIN} training pixels, got {len(features)}"
            )
        if not 0.0 < quantile < 1.0:
            raise ValueError("quantile must lie in (0, 1)")

        # Median centre, so a few contaminated training pixels cannot drag it.
        centre = np.median(features, axis=0)
        deviations = features - centre
        cov = np.cov(deviations.T)
        cov = np.atleast_2d(cov) + np.eye(features.shape[1]) * 1e-12
        inv_cov = np.linalg.inv(cov)

        distances = np.einsum("ij,jk,ik->i", deviations, inv_cov, deviations)
        threshold = float(np.quantile(distances, quantile))
        return cls(centre, inv_cov, threshold, len(features))

    def distance(self, pixels: np.ndarray) -> np.ndarray:
        """Squared Mahalanobis distance of each pixel from the skin centre."""
        deviations = skin_features(pixels) - self.centre
        return np.einsum("ij,jk,ik->i", deviations, self.inv_cov, deviations)

    def keep(self, pixels: np.ndarray) -> np.ndarray:
        """Boolean mask: True where a pixel looks like this subject's skin."""
        return self.distance(pixels) <= self.threshold
