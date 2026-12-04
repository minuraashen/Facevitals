"""Confidence calibration: P(|HR error| <= tol) from signal-quality features, by L2-regularised logistic
regression in plain numpy/scipy (about 10 weights; no scikit-learn needed on a Raspberry Pi).

Fitted on training folds only. Used to (a) report a calibrated confidence per clip / per second,
(b) flag LOW_CONF outputs instead of failing silently, and (c) draw coverage-accuracy curves.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize

FEATURES = ("peak_mass_raw", "snr_clip", "snr_win_med", "roi_agree", "win_consistency", "track_sd",
            "motion_px", "valid_frac", "duration", "fs")


@dataclass
class Calibrator:
    mean: np.ndarray
    std: np.ndarray
    w: np.ndarray
    b: float
    features: tuple = FEATURES
    tol_bpm: float = 10.0

    def _x(self, feats: dict | list) -> np.ndarray:
        rows = [feats] if isinstance(feats, dict) else feats
        X = np.array([[float(r.get(f, np.nan)) for f in self.features] for r in rows])
        X = np.where(np.isfinite(X), X, self.mean)
        return (X - self.mean) / self.std

    def predict(self, feats) -> np.ndarray:
        z = self._x(feats) @ self.w + self.b
        return 1.0 / (1.0 + np.exp(-z))

    def to_json(self) -> str:
        return json.dumps(dict(mean=self.mean.tolist(), std=self.std.tolist(), w=self.w.tolist(), b=self.b,
                               features=list(self.features), tol_bpm=self.tol_bpm))

    @staticmethod
    def from_json(s: str) -> "Calibrator":
        d = json.loads(s)
        return Calibrator(np.array(d["mean"]), np.array(d["std"]), np.array(d["w"]), d["b"],
                          tuple(d["features"]), d["tol_bpm"])


def fit(feats: list, ok: np.ndarray, l2: float = 1.0, tol_bpm: float = 10.0, features=FEATURES) -> Calibrator:
    X = np.array([[float(r.get(f, np.nan)) for f in features] for r in feats])
    mean = np.nanmean(X, 0)
    X = np.where(np.isfinite(X), X, mean)
    std = X.std(0) + 1e-9
    Z = (X - mean) / std
    y = np.asarray(ok, float)

    def loss(theta):
        w, b = theta[:-1], theta[-1]
        z = Z @ w + b
        ll = np.sum(np.logaddexp(0, z) - y * z)
        p = 1 / (1 + np.exp(-z))
        g = np.concatenate([Z.T @ (p - y) + l2 * w, [np.sum(p - y)]])
        return ll + 0.5 * l2 * w @ w, g

    th = minimize(loss, np.zeros(Z.shape[1] + 1), jac=True, method="L-BFGS-B").x
    return Calibrator(mean, std, th[:-1], float(th[-1]), tuple(features), tol_bpm)


def auroc(score: np.ndarray, label: np.ndarray) -> float:
    score, label = np.asarray(score, float), np.asarray(label, bool)
    pos, neg = score[label], score[~label]
    if len(pos) == 0 or len(neg) == 0:
        return float("nan")
    ranks = np.argsort(np.argsort(np.concatenate([pos, neg]))) + 1
    return float((ranks[:len(pos)].sum() - len(pos) * (len(pos) + 1) / 2) / (len(pos) * len(neg)))
