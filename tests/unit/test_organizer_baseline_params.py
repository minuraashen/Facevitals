"""Consistency checks on the statically extracted organizer B0 parameters (no unpickling)."""

import json
from pathlib import Path

import numpy as np

PARAMS = Path(__file__).resolve().parents[2] / "baselines/organizer_spo2/hybrid_model_params.json"


def test_scale_is_sqrt_var():
    p = json.loads(PARAMS.read_text())
    np.testing.assert_allclose(np.sqrt(p["scaler_var"]), p["scaler_scale"], rtol=1e-12)


def test_feature_at_training_mean_predicts_intercept():
    p = json.loads(PARAMS.read_text())
    z = (np.array(p["scaler_mean"]) - p["scaler_mean"]) / np.array(p["scaler_scale"])
    assert float(p["intercept"] + np.dot(p["coef"], z)) == p["intercept"]
