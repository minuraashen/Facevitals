"""Capture-check detectors on synthetic ROI traces (mathematical checks only)."""

import numpy as np

from facevitals.benchmarks.round1.capture_check import _common_jumps, _hit_share, kf_targets


def test_common_jump_needs_all_rois_same_sign_and_low_motion():
    rng = np.random.default_rng(0)
    d = rng.normal(0, 1e-3, size=(500, 3))
    d[100] = [0.02, 0.02, 0.02]     # exposure step in all ROIs
    d[200] = [0.02, -0.02, 0.02]    # opposite signs: not common-mode
    d[300] = [0.02, 0.0, 0.0]       # one ROI only
    d[400] = [0.02, 0.02, 0.02]     # all ROIs, but face moving
    low = np.ones(500, bool)
    low[400] = False
    assert np.flatnonzero(_common_jumps(d, low)).tolist() == [100]


def test_keyframe_targets_and_hit_share():
    assert kf_targets(60.0) == [60.0, 120.0]
    assert kf_targets(30.0) == [60.0]
    assert _hit_share(np.array([59.0, 61.5, 80.0, 121.0]), [60.0, 120.0]) == 0.75
