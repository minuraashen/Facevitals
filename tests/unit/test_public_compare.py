"""D89/D90 helpers (synthetic numbers only)."""

import numpy as np

from facevitals.benchmarks.public_compare import constant_logo, shuffled_label_test, subset
from facevitals.contracts import RoiId, RoiObservation
from facevitals.runtime.pipeline import FrameRecord


def test_constant_never_sees_the_scored_group():
    ref, group = np.array([60.0, 60.0, 100.0, 110.0]), np.array(["a", "a", "b", "c"])
    assert constant_logo(ref, group).tolist() == [105.0, 105.0, 60.0, 60.0]


def test_shuffled_labels_separate_signal_from_noise():
    rng = np.random.default_rng(1)
    ref = rng.uniform(55, 120, 60)
    assert shuffled_label_test(ref + rng.normal(0, 2, 60), ref, 500)["p"] < 0.01
    assert shuffled_label_test(np.full(60, 95.0), ref, 500)["p"] == 1.0


def test_subset_keeps_raw_values_and_order():
    ids = (RoiId.FOREHEAD, RoiId.LEFT_CHEEK, RoiId.FULL_SKIN)
    mean = np.arange(9.0).reshape(3, 3) + 10
    obs = RoiObservation(1, 0.0, 0, ids, mean, np.ones((3, 3)), np.full(3, 99), np.ones(3), np.ones(3, bool), 0.0)
    recs = [FrameRecord(0.0, 0, 1, 0, "locked", obs), FrameRecord(0.1, 1, None, 0, "none", None)]
    out = subset(recs, ("full_skin",))
    assert out[0].obs.roi_ids == (RoiId.FULL_SKIN,) and np.array_equal(out[0].obs.mean_rgb[0], mean[2])
    assert out[1].obs is None
