"""V4 runtime (D38): pooled ROI in the extractor, failure / reset states, no look-ahead.

Synthetic frames and signals only; real-video parity is measured by benchmarks.runtime_parity.
"""

import dataclasses

import numpy as np

from facevitals.contracts import Frame, RoiId, RoiObservation, Validity
from facevitals.roi import RoiExtractor
from facevitals.roi.extract import pool_stats
from facevitals.runtime import FrameRecord, SignalStage, load_config

V4 = "configs/deployment/round1_classical_v4.yaml"
R0 = "configs/deployment/round1_classical.yaml"


def _frame(rgb):
    return Frame(rgb=rgb, timestamp_s=0.0, sequence_id=0, source_id="synthetic")


def test_v4_config_differs_from_r0_only_in_roi_and_version():
    a, b = load_config(R0), load_config(V4)
    assert {k for k in a if a[k] != b[k]} == {"roi", "config_version"}
    assert b["roi"]["ids"] == ["patch_pooled"] and len(b["roi"]["pools"]["patch_pooled"]) == 21


def test_extractor_pool_equals_union_mean_and_needs_every_component():
    rng = np.random.default_rng(0)
    rgb = rng.integers(20, 230, (60, 80, 3), dtype=np.uint8)
    polys = {"patch_00": np.array([[0, 0], [40, 0], [40, 30], [0, 30]], float),
             "patch_01": np.array([[40, 0], [80, 0], [80, 30], [40, 30]], float)}
    ex = RoiExtractor(["patch_pooled"], pools={"patch_pooled": ["patch_00", "patch_01"]})
    o = ex.extract(_frame(rgb), 1, polys)
    union = rgb[:30, :80].reshape(-1, 3).astype(float)
    assert o.valid[0] and o.valid_pixel_count[0] == 2400
    assert np.allclose(o.mean_rgb[0], union.mean(0)) and np.allclose(o.spatial_std_rgb[0], union.std(0))
    # one component outside the frame -> the pooled ROI is invalid (NaN), never a partial pool
    polys["patch_01"] = np.array([[200, 200], [240, 200], [240, 230], [200, 230]], float)
    o = ex.extract(_frame(rgb), 1, polys)
    assert not o.valid[0] and np.all(np.isnan(o.mean_rgb[0]))
    assert not ex.extract(_frame(rgb), 1, None).valid[0]  # no landmarks


def test_pool_stats_matches_benchmark_projection():
    from facevitals.benchmarks.round1.hr_spatial import project

    ids = tuple(RoiId(f"patch_{i:02d}") for i in range(3))
    rng = np.random.default_rng(1)
    m, s = rng.uniform(50, 200, (3, 3)), rng.uniform(1, 5, (3, 3))
    c, v = np.array([100, 250, 60]), np.ones(3)
    obs = RoiObservation(1, 0.0, 0, ids, m, s, c, v, np.ones(3, bool))
    p = project(obs, [("patch_pooled", [r.value for r in ids])])
    q = pool_stats(m, s, c, v, np.ones(3, bool))
    assert np.allclose(p.mean_rgb[0], q[0]) and np.allclose(p.spatial_std_rgb[0], q[1]) and p.valid_pixel_count[0] == q[2]


F_HZ, FPS = 1.3, 30.0


def _rec(t, i, epoch=0, valid=True):
    p = np.sin(2 * np.pi * F_HZ * t)
    rgb = np.array([150 + 0.3 * p, 100 + 0.8 * p, 80 + 0.2 * p]) if valid else np.full(3, np.nan)
    obs = RoiObservation(1, t, i, (RoiId("patch_pooled"),), rgb[None], np.ones((1, 3)), np.array([5000]),
                         np.ones(1), np.array([valid]))
    return FrameRecord(t, i, 1, epoch, "locked", obs)


def _run(recs):
    return list(SignalStage.from_config(load_config(V4)).replay(recs))


def test_v4_stage_recovers_a_pulse_and_has_no_look_ahead():
    recs = [_rec(i / FPS, i) for i in range(int(25 * FPS))]
    full = _run(recs)
    ok = [u for u in full if u.results["chrom"].validity is Validity.OK]
    assert ok and all(abs(u.results["chrom"].value - 78) < 1.5 for u in ok)
    cut = int(18 * FPS)
    part = _run(recs[:cut])
    early = [u for u in full if u.output_timestamp_s <= recs[cut - 1].timestamp_s]
    assert len(part) == len(early)
    for a, b in zip(part, early, strict=True):  # outputs up to t never depend on frames after t
        assert a.output_timestamp_s == b.output_timestamp_s
        assert a.results["chrom"].value == b.results["chrom"].value


def test_v4_identity_change_long_gap_and_invalid_pool_reset_or_invalidate():
    t = [i / FPS for i in range(int(25 * FPS))]
    # identity change (new target epoch) at 15 s: the buffer restarts, no value until a new full window
    us = _run([_rec(x, i, epoch=int(x >= 15)) for i, x in enumerate(t)])
    after = [u for u in us if 15 <= u.output_timestamp_s < 24.5]
    assert after and all(u.results["chrom"].value is None for u in after)
    # a 2 s hole in time (> max_gap_s): reset, values only after a new full window
    recs = [_rec(x, i) for i, x in enumerate(t) if not 12 <= x < 14]
    us = _run(recs)
    assert all(u.results["chrom"].value is None for u in us if 14 <= u.output_timestamp_s < 23.5)
    # pooled ROI invalid for 2 s (a patch lost): no value is carried forward across the hole
    recs = [_rec(x, i, valid=not 12 <= x < 14) for i, x in enumerate(t)]
    us = _run(recs)
    assert all(u.results["chrom"].value is None for u in us if 13 <= u.output_timestamp_s < 14)
    assert dataclasses.is_dataclass(us[0])
