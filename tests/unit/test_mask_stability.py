"""D67 diagnostic geometry: similarity fit and same-image counterfactual (synthetic only)."""

import numpy as np

from facevitals.benchmarks.round1.mask_stability import frame_step, similarity


def test_similarity_recovers_transform():
    rng = np.random.default_rng(0)
    src = rng.uniform(100, 300, (478, 2))
    a = np.deg2rad(5.0)
    r = 1.1 * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    dst = src @ r.T + [7.0, -3.0]
    m, res = similarity(src, dst)
    assert np.allclose(m[:, :2], r, atol=1e-9) and np.allclose(m[:, 2], [7.0, -3.0], atol=1e-6)
    assert res < 1e-9


def _face_points():
    """478 points on a circle-ish layout: oval from a ring, inner rings for cut-outs (all indices covered)."""
    from facevitals.roi.full_skin import FACE_OVAL

    rng = np.random.default_rng(1)
    pts = np.column_stack([rng.uniform(280, 360, 478), rng.uniform(200, 280, 478)])
    th = np.linspace(0, 2 * np.pi, len(FACE_OVAL), endpoint=False)
    pts[list(FACE_OVAL)] = np.column_stack([320 + 100 * np.cos(th), 240 + 130 * np.sin(th)])
    return pts


def test_static_frame_has_no_turnover_and_zero_delta():
    img = np.full((480, 640, 3), 120, np.uint8)
    img[..., 0] = 170
    pts = _face_points()
    _, state = frame_step(img, pts, None)
    row, _ = frame_step(img, pts, state)
    assert row["f1_enter"] == 0.0 and row["f1_leave"] == 0.0
    assert np.allclose(row["delta"], 0.0) and row["align_rms_px"] < 1e-9
