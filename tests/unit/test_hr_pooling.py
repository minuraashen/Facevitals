"""Experiment 2B scoring helpers (synthetic tables only)."""

import numpy as np
import pandas as pd

from facevitals.benchmarks.round1.hr_pooling import candidate_structure, evaluate
from facevitals.benchmarks.round1.roi_placement_audit import frame_audit


def _per(n=40, seed=0):
    rng = np.random.default_rng(seed)
    ref = rng.uniform(60, 110, n)
    d = {"clip_id": [f"c{i}" for i in range(n)], "group_id": [f"g{i // 2}" for i in range(n)], "ref": ref,
         "task": ["Resting"] * n}
    for v, noise in (("R0", 10), ("V1", 6), ("V4", 2)):
        for c in ("chrom", "pos", "pos_gated"):
            d[f"{v}|{c}"] = ref + rng.normal(0, noise, n)
    per = pd.DataFrame(d)
    per.loc[0, "V4|chrom"] = np.nan  # R0-V4 population drops clip 0; V1 population keeps it
    return per


def test_populations_and_constant_follow_the_exact_clips():
    m, dec = evaluate(_per(), const=84.0, n_boot=200, seed=1)
    ch = m[m.method == "chrom"].set_index(["population", "variant"])
    assert ch.loc[("all", "R0"), "clips"] == 39 and ch.loc[("r0_v1", "V1"), "clips"] == 40
    assert ch.loc[("r0_v4", "V4"), "const_mae_same_clips"] != ch.loc[("r0_v1", "V1"), "const_mae_same_clips"]
    assert ch.loc[("r0_v4", "V4"), "groups"] == 20  # bootstrap unit is the group
    assert dec["chrom|r0_v4"]["chosen"] == "V4"


def test_candidate_structure_excess_over_decoys():
    spec = pd.DataFrame({"variant": "V4", "method": "chrom", "ref_rank": [1, 1, 2, 0],
                         "decoy_top1": [0.25] * 4, "decoy_top3": [0.5] * 4})
    r = candidate_structure(spec).iloc[0]
    assert r.ref_top1 == 0.5 and np.isclose(r.top1_excess, 0.25) and np.isclose(r.top3_excess, 0.25)


def test_frame_audit_pool_is_exact_and_flags_features():
    import cv2

    from facevitals.vision.landmarks import MP_LEFT_EYE, MP_MOUTH, MP_RIGHT_EYE

    pts = np.zeros((478, 2))
    pts[:] = [300, 300]
    # a crude frontal "mesh": anchors + oval; other points at the centre
    pts[list(MP_RIGHT_EYE)] = [[250, 280], [270, 280]]
    pts[list(MP_LEFT_EYE)] = [[330, 280], [350, 280]]
    pts[list(MP_MOUTH)] = [[300, 360], [300, 362]]
    from facevitals.benchmarks.round1.roi_placement_audit import MP_OVAL
    ang = np.linspace(0, 2 * np.pi, len(MP_OVAL), endpoint=False)
    pts[list(MP_OVAL)] = np.c_[300 + 110 * np.cos(ang), 300 + 150 * np.sin(ang)]
    pts[1] = [300, 320]
    rgb = np.full((600, 600, 3), (180, 120, 100), np.uint8)
    cv2.rectangle(rgb, (0, 0), (599, 150), (20, 20, 20), -1)  # dark "hair" band
    rows = frame_audit(rgb, pts, "mediapipe_478")
    pc = next(r for r in rows if r["region"] == "_pool_check")
    assert pc["multi_cover_px"] == 0 and pc["pool_vs_union_max_abs"] < 1e-6
    assert all(r["px"] > 0 for r in rows if r["region"].startswith("patch"))


def test_v4m_drops_exactly_the_top_forehead_row():
    from facevitals.benchmarks.round1.hr_pooling import CANDS

    v4, v4m = CANDS["V4"][0][1], CANDS["V4m"][0][1]
    assert set(v4) - set(v4m) == {"patch_00", "patch_01", "patch_02"} and len(v4m) == 18
