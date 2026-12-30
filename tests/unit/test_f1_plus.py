"""F1+ (D96) on synthetic colour signals only."""

import numpy as np
import pytest

from facevitals.contracts import RoiId, RoiObservation
from facevitals.methods.f1_plus.core import (
    GRID,
    TOO_MUCH,
    blend,
    estimate_f1_plus,
)
from facevitals.methods.f1_plus.step1 import F1PlusStep1, estimate_f1_plus_step1, step1_background
from facevitals.runtime.pipeline import FrameRecord


def records(bpm, seconds=30.0, fps=30.0, lost=(), noise=0.05):
    rng, out = np.random.default_rng(0), []
    for i in range(int(seconds * fps)):
        t = i / fps
        s = np.sin(2 * np.pi * bpm / 60 * t)
        rgb = np.array([[150 + 0.3 * s, 110 + 0.8 * s, 90 + 0.5 * s]]) + rng.normal(0, noise, (1, 3))
        gone = any(a <= t < b for a, b in lost)
        obs = None if gone else RoiObservation(1, t, i, (RoiId.FULL_SKIN,), rgb, np.ones((1, 3)), np.array([5000]),
                                               np.ones(1), np.ones(1, bool), 0.0)
        out.append(FrameRecord(t, i, None if gone else 1, 0, "lost" if gone else "locked", obs))
    return out


@pytest.mark.parametrize("bpm", [55, 72, 110, 150])
def test_recovers_known_rate(bpm):
    r = estimate_f1_plus(records(bpm))
    assert r.hr == pytest.approx(bpm, abs=1.5) and r.t[0] >= 9.9


def test_too_short_gives_no_result():
    assert estimate_f1_plus(records(72, seconds=8)).hr is None


def test_lost_face_is_not_bridged():
    r = estimate_f1_plus(records(72, seconds=40, lost=[(14, 18)]))
    assert not ((r.t > 14.5) & (r.t < 27.5)).any() and r.hr == pytest.approx(72, abs=1.5)


def test_blend_prefers_the_peak_both_methods_share():
    def p(*peaks):
        x = sum(a * np.exp(-0.5 * ((GRID - b) / 3) ** 2) for a, b in peaks) + 1e-6
        return x / x.sum()

    out = blend({"chrom": p((1.0, 60), (0.8, 90)), "pos": p((1.0, 90))})
    assert GRID[np.argmax(out)] == 90 and out.sum() == pytest.approx(1)


def moving(bpm, shake_bpm, size, leak=0.0):
    """Records plus movement rows: head swings by ``size`` eye distances; ``leak`` of it gets into the skin colour."""
    recs, rng = records(bpm), np.random.default_rng(1)
    t = np.array([r.timestamp_s for r in recs])
    s = np.sin(2 * np.pi * shake_bpm / 60 * t + 0.7)
    move = np.full((t.size, 14), np.nan)
    move[:, 9:14] = np.array([320, 240, 60, 0.0, 0.0]) + rng.normal(0, 1e-3, (t.size, 5)) * [60, 60, 60, 1, 1]
    move[:, 9] += size * 60 * s
    out = []
    for r, v in zip(recs, s, strict=True):
        o = r.obs
        rgb = o.mean_rgb + leak * v * np.array([[0.3, 0.8, 0.5]])  # pulse-like colour: CHROM and POS cannot cancel it
        o = RoiObservation(1, o.timestamp_s, o.sequence_id, o.roi_ids, rgb, o.spatial_std_rgb, o.valid_pixel_count,
                           o.visibility, o.valid, 0.0)
        out.append(FrameRecord(r.timestamp_s, r.sequence_id, 1, 0, "locked", o))
    return out, move


def test_still_recording_is_identical_to_v1_0():
    recs, move = moving(72, 100, 0.0)
    a, b = estimate_f1_plus(recs), estimate_f1_plus(recs, move=move)
    assert b.cleaned == b.skipped == 0 and a.hr == b.hr and np.array_equal(a.track, b.track)


def test_rhythmic_shake_is_removed():
    recs, move = moving(72, 110, 0.05, leak=2.0)
    assert estimate_f1_plus(recs).hr == pytest.approx(110, abs=2)  # v1.0 follows the shake
    r = estimate_f1_plus(recs, move=move)
    assert r.cleaned > 0 and r.hr == pytest.approx(72, abs=2)


def test_too_much_movement_gives_no_result():
    recs, move = moving(72, 110, 4 * TOO_MUCH)
    r = estimate_f1_plus(recs, move=move)
    assert r.hr is None and r.reason == "too_much_movement"


def test_move_rows_must_match_records():
    recs, move = moving(72, 110, 0.0)
    with pytest.raises(ValueError, match="one row per"):
        estimate_f1_plus(recs, move=move[:-1])


@pytest.mark.parametrize("bpm", [55, 110, 150])
def test_step1_recovers_known_rate_and_uses_a_valid_pattern(bpm):
    b, beta = step1_background()
    assert b.shape == GRID.shape and (b > 0).all() and b.sum() == pytest.approx(1) and beta == 0.25
    assert estimate_f1_plus_step1(records(bpm)).hr == pytest.approx(bpm, abs=1.5)


def test_frame_by_frame_equals_whole_recording():
    recs, f, seen = records(72, seconds=20), F1PlusStep1(), []
    for r in recs:
        if f.push(r):
            seen.append(f.result().hr)
    whole = estimate_f1_plus_step1(recs)
    assert len(seen) == len(whole.t) > 5 and f.result().hr == whole.hr
    assert np.array_equal(f.result().track, whole.track)
