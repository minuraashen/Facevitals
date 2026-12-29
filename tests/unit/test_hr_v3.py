"""HR v3 port (D90): back end on synthetic traces, frozen settings, app states. No camera, no window."""

import json

import numpy as np
import pytest

from facevitals.apps.hr_app import H, W, render, status
from facevitals.hr_v3.hr import estimate
from facevitals.hr_v3.pipeline import load_config
from facevitals.hr_v3.roi import ALL_NAMES, REF_NAMES


def traces(bpm: float, fs: float = 30.0, seconds: float = 25.0, artefact_bpm: float | None = None) -> dict:
    """RGB means with a small synthetic pulse on skin; an optional stronger flicker on skin and background."""
    rng = np.random.default_rng(3)
    t = np.arange(int(fs * seconds)) / fs
    rgb = np.tile([150.0, 105.0, 85.0], (t.size, len(ALL_NAMES), 1))
    pulse = np.sin(2 * np.pi * bpm / 60 * t)[:, None, None] * np.array([0.3, 0.8, 0.5]) * 0.6
    skin = [i for i, n in enumerate(ALL_NAMES) if n not in REF_NAMES]
    rgb[:, skin] += pulse
    if artefact_bpm:
        rgb += np.sin(2 * np.pi * artefact_bpm / 60 * t)[:, None, None] * np.array([1.5, 3.0, 1.0])
    rgb += rng.normal(0, 0.03, rgb.shape)
    motion = np.column_stack([np.full(t.size, 320.0), np.full(t.size, 240.0), np.full(t.size, 90.0), np.zeros(t.size)])
    return {"t": t, "rgb": rgb, "motion": motion + rng.normal(0, 1e-3, motion.shape), "meta": {}}


@pytest.mark.parametrize("fs", [10.0, 30.0])
@pytest.mark.parametrize("bpm", [50, 72, 110, 160])
def test_recovers_known_rate(bpm, fs):
    res = estimate(traces(bpm, fs), load_config().back)
    assert abs(res.clip_hr_raw - bpm) <= 1.5
    assert np.all(np.abs(res.hr - bpm) <= 3)


def test_background_flicker_is_regressed_out():
    res = estimate(traces(72, artefact_bpm=120), load_config().back)
    assert abs(res.clip_hr_raw - 72) <= 2


def test_no_face_gives_no_result():
    tr = traces(72)
    tr["rgb"][60:] = np.nan  # face seen for 2 s only
    assert estimate(tr, load_config().back) is None


def test_settings_are_frozen_and_have_no_prior(tmp_path):
    cfg = load_config()
    assert (cfg.back.win_s, cfg.back.skin_floor, cfg.back.fusion, cfg.back.prior_gamma) == (8.0, 0.7, "geo", 0.0)
    bad = tmp_path / "c.json"
    bad.write_text(json.dumps({"backend": {"prior_gamma": 0.5}}))
    with pytest.raises(ValueError, match="prior"):
        load_config(bad)


def test_app_never_shows_a_rate_without_a_face():
    assert status(0, 5.0, 72.0)[0] == "--"
    assert status(4.0, 0.0, None)[0] == "--"
    assert status(0, 0.0, None)[0] == "--"
    assert status(0, 0.1, 72.4)[0] == "72"


def test_app_renders_empty_and_filled():
    res = estimate(traces(72), load_config().back)
    frame = np.zeros((480, 640, 3), np.uint8)
    a = render(None, None, "--", "x", None, [], "f")
    b = render(frame, np.full((478, 2), 100.0), "72", "x", res, [(9.0, 72.0), (10.0, 73.0)], "f", True)
    assert a.shape == b.shape == (H, W, 3) and not np.array_equal(a, b)
