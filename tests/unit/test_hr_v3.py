"""HR v3 port (D90): back end on synthetic traces, frozen settings, app states. No camera, no window."""

import json
from functools import partial

import numpy as np
import pytest

from facevitals.apps.hr_app import H, Session, W, render
from facevitals.methods.hr_v3.hr import estimate
from facevitals.methods.hr_v3.pipeline import load_config
from facevitals.methods.hr_v3.roi import ALL_NAMES, REF_NAMES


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


class FakeEngine:
    """Stands in for the camera analysis: returns prepared traces at the end."""

    def __init__(self, tr, face_frac=1.0):
        self.tr = tr | {"rgb": tr["rgb"].copy()}
        self.tr["rgb"][int(face_frac * len(tr["t"])):] = np.nan  # no face from here on
        self.res, self.emitted, self.closed = None, [], False

    def close(self):
        self.closed = True

    def push(self, t, frame):
        self.emitted.append((t, frame, np.full((478, 2), 100.0), None))

    def maybe_update(self):
        return False

    def finish(self):
        return estimate(self.tr, load_config().back), self.tr


def record(tr, seconds=25.0, face_frac=1.0) -> Session:
    s = Session(seconds=seconds, engine=partial(FakeEngine, tr, face_frac))
    s.start()
    frame = np.zeros((480, 640, 3), np.uint8)
    for t in np.arange(0, seconds + 1, 0.1):
        assert s.hr is None  # nothing final before the recording is complete and processed
        s.push(100 + t, frame)
        if s.state != "recording":
            break
    assert s.state == "processing" and s.hr is None and abs(s.elapsed - seconds) < 0.11
    s.process()
    return s


def test_final_rate_only_after_recording_and_processing():
    s = record(traces(72))
    assert s.state == "done" and abs(s.hr - 72) <= 1.5 and not s.problem
    s.start()  # measuring again must not carry the old result over
    assert s.state == "recording" and s.hr is None and s.result is None and s.live == []
    first = s.eng
    s.start()  # restarting mid-recording must close the old engine (MediaPipe hangs otherwise)
    assert first.closed and s.eng is not first
    second = s.eng
    s.close()
    assert second.closed and s.eng is None


@pytest.mark.parametrize(("tr", "frac", "problem"), [
    (traces(72), 0.7, "Face out of view"), (traces(72, seconds=6), 1.0, "too short"), (traces(72, fs=7), 1.0, "too slow")])
def test_bad_recordings_give_no_rate(tr, frac, problem):
    s = record(tr, face_frac=frac)
    assert s.hr is None and problem in s.problem


def test_live_value_disappears_when_stale_or_face_lost():
    s = Session(engine=partial(FakeEngine, traces(72)))
    s.start()
    s.elapsed, s.last_face, s.live = 12.0, 12.0, [(11.5, 72.0)]
    assert s.live_hr == 72.0
    s.last_face = 10.0
    assert s.live_hr is None
    s.elapsed, s.last_face = 15.0, 15.0
    assert s.live_hr is None


def test_every_screen_renders_and_differs():
    frame = np.zeros((480, 640, 3), np.uint8)
    done, bad = record(traces(72)), record(traces(72), face_frac=0.5)
    rec = Session(engine=partial(FakeEngine, traces(72)))
    rec.start()
    imgs = [render(x, frame, np.full((478, 2), 100.0), True) for x in (Session(), rec, Session(state="processing"), done, bad)]
    assert all(i.shape == (H, W, 3) for i in imgs)
    assert len({i.tobytes() for i in imgs}) == len(imgs)
