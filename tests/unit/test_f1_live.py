"""App engine for F1+, with a stand-in for the face pass (synthetic colours, no video)."""

import re

import numpy as np
import pytest
from test_f1_checker import without_pulse
from test_f1_plus import records

from facevitals.apps import hr_web
from facevitals.apps.session import Session
from facevitals.methods.f1_plus import live as f1_live


class FakeFront:
    """Returns prepared records; checks that frames arrive in RGB order."""

    def __init__(self, recs):
        self.recs, self.closed = iter(recs), False

    def process(self, frame):
        assert tuple(frame.rgb[0, 0]) == (3, 2, 1)
        rec = next(self.recs)
        target = None if rec.obs is None else type("T", (), {"landmarks_xy": np.zeros((478, 2))})()
        return type("R", (), {"target": target})(), rec

    def close(self):
        self.closed = True


def run(monkeypatch, recs, seconds):
    front = FakeFront(recs)
    monkeypatch.setattr(f1_live.FrontendStage, "from_config", classmethod(lambda cls, cfg: front))
    s = Session(seconds=seconds, engine=f1_live.F1PlusEngine)
    s.start()
    frame = np.full((4, 4, 3), (1, 2, 3), np.uint8)  # BGR
    for r in recs:
        s.push(r.timestamp_s, frame)
        assert s.hr is None
        if s.state != "recording":
            break
    s.process()
    return s, front


def test_final_and_live_values(monkeypatch):
    s, front = run(monkeypatch, records(72, seconds=26), 25.0)
    assert s.hr == pytest.approx(72, abs=1.5) and front.closed and not s.problem
    assert len(s.live) >= 14 and s.live[-1][1] == pytest.approx(72, abs=1.5)
    j = hr_web.result_json(s)
    assert j["hr"] == 72 and len(j["wave"]) == len(j["wave_t"]) > 200 and j["low"] <= 72 <= j["high"]


def test_face_out_of_view_gives_no_number(monkeypatch):
    s, _ = run(monkeypatch, records(72, seconds=26, lost=[(12, 24)]), 25.0)
    assert s.hr is None and "Face out of view" in s.problem


def test_unclear_recording_gives_no_number(monkeypatch):
    s, _ = run(monkeypatch, without_pulse(1, seconds=26), 25.0)
    assert s.hr is None and s.result is None and s.problem == "Not sure, please record again"
    assert s.live  # the small "(not final)" values are not checked
    keys = re.findall(r"^ +\['([^']*)', (?:NONE|')", (hr_web.WEB / "app.js").read_text(), re.MULTILINE)
    assert next(k for k in keys if k in s.problem) == "Not sure"  # the page shows the right reason


def test_browser_app_uses_f1_plus():
    assert hr_web.App(opener=lambda i: None).s.engine is f1_live.F1PlusEngine
