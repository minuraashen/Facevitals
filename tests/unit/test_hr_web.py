"""Browser app: states sent to the page, camera handling, and refusal of other websites. No real camera."""

import http.client
import json
from functools import partial

import numpy as np
import pytest
from test_hr_v3 import FakeEngine, traces

from facevitals.apps import hr_web
from facevitals.apps.session import Session


class FakeCamera:
    def __init__(self, frames=10**6):
        self.frames, self.released = frames, False

    def read(self):
        self.frames -= 1
        return self.frames >= 0, np.zeros((480, 640, 3), np.uint8)

    def release(self):
        self.released = True


@pytest.fixture
def clock(monkeypatch):
    now = [100.0]

    def tick():
        now[0] += 0.1
        return now[0]

    monkeypatch.setattr(hr_web.time, "perf_counter", tick)


def make(cameras=(0,), face_frac=1.0, frames=10**6, **kw):
    opened = []

    def opener(i):
        if i not in cameras:
            return None
        opened.append(FakeCamera(frames))
        return opened[-1]

    s = Session(seconds=25.0, engine=partial(FakeEngine, traces(72), face_frac))
    return hr_web.App(seconds=25.0, session=s, opener=opener, **kw), opened


def record(app):
    app.step()
    app.commands.put("start")
    app.step()
    seen = []
    while app.state()["state"] == "recording":
        seen.append(app.state())
        app.step()
    return seen


def test_final_value_only_after_the_recording_and_camera_is_released(clock):
    app, opened = make()
    seen = record(app)
    assert len(seen) > 200 and all(x["result"] is None for x in seen)
    st = app.state()
    assert st["state"] == "done" and abs(st["result"]["hr"] - 72) <= 1
    assert len(st["result"]["wave"]) == len(st["result"]["wave_t"]) > 100
    json.dumps(st, allow_nan=False)
    app.step()
    assert opened[0].released and not app.state()["camera_on"]
    app.commands.put("cancel")  # "Measure again"
    app.step()
    assert app.state()["state"] == "ready" and app.state()["result"] is None and app.state()["camera_on"]


def test_failed_recording_has_a_reason_and_no_number(clock):
    app, _ = make(face_frac=0.5)
    record(app)
    st = app.state()
    assert st["state"] == "done" and st["result"] is None and "Face out of view" in st["problem"]


def test_camera_stopping_mid_recording_gives_no_result(clock):
    app, _ = make(frames=150)
    record(app)
    st = app.state()
    assert st["state"] == "ready" and st["result"] is None and "stopped" in st["error"]


def test_cancel_closes_the_engine(clock):
    app, _ = make()
    app.step()
    app.command("start")
    engine = app.s.eng
    app.command("cancel")
    assert engine.closed and app.s.state == "ready"


def test_change_camera_skips_missing_ones(clock):
    app, opened = make(cameras=(0, 2))
    app.step()
    app.command("camera")
    assert app.camera == 2 and opened[0].released
    app.command("camera")
    assert app.camera == 0
    app.command("start")
    app.command("camera")  # not while recording
    assert app.camera == 0 and app.s.state == "recording"
    app.s.close()


def test_missing_camera_is_reported_and_can_be_retried(clock):
    cams = []
    app, _ = make(cameras=cams)
    app.step()
    assert "could not be opened" in app.state()["error"]
    app.command("start")
    assert app.s.state == "ready"
    cams.append(0)
    app.command("retry")
    app.step()
    assert app.state()["camera_on"] and not app.state()["error"]


def test_camera_is_released_when_the_page_is_closed(clock):
    app, opened = make()
    app.step()
    app.command("start")
    app.last_seen -= hr_web.IDLE_S + 1
    app.step()
    assert opened[0].released and app.s.state == "ready"


def test_server_answers_only_its_own_page():
    app, _ = make()
    server = hr_web.serve(app, 0)
    port = server.server_address[1]
    assert server.server_address[0] == "127.0.0.1"

    def ask(method, path, **headers):
        c = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
        c.request(method, path, headers={k.replace("_", "-"): v for k, v in headers.items()})
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, body

    try:
        for path in hr_web.FILES:
            assert ask("GET", path)[0] == 200
        assert json.loads(ask("GET", "/api/state")[1])["state"] == "ready"
        assert ask("GET", "/../hr_app.py")[0] == 404
        assert ask("GET", "/api/state", Host="evil.example")[0] == 403
        assert ask("GET", "/preview", Sec_Fetch_Site="cross-site")[0] == 403
        assert ask("POST", "/api/start")[0] == 403  # no custom header
        assert ask("POST", "/api/other", X_FaceVitals="1")[0] == 403
        assert app.commands.empty()
        assert ask("POST", "/api/start", X_FaceVitals="1")[0] == 202 and app.commands.get() == "start"
    finally:
        server.shutdown()
        server.server_close()
