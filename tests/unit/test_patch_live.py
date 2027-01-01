"""Patch network in the app (D115): the network without PyTorch, and the engine, with a made-up face (no real video)."""

from types import SimpleNamespace

import numpy as np
import pytest
from test_f1_plus import records

from facevitals.apps import hr_web
from facevitals.apps.session import Session, slowest_fps
from facevitals.methods.patch_net import core, live

MODEL = pytest.mark.skipif(not core.FILE.is_file(), reason="the trained network is not in Git")
PULSE = np.array([0.33, 0.77, 0.53]) / 77  # size of a pulse in red, green and blue: 1 percent in green
H, W = 120, 160


def landmarks():
    """478 points on an oval, with the eye and mouth corners where the network expects them."""
    a = np.linspace(0, 2 * np.pi, 478, endpoint=False)
    points = np.column_stack([80 + 28 * np.cos(a), 60 + 36 * np.sin(a)])
    points[list(core.POINTS)] = core.PLACES * 54 + (53, 33)
    points[1] = (80, 62)  # nose
    return points


class Face:
    """Stands in for the camera and the face pass: a face colour that changes with the pulse, camera noise, a still room."""

    def __init__(self, bpm=72, seconds=31.0, fps=30.0, lost=(), person=lambda t: 1, size=1.0):
        self.t = np.arange(int(seconds * fps)) / fps
        self.recs, self.person, self.closed = records(bpm, seconds, fps, lost), person, False
        rng, self.i = np.random.default_rng(1), 0
        self.noise = rng.normal(0, 1.5, (H + 20, W + 20, 3))
        self.shift = rng.integers(0, 20, (self.t.size, 2))
        self.beat = size * np.sin(2 * np.pi * bpm / 60 * self.t)
        self.mask = np.zeros((H, W, 1))
        self.mask[20:100, 48:112] = 1

    def frame(self, i):
        y, x = self.shift[i]
        rgb = 110 + self.mask * 40 * np.array([1, 0.2, 0]) + self.noise[y : y + H, x : x + W]
        return np.clip(np.rint(rgb * (1 + self.mask * self.beat[i] * PULSE)), 0, 255).astype(np.uint8)[:, :, ::-1]

    def process(self, frame):
        rec, t = self.recs[self.i], self.t[self.i]
        self.i += 1
        target = None if rec.obs is None else SimpleNamespace(landmarks_xy=landmarks())
        return SimpleNamespace(target=target, target_epoch=self.person(t)), rec

    def close(self):
        self.closed = True


def record(monkeypatch, face, seconds=30.0):
    monkeypatch.setattr(live.FrontendStage, "from_config", classmethod(lambda cls, cfg: face))
    s = Session(seconds=seconds, engine=live.PatchNetEngine)
    s.start()
    for i, t in enumerate(face.t):
        s.push(t, face.frame(i))
        assert s.hr is None
        if s.state != "recording":
            break
    s.process()
    return s


@pytest.fixture
def stand_in(monkeypatch):
    """Instead of the trained network: remembers what it was asked and always finds 60 bpm."""
    asked = []

    class Net:
        def __call__(self, t, rows):
            asked.append((t, rows))
            return core.PatchResult(60.0, np.arange(10.0, 31), np.full(21, 60.0), 0.9, True, np.arange(450) / 15, np.zeros(450))

    monkeypatch.setattr(live, "PatchHR", Net)
    return asked


def test_network_without_pytorch_gives_the_same():
    torch = pytest.importorskip("torch")
    from facevitals.methods.patch_net.net import PatchNet

    torch.manual_seed(3)
    net = PatchNet().eval()
    with torch.no_grad():
        net.place.normal_()
    rng = np.random.default_rng(0)
    x = np.concatenate([rng.normal(100, 0.4, (117, core.T)), rng.normal(300, 1, (3, core.T)), rng.normal(0, 0.01, (2, core.T))]).astype(np.float32)
    with torch.no_grad():
        wave, scores = (v[0].numpy() for v in net(torch.from_numpy(x)[None]))
    mine = core.Network({k: v.numpy() for k, v in net.state_dict().items()})(x)
    assert np.allclose(mine[0], wave, atol=1e-4) and np.allclose(mine[1], scores, atol=1e-3)


def test_recording_is_cut_as_in_training():
    torch = pytest.importorskip("torch")
    from facevitals.methods.patch_net.net import cut

    x = np.random.default_rng(0).normal(size=(1400, core.COLUMNS)).astype(np.float32)
    for start in (0.0, 10.0, 20.0):  # the last one is 3 s short: the last sample is held
        a = cut(torch.from_numpy(x)[None], torch.tensor([1400]), torch.tensor([0]), torch.tensor([start]), torch.ones(1))[0].numpy()
        assert np.allclose(core.piece(x, start), a, atol=1e-5)


@MODEL
def test_final_heart_rate_of_the_trained_network(monkeypatch):
    face = Face(72)
    s = record(monkeypatch, face)
    assert s.hr == pytest.approx(72, abs=1) and face.closed and not s.problem and s.result.how_sure > 0.425
    assert len(s.live) >= 14  # small values of F1+ while recording
    j = hr_web.result_json(s)
    assert j["hr"] == 72 and len(j["wave"]) == len(j["wave_t"]) > 590 and j["low"] <= 72 <= j["high"]


@MODEL
@pytest.mark.parametrize("bpm", [50, 130])
def test_slow_and_fast_hearts(monkeypatch, bpm):
    assert record(monkeypatch, Face(bpm)).hr == pytest.approx(bpm, abs=1)


@MODEL
def test_face_without_a_pulse_gives_no_number(monkeypatch):
    s = record(monkeypatch, Face(72, size=0.0))
    assert s.hr is None and s.result is None and s.problem == "Not sure, please record again"


@MODEL
def test_longer_recording_uses_all_of_it(monkeypatch):
    s = record(monkeypatch, Face(95, seconds=51), seconds=50.0)
    assert s.hr == pytest.approx(95, abs=1) and s.result.t[-1] == 50 and len(s.result.t) == 41


def test_another_model_file_is_refused(tmp_path):
    with pytest.raises(FileNotFoundError, match="not in Git"):
        core.PatchHR(tmp_path / "missing.npz")
    np.savez(tmp_path / "other.npz", min_sure=0.5)
    with pytest.raises(ValueError, match="not the tested network"):
        core.PatchHR(tmp_path / "other.npz")


def test_too_short_or_too_little_face_gives_no_number(monkeypatch, stand_in):
    s = record(monkeypatch, Face(seconds=20))
    assert s.hr is None and "too short" in s.problem
    s = record(monkeypatch, Face(lost=[(10, 17)]))
    assert s.hr is None and "Face out of view" in s.problem


@MODEL
def test_camera_with_24_pictures_per_second_works(monkeypatch):
    assert record(monkeypatch, Face(72, fps=24.0)).hr == pytest.approx(72, abs=1)


def test_slow_camera_gives_no_number(monkeypatch, stand_in):
    s = record(monkeypatch, Face(fps=15.0))
    assert s.hr is None and s.result is None and s.problem == "Camera too slow (15 fps)"
    assert record(monkeypatch, Face(fps=20.0)).hr == 60


def test_slowest_part_of_a_recording_counts():
    t = np.concatenate([np.arange(0, 10, 1 / 30), np.arange(10, 25, 1 / 12), np.arange(25, 30.01, 1 / 30)])
    assert t.size / 30 > 20 and slowest_fps(t) == pytest.approx(12, abs=0.3)  # the average alone would not show it
    assert slowest_fps(np.arange(0, 30.01, 1 / 30)) == pytest.approx(30, abs=0.2)
    assert slowest_fps(np.r_[np.arange(0, 9, 1 / 30), np.arange(21, 30, 1 / 30)]) < 1  # the camera hung for 12 s


def test_two_people_are_never_mixed(monkeypatch, stand_in):
    s = record(monkeypatch, Face(person=lambda t: 1 if t < 26 else 2))  # someone else for the last 4 s
    t, rows = stand_in[-1]
    assert s.hr == 60 and np.isfinite(rows[t < 26]).all() and np.isnan(rows[t >= 26]).all()
    s = record(monkeypatch, Face(person=lambda t: 1 if t < 18 else 2))
    assert s.hr is None and "Face out of view" in s.problem


def test_browser_app_uses_the_patch_network():
    assert hr_web.App(opener=lambda i: None).s.engine is live.PatchNetEngine


def test_app_says_when_the_network_is_missing(monkeypatch, capsys, tmp_path):
    monkeypatch.setattr(hr_web, "FILE", tmp_path / "none.npz")
    with pytest.raises(SystemExit):
        hr_web.main(["--no-browser"])
    assert "trained network is missing" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        hr_web.main(["--seconds", "20"])
    assert "between 30 and 120" in capsys.readouterr().err
