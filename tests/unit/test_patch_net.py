"""Patch network (D113): input, artificial pulses, answers and scoring, on made-up signals (no real recordings)."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")

from facevitals.benchmarks import mcd_patch as mp
from facevitals.benchmarks.mcd_pilot import stamps
from facevitals.methods.f1_plus.core import GRID
from facevitals.methods.patch_net import net as pn

PULSE = np.array([0.33, 0.77, 0.53])  # how strongly a pulse shows in red, green and blue


def recording(hr: float, seconds: float, seed: int = 0, noise: float = 0.3) -> np.ndarray:
    """(samples, columns): patch colours with a pulse of ``hr`` bpm (1 percent in green), background and head movement."""
    rng, t = np.random.default_rng(seed), np.arange(round(seconds * pn.RAW) + 1) / pn.RAW
    beat = np.sin(2 * np.pi * hr / 60 * t)[:, None, None] * PULSE / 77
    patch = 120 * (1 + beat * rng.uniform(0.5, 1, (1, pn.PATCHES, 1)) + noise / 100 * rng.normal(size=(t.size, pn.PATCHES, 3)))
    move = np.column_stack([rng.normal(100, 0.1, (t.size, 9)), rng.normal(300, 0.05, (t.size, 2)), rng.normal(80, 0.05, t.size), rng.normal(0, 1e-3, (t.size, 2))])
    return np.column_stack([patch.reshape(t.size, -1), move]).astype(np.float32)


def strength(x: torch.Tensor, hr: float) -> np.ndarray:
    """Size (percent) of the rhythm ``hr`` in every row of a (pieces, rows, T) signal."""
    t = torch.arange(pn.T) / pn.FS
    return 2 * (x * torch.exp(-2j * np.pi * hr / 60 * t)).mean(-1).abs().numpy()


def phase(hr: float, n: int) -> torch.Tensor:
    return torch.tensor(2 * np.pi * hr / 60 * np.arange(n) / pn.FS, dtype=torch.float32)[None]


def test_even_bridges_short_gaps_and_marks_long_ones():
    t = np.arange(0, 10, 1 / 31)
    v = np.column_stack([t] * pn.COLUMNS)
    v[(t > 2) & (t < 2.3)] = np.nan
    v[(t > 5) & (t < 7)] = np.nan
    v[:, -1] = np.nan  # a background patch that was never measured
    x, near = pn.even(t, v, t[-1])
    grid = np.arange(len(x)) / pn.RAW
    assert np.allclose(x[:, 0], np.minimum(grid, t[-1]), atol=1e-3) and not x[:, -1].any()
    assert near[(grid > 2) & (grid < 2.3)].all() and not near[(grid > 5.1) & (grid < 6.9)].any()


def test_cut_plays_a_piece_faster():
    x = torch.arange(3000.0)[None, :, None].repeat(2, 1, 1)
    y = pn.cut(x, torch.tensor([3000, 1000]), torch.tensor([0, 1]), torch.tensor([10.0, 0.0]), torch.tensor([1.0, 1.5]))
    k = np.arange(pn.T)
    assert np.allclose(y[0, 0], 300 + 2 * k + 0.5)  # original speed: every two samples become one
    assert np.allclose(y[1, 0], np.minimum((2 * k + 0.5) * 1.5, 999), atol=0.8)  # faster, and never past the end of the video


def test_an_artificial_pulse_replaces_the_real_one():
    x = torch.from_numpy(recording(72, 30)[: 2 * pn.T].reshape(pn.T, 2, -1).mean(1).T)[None]
    patch = pn.PatchNet.changes(x)[0]
    new = pn.swap_pulse(patch, phase(72, pn.T) + 0.7, phase(131, pn.T), torch.tensor([0.5]))  # the finger pulse comes later
    before, after = strength(patch, 72)[0], strength(new, 72)[0]
    assert np.median(after / before) < 0.1  # the real rhythm is gone
    ratio = strength(new, 131)[0].reshape(-1, 3)[:, 1] / before.reshape(-1, 3)[:, 1]
    assert np.allclose(ratio, 0.5, atol=0.2)  # the new one has the same pattern over the patches, at the size asked for


def test_new_rhythm_has_the_rate_asked_for():
    wanted = torch.tensor([50.0, 160.0])
    new, hr = mp.new_rhythm(torch.cat([phase(70, pn.T), phase(95, pn.T)]), wanted)
    assert torch.allclose(hr, wanted[:, None].expand_as(hr), atol=0.1)
    assert hr.shape == (2, pn.WINDOWS) and new.shape == (2, pn.T)


def test_the_network_is_not_told_which_rate_it_scores():
    """The same spectrum shape at another rate must give the same scores, moved along."""
    torch.manual_seed(0)
    net = pn.PatchNet().eval()

    def layers(x: torch.Tensor) -> torch.Tensor:
        return net.head[2](torch.nn.functional.silu(net.head[1](torch.nn.functional.silu(net.head[0](x)))))

    x = torch.zeros(1, 12, GRID.size)
    x[..., 100:110] = torch.rand(1, 12, 10)
    with torch.no_grad():
        a, b = layers(x), layers(x.roll(60, -1))
    assert torch.allclose(a[..., 60:180], b[..., 120:240], atol=1e-5)


def test_scores_do_not_change_when_the_light_is_brighter():
    torch.manual_seed(0)
    net, x = pn.PatchNet().eval(), torch.from_numpy(recording(80, 30)[: 2 * pn.T].reshape(pn.T, 2, -1).mean(1).T)[None]
    with torch.no_grad():
        a = net.changes(x)[0]
        x[:, : 3 * pn.PATCHES] *= 1.5
        assert torch.allclose(a, net.changes(x)[0], atol=1e-3)


def made_up(hrs: list[float], seconds: float = 70) -> dict:
    n = int(seconds) - pn.WINDOW + 1
    return {"ref": np.repeat(np.array(hrs)[:, None], n, 1), "sure": np.ones((len(hrs), n), bool), "size": np.full(len(hrs), round(seconds * pn.RAW) + 1),
            "seen": np.ones((len(hrs), round(seconds * pn.RAW) + 1), bool), "person": np.arange(len(hrs)) // 2}


def test_answers_follow_the_speed_and_the_place():
    z = made_up([60.0])
    z["ref"] = 60 + np.arange(z["ref"].shape[1])[None] * 1.0  # one bpm more every second
    hr, ok = mp.answers_at(z, np.array([0, 0]), np.array([5.0, 10.0]), np.array([1.0, 1.4]))
    assert ok.all() and np.allclose(hr[0], 65 + np.arange(pn.WINDOWS))
    middle = 10 + (np.arange(pn.WINDOWS) + 5) * 1.4  # middle of every window in the original recording
    assert np.allclose(hr[1], (60 + middle - 5) * 1.4)


def test_training_pieces_stay_inside_the_video_and_cover_all_ranges():
    z = made_up([55.0, 70.0, 82.0, 96.0, 110.0, 130.0])
    z["sure"][1] = False  # no trusted finger pulse
    d = mp.pieces_of(z, np.arange(6), (1.0, *mp.SPEEDS))
    assert 1 not in d["video"] and (d["start"] + pn.SECONDS * d["speed"] <= 70 + 1e-9).all()
    p = mp.chances(z["person"], d)
    assert np.isclose(p[d["speed"] == 1].sum(), 0.5) and np.isclose(p[(d["speed"] == 1) & (d["hr"] >= 90)].sum(), 0.25)
    copies = d["speed"] != 1
    share = np.bincount(np.digitize(d["hr"][copies], mp.COPY_RANGES), p[copies])
    assert np.allclose(share, 0.5 / 7)
    assert mp.mm.TEST_SPEED not in (1.0, *mp.SPEEDS)  # the speed of the safety test is never trained on


def test_wrong_answers_always_come_from_another_person():
    person = np.repeat(np.arange(30), 2)
    order = mp.other_people(person, np.random.default_rng(0))
    assert (person[order] != person).all() and sorted(order) == list(range(60))


def test_loss_is_lowest_for_the_right_rate_and_rhythm():
    hr, ok = torch.full((1, pn.WINDOWS), 90.0), torch.ones(1, pn.WINDOWS)
    grid = torch.tensor(GRID, dtype=torch.float32)

    def at(bpm: float) -> torch.Tensor:
        return (-0.5 * ((grid - bpm) / 3) ** 2).expand(1, pn.WINDOWS, -1)

    wave = torch.sin(phase(90, pn.T) + 1.0)[:, None]  # any constant delay is fine
    good, _, follow = mp.loss_of(wave, at(90.0), hr, ok, phase(90, pn.T), 1.0)
    assert follow > 0.98
    assert good < mp.loss_of(wave, at(95.0), hr, ok, phase(90, pn.T), 1.0)[0]
    assert mp.loss_of(torch.sin(phase(120, pn.T))[:, None], at(90.0), hr, ok, phase(90, pn.T), 1.0)[2] < 0.1


def rows(err_net: float, err_f1: float, n: int = 120) -> list[dict]:
    return [{"pid": str(i // 4), "step": "before", "kind": "30s", "start": 30.0 * (i % 4), "ref": 80.0, "F1+": 80 + err_f1, "a": 80 + err_net} for i in range(n)]


def test_gap_and_safety_test_count_what_they_should():
    d = rows(1.0, 3.0)
    g = mp.gap(d, ["a"], ["F1+"])
    assert g["people"] == 30 and np.allclose(g["diff"], -2) and g["a"] == 1.0
    assert mp.lost(d, ["a"])["real 75-90"]["lost_pct"] == 0
    for r in d[:12]:
        r["a"] = float("nan")  # no result counts as a lost reading
    assert np.isclose(mp.lost(d, ["a"])["real 75-90"]["lost_pct"], 10)
    assert mp.lost(d[:40], ["a"]) == {}  # too few good readings of F1+ to judge


def test_it_learns_a_made_up_pulse(monkeypatch):
    """A short training on made-up recordings must read new ones at other rates better than guessing."""
    def group(hrs, seed):
        x = np.stack([recording(h, 70, seed + i, noise=1.0) for i, h in enumerate(hrs)])
        beat = 2 * np.pi * np.array(hrs)[:, None] / 60 * np.arange(x.shape[1]) / pn.RAW
        v = object.__new__(mp.Videos)
        v.z, v.device = made_up(list(hrs)), "cpu"
        v.x, v.size = torch.from_numpy(np.concatenate([x, beat[..., None].astype(np.float32)], -1)), torch.from_numpy(v.z["size"])
        return v
    torch.set_num_threads(4)
    small = pn.PatchNet
    monkeypatch.setattr(mp, "PatchNet", lambda drop: small(filters=4, looks=1, width=12, drop=drop))
    train = group(np.linspace(50, 150, 24), 0)
    net, last = mp.fit(train, np.arange(24), mp.Setting(steps=90, batch=6, rate=1e-2, before=0.3), seed=0)
    new = group([58.0, 77.0, 101.0, 139.0], 100)
    p = mp.posterior(net, new, np.arange(4), np.full(4, 12.0), 1.0)
    got = np.array([mp.read(np.arange(21.0), q)[0] for q in p])
    assert np.abs(got - [58, 77, 101, 139]).max() < 3, (got, last)


def test_groups_of_different_length_are_joined(tmp_path, monkeypatch):
    monkeypatch.setattr(mp, "OUT", tmp_path)
    for name, hrs, seconds, first in (("a", [60.0, 70.0], 50, 0), ("b", [80.0], 60, 9)):
        z = made_up(hrs, seconds)
        z["person"] = z["person"] + first
        np.savez(tmp_path / f"{name}.npz", clips=np.array([f"{name}{i}" for i in range(len(hrs))]), fold=np.zeros(len(hrs), int), **z)
        np.save(tmp_path / f"{name}_x.npy", np.stack([np.column_stack([recording(h, seconds), np.zeros(seconds * pn.RAW + 1)]) for h in hrs]).astype(np.float32))
    d, alone = mp.Videos(("a", "b"), "cpu"), mp.Videos("b", "cpu")
    assert list(d.z["clips"]) == ["a0", "a1", "b0"] and list(d.z["person"]) == [0, 0, 9]
    assert not d.z["sure"][0, 41:].any() and np.isnan(d.z["ref"][0, 41:]).all()  # the shorter group has no answers there
    for x, y in zip(d.cut(np.array([2]), np.array([7.0]), np.ones(1)), alone.cut(np.array([0]), np.array([7.0]), np.ones(1))):
        assert torch.equal(x, y)
    p = mp.pieces_of(d.z, np.arange(3), (1.0,))
    assert p["start"][p["video"] < 2].max() == 20 and p["start"][p["video"] == 2].max() == 30


def test_a_recording_without_pulse_keeps_its_noise_but_no_beat():
    x = torch.from_numpy(recording(72, 30, noise=0.4)[: 2 * pn.T].reshape(pn.T, 2, -1).mean(1).T)[None].repeat(4, 1, 1)
    rng = torch.Generator().manual_seed(0)
    y = mp.without_pulse(x, phase(72, pn.T).repeat(4, 1) + 0.7, rng)
    before, after = pn.PatchNet.changes(x)[0], pn.PatchNet.changes(y)[0]
    k = 3 * np.arange(pn.PATCHES) + 1  # green
    rest = pn.swap_pulse(before, phase(72, pn.T).repeat(4, 1), phase(72, pn.T).repeat(4, 1), torch.zeros(4))
    assert np.isclose(float(after.std() / rest.std()), 1, atol=0.15)  # the same amount of noise as before, without the pulse
    assert strength(after, 72)[:, k].mean() < 0.2 * strength(before, 72)[:, k].mean()
    assert np.allclose(y[:, : 3 * pn.PATCHES].mean(-1), x[:, : 3 * pn.PATCHES].mean(-1), rtol=0.01)  # the colours stay
    still = pn.PatchNet.changes(mp.camera_noise(x, rng))[0]
    assert strength(still, 72)[:, k].mean() < 0.2 * strength(before, 72)[:, k].mean() and torch.isfinite(still).all()


def test_pieces_without_a_pulse_should_get_flat_scores():
    hr, ok, grid = torch.full((3, pn.WINDOWS), 90.0), torch.ones(3, pn.WINDOWS), torch.tensor(GRID, dtype=torch.float32)
    peak = (-0.5 * ((grid - 90) / 3) ** 2).expand(3, pn.WINDOWS, -1).clone()
    w = torch.sin(phase(90, pn.T)).repeat(3, 1)[:, None]
    flat = peak.clone()
    flat[0] = 0
    sure, unsure = (mp.loss_of(w, s, hr, ok, phase(90, pn.T).repeat(3, 1), 1.0, empty=1) for s in (peak, flat))
    assert unsure[0] < sure[0] and torch.isclose(unsure[1], sure[1])  # being sure of a rate costs where there is no pulse


def test_a_damaged_pulse_file_is_read_up_to_the_damage(tmp_path):
    good = [f"{k} 2023-10-26 14:13:0{k}.500000" for k in range(5)]
    damaged = [*good, "44 2023-10-26 14:13:38.50305:19.096786", "147 2023-10-26 14:13:01.000000", "160 2023-10-"]
    for name in ("1_after.PW", "1_camera_after.txt"):
        (tmp_path / name).write_text("\n".join(damaged))
    values, times = stamps(tmp_path / "1_after.PW")
    assert list(values) == [0, 1, 2, 3, 4] and np.allclose(np.diff(times), 1)
    with pytest.raises(ValueError):  # frame times must be complete: a missing line would shift all later frames
        stamps(tmp_path / "1_camera_after.txt")
