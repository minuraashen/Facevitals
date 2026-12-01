"""Signal buffer on synthetic observations (no real data)."""

import numpy as np
import pytest

from facevitals.buffer import BufferState, SignalBuffer
from facevitals.contracts import ROI_ORDER, ContractError, RoiId, RoiObservation
from facevitals.rppg.classical import extract_waveform
from facevitals.signal.gaps import check_gaps
from facevitals.signal.spectrum import dominant_frequency


def obs(t, seq=0, target=1, valid=(True, True, True), value=None, motion=None):
    v = np.array(valid, bool)
    m = np.full((3, 3), 100.0) if value is None else np.broadcast_to(np.asarray(value, float), (3, 3)).copy()
    return RoiObservation(target, t, seq, ROI_ORDER, np.where(v[:, None], m, np.nan),
                          np.where(v[:, None], np.full((3, 3), 2.0), np.nan), np.where(v, 500, 0), np.ones(3), v, motion)


def feed(buf, fps, seconds, t0=0.0, **kw):
    n = round(seconds * fps)
    for i in range(n):
        buf.push(obs(t0 + i / fps, i, **kw))
    return t0 + (n - 1) / fps


def test_memory_is_constant_over_a_long_run():
    buf = SignalBuffer(window_s=20, max_fps=60)
    arrays = [buf._t, buf._mean, buf._std, buf._vis, buf._valid, buf._motion]
    ids, cap = [id(a) for a in arrays], buf.capacity
    feed(buf, 30, 3600)  # one simulated hour at 30 fps
    assert [id(a) for a in [buf._t, buf._mean, buf._std, buf._vis, buf._valid, buf._motion]] == ids
    assert len(buf) == cap == 1225  # 20 s x 60 fps x 1.02 + 1
    w = buf.window()
    assert w.state is BufferState.READY and w.window.n_samples == 600
    assert w.window.duration_s == pytest.approx(599 / 30)


@pytest.mark.parametrize("fps", [30.0, 10.0])
def test_warm_up_then_ready_at_one_window(fps):
    buf = SignalBuffer(window_s=10)
    assert buf.window().state is BufferState.EMPTY and buf.window().window is None
    feed(buf, fps, 9.5)
    assert buf.window().state is BufferState.WARMING_UP
    feed(buf, fps, 1.0, t0=9.5)
    w = buf.window()
    assert w.state is BufferState.READY and w.roi_ready.all()
    assert w.effective_fps == pytest.approx(fps) and w.dropped_frames == 0


@pytest.mark.parametrize("case, reason", [
    ("target", "target_change"), ("epoch", "epoch_change"), ("none", "no_target"),
    ("gap", "gap"), ("back", "time_backwards"), ("same", "time_backwards"),
])
def test_every_reset_trigger(case, reason):
    buf = SignalBuffer(window_s=5)
    t = feed(buf, 30, 6)
    assert buf.window().state is BufferState.READY
    nxt = {"target": (obs(t + 1 / 30, target=2), 0), "epoch": (obs(t + 1 / 30), 1),
           "none": (None, 0), "gap": (obs(t + 0.6), 0), "back": (obs(t - 1), 0), "same": (obs(t), 0)}[case]
    assert buf.push(*nxt) == reason
    w = buf.window()
    assert w.last_reset == reason and w.resets == 1
    assert w.state is (BufferState.EMPTY if case == "none" else BufferState.WARMING_UP)
    if case != "none":
        assert w.window.n_samples == 1  # nothing from before the reset survives


def test_gap_at_the_limit_does_not_reset():
    buf = SignalBuffer(window_s=5, max_gap_s=0.5)
    buf.push(obs(0.0))
    assert buf.push(obs(0.5)) is None and len(buf) == 2


def test_long_roi_hole_restarts_only_that_roi():
    buf = SignalBuffer(window_s=5, max_gap_s=0.5)
    fps, n = 30, 240  # restart at 4.0 s; at the end (7.97 s) the cheek has < 5 s unbroken
    for i in range(n):
        t = i / fps
        lost = 3.0 <= t < 4.0  # left cheek invalid for 1 s
        buf.push(obs(t, i, valid=(True, not lost, True)))
    w = buf.window()
    assert w.state is BufferState.READY
    assert w.roi_ready.tolist() == [True, False, True]
    assert w.roi_span_s[1] == pytest.approx((n - 1) / fps - 4.0)
    tt = w.window.timestamps_s
    k = w.window.roi_index(RoiId.LEFT_CHEEK)
    assert not w.window.valid[tt < 4.0 - 1e-9, k].any()  # history before the restart is cut off
    assert np.all(np.isnan(w.window.mean_rgb[tt < 4.0 - 1e-9, k]))
    assert w.window.valid[:, 0].all() and w.window.valid[:, 2].all()


def test_short_roi_hole_is_kept_as_nan_not_restart():
    buf = SignalBuffer(window_s=5, max_gap_s=0.5)
    for i in range(200):
        t = i / 30
        buf.push(obs(t, i, valid=(True, not (2.0 <= t < 2.3), True)))
    w = buf.window()
    assert w.roi_ready.all()
    k = 1
    assert (~w.window.valid[:, k]).sum() == 9 and np.isnan(w.window.mean_rgb[~w.window.valid[:, k], k]).all()


def test_roi_currently_broken_is_not_ready():
    buf = SignalBuffer(window_s=5, max_gap_s=0.5)
    for i in range(200):
        t = i / 30
        buf.push(obs(t, i, valid=(True, True, t < 6.0)))
    w = buf.window()
    assert w.roi_ready.tolist() == [True, True, False] and w.roi_span_s[2] == 0.0


def test_nominal_max_fps_is_supported():
    buf = SignalBuffer(window_s=5, max_fps=60)
    feed(buf, 60.004, 6)  # a 60 fps stream measured slightly above 60
    assert buf.window().state is BufferState.READY


def test_unsupported_sampling_and_dropped_frames():
    buf = SignalBuffer(window_s=10, min_fps=6)
    feed(buf, 5, 12)
    assert buf.window().state is BufferState.UNSUPPORTED_SAMPLING
    buf = SignalBuffer(window_s=10)
    ts = [i / 30 for i in range(300) if i % 10 != 5]  # one frame dropped every 10
    for i, t in enumerate(ts):
        buf.push(obs(t, i))
    assert buf.window().dropped_frames == 30


def test_shorter_window_and_too_long_window():
    buf = SignalBuffer(window_s=20)
    feed(buf, 30, 25)
    assert buf.window(10).window.n_samples == 300
    with pytest.raises(ValueError):
        buf.window(30)


def test_raw_values_extras_and_layout():
    buf = SignalBuffer(window_s=5)
    buf.push(obs(0.0, value=(150, 100, 80)))
    buf.push(obs(0.1, value=(151, 101, 81), motion=2.5))
    w = buf.window().window
    np.testing.assert_array_equal(w.mean_rgb[1, 0], (151, 101, 81))  # stored raw
    assert np.isnan(w.motion_px[0]) and w.motion_px[1] == 2.5
    assert w.spatial_std_rgb.shape == (2, 3, 3) and w.visibility.shape == (2, 3)
    with pytest.raises(ContractError):
        buf.push(RoiObservation(1, 0.2, 2, (RoiId.FOREHEAD,), np.ones((1, 3)), np.ones((1, 3)), [5], [1], [True]))


def test_frame_by_frame_equals_batch_windows():
    rng = np.random.default_rng(1)
    ts = np.cumsum(rng.uniform(0.025, 0.042, 900))
    vals = rng.normal(120, 2, (900, 3))
    a, b = SignalBuffer(window_s=10), SignalBuffer(window_s=10)
    out_a = []
    for i, t in enumerate(ts):
        a.push(obs(t, i, value=vals[i]))
        if i % 30 == 29:
            out_a.append(a.window().window.mean_rgb)
    for i, t in enumerate(ts):
        b.push(obs(t, i, value=vals[i]))
    np.testing.assert_array_equal(out_a[-1], b.window().window.mean_rgb)


def test_from_config():
    buf = SignalBuffer.from_config({"observation_window_s": 10, "max_gap_s": 0.25})
    assert buf.window_s == 10 and buf.max_gap_s == 0.25 and buf.capacity == 613


# ---------------------------------------------------------------- gap check + waveform


@pytest.mark.parametrize("valid, gap, frac, usable, reason", [
    ([1] * 10, 0.0, 0.0, True, None),
    ([1, 1, 0, 1, 1, 1, 1, 1, 1, 1], 0.0, 0.0, False, "gap_too_long"),  # strict defaults
    ([1, 1, 0, 1, 1, 1, 1, 1, 1, 1], 0.5, 0.1, True, None),
    ([1, 1, 0, 0, 1, 1, 1, 1, 1, 1], 0.5, 0.1, False, "too_much_fill"),
    ([1, 0, 0, 0, 0, 0, 0, 1, 1, 1], 0.5, 1.0, False, "gap_too_long"),
    ([0, 1, 1, 1, 1, 1, 1, 1, 1, 1], 0.5, 0.5, False, "edge_invalid"),
    ([1, 1, 1, 1, 1, 1, 1, 1, 1, 0], 0.5, 0.5, False, "edge_invalid"),
    ([0, 0, 0, 0, 0, 0, 0, 0, 0, 1], 0.5, 1.0, False, "too_few_valid"),
])
def test_check_gaps(valid, gap, frac, usable, reason):
    g = check_gaps(np.arange(10) / 10, np.array(valid, bool), gap, frac)
    assert (g.usable, g.reason) == (usable, reason)


@pytest.mark.parametrize("method", ["green", "pos"])
def test_known_pulse_through_buffer_with_a_short_gap(method):
    fps, f_hz = 30.0, 1.25  # 75 bpm
    buf = SignalBuffer(window_s=20, max_gap_s=0.5)
    for i in range(int(25 * fps)):
        t = i / fps
        p = np.sin(2 * np.pi * f_hz * t)
        rgb = np.array([150 + 0.3 * p, 100 + 0.8 * p, 80 + 0.2 * p])
        hole = 12.0 <= t < 12.3
        buf.push(obs(t, i, valid=(True, not hole, True), value=rgb))
    w = buf.window()
    assert w.state is BufferState.READY and w.roi_ready.all()
    strict = extract_waveform(w.window, method, RoiId.LEFT_CHEEK)
    assert not strict.valid.any()  # default: no filling
    wave = extract_waveform(w.window, method, RoiId.LEFT_CHEEK, max_gap_s=0.5, max_fill_frac=0.1)
    assert wave.valid.all() and wave.metadata["filled_frac"] == pytest.approx(9 / 600)
    assert wave.metadata["fs_hz"] == pytest.approx(fps)
    f = dominant_frequency(wave.values, wave.metadata["fs_hz"])
    assert abs(f * 60 - 75) < 1.0
