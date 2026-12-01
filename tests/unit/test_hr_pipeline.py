"""HR stage and pipeline on synthetic inputs (no real faces): validity states, a known pulse
end to end, and identical outputs live vs cached replay."""

import numpy as np
import pytest

from facevitals.buffer import SignalBuffer
from facevitals.contracts import ROI_ORDER, Frame, RoiObservation, Validity
from facevitals.roi import RoiExtractor
from facevitals.runtime import FrontendStage, SignalStage
from facevitals.runtime.roi_cache import load_records, save_records
from facevitals.signal.spectrum import spectral_snr_db
from facevitals.vision.detectors import FaceDetection, FaceDetector
from facevitals.vision.frontend import FaceFrontend
from facevitals.vision.landmarks import create_landmark_model
from facevitals.vision.target import TargetSelector
from facevitals.vision.tracking import create_tracker
from facevitals.vitals import HrEstimator

F_HZ, FPS = 1.2, 30.0  # 72 bpm


def _obs(t, i, valid=(True, True, True), target=1):
    p = np.sin(2 * np.pi * F_HZ * t)
    rgb = np.array([150 + 0.3 * p, 100 + 0.8 * p, 80 + 0.2 * p])
    v = np.array(valid, bool)
    m = np.where(v[:, None], np.tile(rgb, (3, 1)), np.nan)
    return RoiObservation(target, t, i, ROI_ORDER, m, np.where(v[:, None], 1.0, np.nan) * np.ones((3, 3)),
                          np.where(v, 500, 0), np.ones(3), v)


def _buffer(seconds, fps=FPS, window_s=8, **kw):
    buf = SignalBuffer(window_s=window_s)
    for i in range(int(seconds * fps)):
        buf.push(_obs(i / fps, i, **kw))
    return buf


def test_ok_estimate_and_per_roi_values():
    u = HrEstimator(config_version="t").estimate(_buffer(10).window(), 10.0)
    for m in ("green", "pos", "chrom"):
        r = u.results[m]
        assert r.validity is Validity.OK and abs(r.value - 72) < 1.0 and r.config_version == "t"
        assert all(x.usable and x.snr_db > 10 for x in u.per_roi[m])


@pytest.mark.parametrize("case, expected", [
    ("warming", Validity.WARMING_UP), ("no_face", Validity.NO_FACE), ("lost", Validity.TARGET_LOST),
    ("slow", Validity.UNSUPPORTED_SAMPLING), ("rois", Validity.INSUFFICIENT_SAMPLES), ("range", Validity.OUT_OF_RANGE),
])
def test_validity_states_carry_no_value(case, expected):
    est = HrEstimator(output_range_bpm=(100, 180) if case == "range" else (40, 180))
    buf = {"warming": lambda: _buffer(3), "slow": lambda: _buffer(12, fps=5),
           "rois": lambda: _buffer(10, valid=(False, False, False))}.get(case, lambda: _buffer(10))()
    face = {"no_face": "no_face", "lost": "target_lost"}.get(case, "tracking")
    u = est.estimate(buf.window(), 12.0, face)
    for r in u.results.values():
        assert r.validity is expected and r.value is None


def test_empty_buffer_while_tracking_is_warming_up():
    u = HrEstimator().estimate(SignalBuffer().window(), 0.0)
    assert {r.validity for r in u.results.values()} == {Validity.WARMING_UP}


def test_spectral_snr_clean_vs_noise():
    t = np.arange(600) / FPS
    rng = np.random.default_rng(0)
    clean = np.sin(2 * np.pi * F_HZ * t) + 0.05 * rng.normal(size=t.size)
    noise = rng.normal(size=t.size)
    assert spectral_snr_db(clean, FPS, F_HZ) > 10 > spectral_snr_db(noise, FPS, F_HZ)
    assert np.isnan(spectral_snr_db(np.zeros(100), FPS, F_HZ))


# ---------------------------------------------------------------- end to end


class FixedFace(FaceDetector):
    name, default_threshold = "fixed", 0.5
    BOX = (100.0, 50.0, 120.0, 150.0)
    KP = np.array([[135, 100], [185, 100], [160, 125], [160, 155], [105, 105], [215, 105]], float)

    def detect(self, rgb):
        return [FaceDetection(self.BOX, 0.9, self.KP.copy())]


def _frames(seconds):
    rng = np.random.default_rng(1)
    for i in range(int(seconds * FPS)):
        t = i / FPS
        p = np.sin(2 * np.pi * F_HZ * t)
        base = np.array([170 + 0.5 * p, 120 + 1.5 * p, 100 + 0.4 * p])
        img = np.clip(base + rng.normal(0, 4, (240, 320, 3)), 0, 255).round().astype(np.uint8)
        yield Frame(rgb=img, timestamp_s=t, sequence_id=i, source_id="synthetic")


def test_pipeline_end_to_end_and_live_equals_cached_replay(tmp_path):
    fe = FrontendStage(FaceFrontend(FixedFace(None), create_tracker("kalman"), TargetSelector(),
                                    landmark_model=create_landmark_model("keypoints")), RoiExtractor())
    live = SignalStage(SignalBuffer(window_s=8), HrEstimator(config_version="t"))
    records, updates = [], []
    for f in _frames(11):
        _, rec = fe.process(f)
        records.append(rec)
        u = live.push(rec)
        if u is not None:
            updates.append(u)
    assert [round(u.output_timestamp_s, 3) for u in updates] == [float(s) for s in range(11)]
    assert updates[0].results["pos"].validity is Validity.NO_FACE  # nothing locked at t = 0
    assert updates[5].results["pos"].validity is Validity.WARMING_UP
    for m in ("green", "pos", "chrom"):
        assert updates[-1].results[m].validity is Validity.OK
        assert abs(updates[-1].results[m].value - 72) < 1.5

    save_records(tmp_path / "clip.npz", records, ROI_ORDER, {"clip_id": "synthetic"})
    loaded, meta = load_records(tmp_path / "clip.npz")
    assert meta == {"clip_id": "synthetic"} and len(loaded) == len(records)
    replay = list(SignalStage(SignalBuffer(window_s=8), HrEstimator(config_version="t")).replay(loaded))
    assert len(replay) == len(updates)
    for a, b in zip(updates, replay, strict=True):
        assert a.output_timestamp_s == b.output_timestamp_s
        for m in a.results:
            assert a.results[m].validity is b.results[m].validity
            assert a.results[m].value == b.results[m].value  # bit-identical


def test_update_schedule_handles_restart():
    st = SignalStage(SignalBuffer(window_s=5), HrEstimator())
    from facevitals.runtime import FrameRecord
    times = [0.0, 0.5, 1.0, 1.5, 2.0, 0.0, 0.5, 1.0]  # stream restarts
    out = [st.push(FrameRecord(t, i, None, 0, "searching", None)) is not None for i, t in enumerate(times)]
    assert out == [True, False, True, False, True, True, False, True]
