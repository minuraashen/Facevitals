"""Synthetic checks of the modules ported from origin/round1-setup-lahiru (adapted from its tests/unit/test_asf.py,
test_green_ssa.py, test_twosr.py, test_full_skin.py, test_low_fps_synthetic.py). No real data."""
import os

import cv2
import numpy as np
import pytest

from facevitals import baselines, dsp
from facevitals.config import BackEndConfig
from facevitals.constraints import c5_encode, parse_frame_types
from facevitals.config import C5Config
from facevitals.hr import estimate
from facevitals.pipeline import load_frozen
from facevitals.reference import fft_hr
from facevitals.roi import ALL_NAMES, LEFT_EYE_BROW, LIPS, OVAL, RIGHT_EYE_BROW, RoiSampler, fskin_mask

BAND = (0.6, 3.3)
DC = np.array([180.0, 120.0, 100.0])
PBV = np.array([0.33, 0.77, 0.53])


def pulse_rgb(bpm, fs, dur=30.0, amp=1.0, noise=0.3, seed=0, harmonic=0.4):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fs)) / fs
    ph = 2 * np.pi * bpm / 60 * t
    p = amp * (np.sin(ph) + harmonic * np.sin(2 * ph + 0.8))
    return np.array([150, 100, 80]) + p[:, None] * np.array([0.3, 0.8, 0.2]) + noise * rng.standard_normal((t.size, 3))


# ------------------------------------------------------------------ ASF (source test_asf.py)
def _asf_sig(fs=20.0, n=200, rel=(0.0004, 0.001, 0.0007)):
    t = np.arange(n) / fs
    return DC * (1 + np.sin(2 * np.pi * 1.2 * t)[:, None] * np.array(rel))


def test_asf_all_pass_round_trip_is_exact():
    x = _asf_sig()
    assert np.allclose(baselines.asf(x, a_max=np.inf), x, rtol=0, atol=1e-10)


def test_asf_small_pulse_untouched_large_component_suppressed():
    x = _asf_sig()
    assert np.allclose(baselines.asf(x), x, atol=1e-9)
    fs, n = 20.0, 200
    t = np.arange(n) / fs
    big = 0.02 * np.sin(2 * np.pi * 2.0 * t)
    x = DC * (1 + big[:, None] * np.array([1.0, 0.5, 1.0]) + np.sin(2 * np.pi * 1.2 * t)[:, None] * [4e-4, 1e-3, 7e-4])
    y = baselines.asf(x)
    amp = np.abs(np.fft.fft((y / y.mean(0) - 1)[:, 0])) / n
    assert amp[round(2.0 * n / fs)] < 1.01 * baselines.ASF_DELTA
    assert abs(amp[round(1.2 * n / fs)] - 2e-4) < 1e-6
    assert np.array_equal(baselines.asf(np.zeros((10, 3))), np.zeros((10, 3)))


# ------------------------------------------------------------------ SSA (source test_green_ssa.py)
def test_ssa_components_reconstruct_and_pair_rule():
    t = np.arange(300) / 30
    x = np.sin(2 * np.pi * 1.2 * t) + 0.5 * np.sin(2 * np.pi * 2.4 * t + 0.3)
    rcs = baselines.ssa_components(x, n_rc=10)
    assert np.allclose(rcs[:4].sum(0), x, atol=1e-6)
    assert sorted(np.round(baselines.rc_dominant_freqs(rcs[:4], 30, (0.8, 5)), 1)) == [1.2, 1.2, 2.4, 2.4]
    assert baselines._select_pairs(np.array([1.2, 1.2, 2.4, 2.4, 3.3]), 0.15).tolist() == [True] * 4 + [False]
    assert baselines._select_pairs(np.array([1.0, 3.3]), 0.15).all()


@pytest.mark.parametrize("bpm", [48, 72, 100, 130, 150, 170])
def test_green_ssa_known_frequencies_30fps(bpm):
    assert abs(fft_hr(baselines.green_ssa(pulse_rgb(bpm, 30.0), 30.0), 30.0, BAND) - bpm) < 1.0


# ------------------------------------------------------------------ OMIT, ASF + projections
@pytest.mark.parametrize("bpm", [48, 72, 110, 150])
@pytest.mark.parametrize("method", ["omit", "asf_pos", "asf_chrom"])
def test_rgb_baselines_known_frequencies(method, bpm):
    fs, x = 30.0, pulse_rgb(bpm, 30.0)
    if method == "omit":
        y = baselines.omit(x, fs)
    elif method == "asf_pos":
        y = baselines.asf_project(x, fs, lambda c, f: dsp.pos(c, f))
    else:
        y = baselines.asf_project(x, fs, lambda c, f: dsp.chrom(c, f, 1.6, *BAND))
    assert abs(fft_hr(y, fs, BAND) - bpm) < 1.0


def test_ola_identity():
    x = np.random.default_rng(0).standard_normal((901, 3))
    assert np.allclose(baselines.ola(lambda s, fs: s, x, 30.0), x)


# ------------------------------------------------------------------ 2SR (source test_twosr.py)
def corr_series(bpm, fs, dur=20.0, amp=0.01, n_px=1500, noise=2.0, seed=0, harmonic=0.3):
    rng = np.random.default_rng(seed)
    shade = rng.uniform(0.6, 1.0, n_px)
    tone = rng.normal(0, 15, n_px)
    base = shade[:, None] * (DC + tone[:, None] * np.array([0.6, -0.2, -0.4]))
    out = []
    for i in range(int(dur * fs)):
        ph = 2 * np.pi * bpm / 60 * i / fs
        v = base * (1 + amp * (np.sin(ph) + harmonic * np.sin(2 * ph + 0.8)) * PBV) + rng.normal(0, noise, base.shape)
        out.append(v.T @ v / n_px)
    return np.array(out)


@pytest.mark.parametrize("fs", [10.0, 30.0])
@pytest.mark.parametrize("bpm", [48, 72, 100, 130, 150])
def test_twosr_known_frequencies(fs, bpm):
    band = (BAND[0], min(BAND[1], 0.45 * fs))
    # 20 s at 10 fps: zero-pad, or the FFT bin (2.3 bpm) alone exceeds the tolerance
    assert abs(fft_hr(baselines.twosr(corr_series(bpm, fs), fs), fs, band, nfft_min=8192) - bpm) < 1.0


def test_twosr_nulls_not_pulled_to_quarter_fs_and_degenerate():
    est = np.array([fft_hr(baselines.twosr(corr_series(72, 10.0, amp=0.0, seed=s), 10.0), 10.0, (0.6, 4.5))
                    for s in range(10)])
    assert np.mean((est >= 145) & (est <= 155)) <= 0.1
    c = np.tile(np.eye(3), (50, 1, 1))
    c[:, 2, 2] = 0.0
    assert np.all(baselines.twosr(c, 10.0) == 0)
    with pytest.raises(ValueError):
        baselines.twosr(np.zeros((10, 3)), 10.0)


# ------------------------------------------------------------------ geometric full-skin region + skin moments
H, W = 480, 640
SKIN_BGR, EYE_BGR, LIP_BGR = (100, 120, 180), (30, 30, 30), (60, 60, 200)


def _ring(cx, cy, rx, ry, n):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False) - np.pi / 2
    return np.c_[cx + rx * np.cos(a), cy + ry * np.sin(a)]


def scene():
    pts = np.full((478, 2), 320.0)
    pts[OVAL] = _ring(320, 240, 120, 160, len(OVAL))
    pts[RIGHT_EYE_BROW] = _ring(270, 190, 30, 20, len(RIGHT_EYE_BROW))[np.random.default_rng(0).permutation(26)]
    pts[LEFT_EYE_BROW] = _ring(370, 190, 30, 20, len(LEFT_EYE_BROW))
    pts[LIPS] = _ring(320, 320, 40, 15, len(LIPS))
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = (0, 200, 0)
    yy, xx = np.mgrid[:H, :W] + 0.5
    inside = lambda cx, cy, rx, ry: ((xx - cx) / rx) ** 2 + ((yy - cy) / ry) ** 2 < 1
    img[inside(320, 240, 120, 160)] = SKIN_BGR
    img[inside(270, 190, 30, 20) | inside(370, 190, 30, 20)] = EYE_BGR
    img[inside(320, 320, 40, 15)] = LIP_BGR
    return pts, img


def test_fskin_mask_excludes_eyes_lips_and_border():
    pts, _ = scene()
    m = fskin_mask(np.round(pts).astype(np.int32), (H, W))
    for cx, cy in ((270, 190), (370, 190), (320, 320)):     # hole centres (eye points shuffled: hull handles it)
        assert not m[cy, cx]
    assert m[240, 320] and m[260, 230]                       # nose, cheek
    r = round(min(240, 320) * 0.02)
    assert not m[240, 200 + r - 1]                           # eroded off the silhouette


def test_sampler_reports_fskin_and_skin_correlation():
    pts, img = scene()
    means, counts, _, aux = RoiSampler(crop_face_px=10_000).sample(img, pts, update_gate=True)
    assert np.allclose(aux["fskin"], SKIN_BGR[::-1], atol=1.0) and aux["fskin_cnt"] > 40000
    rgb = np.array(SKIN_BGR[::-1], float)
    assert np.allclose(aux["skin_corr"], np.outer(rgb, rgb), rtol=0.02)   # uniform skin: C = mean mean^T
    assert np.allclose(means[ALL_NAMES.index("skin")], rgb, atol=1.0)


# ------------------------------------------------------------------ our estimator at the C5 rate (source D41)
def synthetic_traces(bpm, fs=10.0, dur=40.0, amp=1.0, noise=0.3, seed=0):
    rng = np.random.default_rng(seed)
    t = np.arange(int(dur * fs)) / fs
    T = t.size
    rgb = np.empty((T, len(ALL_NAMES), 3))
    p = amp * np.sin(2 * np.pi * bpm / 60 * t)
    for k, name in enumerate(ALL_NAMES):
        base = np.array([150.0, 100.0, 80.0]) if name not in ("bg_l", "bg_r", "frame") else np.array([90.0, 90, 90])
        pulse = p[:, None] * np.array([0.3, 0.8, 0.2]) if k < 5 else 0.0
        rgb[:, k] = base + pulse + noise * rng.standard_normal((T, 3))
    return dict(t=t, rgb=rgb, cnt=np.full((T, len(ALL_NAMES)), 5000.0), motion=np.zeros((T, 4)),
                box=np.zeros((T, 4)), face_ok=np.ones(T, bool), enhanced=np.zeros(T, bool), meta={})


@pytest.mark.parametrize("bpm", [48, 72, 100, 130])
def test_our_estimator_recovers_pulse_at_10fps(bpm):
    cfg = load_frozen()[0].back
    res = estimate(synthetic_traces(bpm), cfg)
    assert abs(res.clip_hr_raw - bpm) < 1.5


def test_our_estimator_noise_not_pulled_to_quarter_fs():
    cfg = load_frozen()[0].back
    est = np.array([estimate(synthetic_traces(72, amp=0.0, seed=s), cfg).clip_hr_raw for s in range(12)])
    assert np.mean((est >= 145) & (est <= 155)) < 0.1


def test_geometric_skin_switch_uses_fskin():
    tr = synthetic_traces(72)
    tr["fskin"] = tr["rgb"][:, 0].copy()
    tr["rgb"][:, 0] = 120.0                                     # gated skin ROI made flat: only fskin has the pulse
    cfg = load_frozen()[0].back
    cfg.skin_roi = "geometric"
    assert abs(estimate(tr, cfg).clip_hr_raw - 72) < 1.5
    del tr["fskin"]
    with pytest.raises(ValueError):
        estimate(tr, cfg)


# ------------------------------------------------------------------ frame types of a real x264 encode
def test_parse_frame_types():
    log = ("[Parsed_showinfo_0 @ 0x1] n:   0 pts:      0 pts_time:0 iskey:1 type:I checksum:1\n"
           "[Parsed_showinfo_0 @ 0x1] n:   1 pts:    512 pts_time:0.1 iskey:0 type:B checksum:2\n"
           "[Parsed_showinfo_0 @ 0x1] n:   2 pts:   1024 pts_time:0.2 iskey:0 type:P checksum:3\n")
    assert parse_frame_types(log) == "IBP"


def test_c5_encode_records_frame_types(tmp_path):
    src = str(tmp_path / "src.avi")
    vw = cv2.VideoWriter(src, cv2.VideoWriter_fourcc(*"MJPG"), 30, (160, 120))
    yy, xx = np.mgrid[:120, :160]
    for i in range(90):     # smooth, slowly moving content: x264's adaptive B-frame decision then uses B-frames
        g = 128 + 60 * np.sin((xx + 2 * i) / 15.0) * np.cos(yy / 20.0)
        vw.write(np.repeat(g[..., None], 3, axis=2).astype(np.uint8))
    vw.release()
    for opts, expect_b in (([], False), (["bf"], True)):
        out, p = c5_encode(src, opts, C5Config(), str(tmp_path))
        try:
            ty = p["frame_types"]
            assert len(ty) == 30 and ty[0] == "I"
            assert ("B" in ty) == expect_b
        finally:
            os.remove(out)
