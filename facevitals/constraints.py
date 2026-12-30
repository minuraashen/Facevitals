"""Constraint simulation, applied by our code to raw videos (docs/02, docs/11 #6).

C1  low light (<= 50 lux): sensor model in linear light; "fixed" exposure (training slide) and an
    ISO-capped "auto" exposure variant (what phones actually do; the organizer Dim clips look like this).
C4  low resolution (<= 640x480, stress 320x240): antialiased bicubic fit-inside (MATLAB imresize bicubic).
C5  low bandwidth (<= 500 kbps, <= 10 fps): real H.264 encode with ffmpeg (imageio-ffmpeg static binary),
    and the on-device mode (docs/02 C5 definition): the device sends 10 Hz ROI traces instead of video.
"""
from __future__ import annotations

import os
import re
import subprocess
import tempfile

import cv2
import numpy as np

from .config import C1Config, C5Config

# ---------------------------------------------------------------- condition names
# base | c1_<lux>[_auto] | c4_<W>x<H> | c5[_<kbps>k][_<fps>fps][_bf][_native][_drop]   (C5 options: see c5_params)
# c5_ondevice: derived from the base traces (no video is transmitted), see ondevice_traces
ONDEVICE = "c5_ondevice"


def parse_condition(cond: str) -> dict:
    """'c1_50' -> {'c1': (50, 'fixed')}, 'c4_640x480' -> {'c4': (640, 480)}, 'c5_250k_8fps' -> {...}."""
    out: dict = {}
    for part in cond.split("+"):
        tok = part.split("_")
        if tok[0] == "base":
            continue
        if tok[0] == "c1":
            out["c1"] = (float(tok[1]), "auto" if "auto" in tok[2:] else "fixed")
        elif tok[0] == "c4":
            w, h = tok[1].split("x")
            out["c4"] = (int(w), int(h))
        elif tok[0] == "c5":
            out["c5"] = tok[1:]
        else:
            raise ValueError(f"unknown condition {cond!r}")
    return out


# ---------------------------------------------------------------- C1
def _srgb_to_lin(x):
    return np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def _lin_to_srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(x, 1 / 2.4) - 0.055)


_LUT_LIN = _srgb_to_lin(np.arange(256) / 255.0).astype(np.float32)
_LUT_SRGB16 = np.round(_lin_to_srgb(np.arange(65536) / 65535.0) * 255.0).astype(np.uint8)   # linear(16-bit) -> sRGB uint8


def c1_lowlight(frame: np.ndarray, lux: float, mode: str, rng: np.random.Generator, cfg: C1Config) -> np.ndarray:
    """Physically consistent low-light simulation.

    Linear light is scaled by g = lux / baseline_lux; shot noise (Poisson on electrons) and read noise
    (Gaussian) are added; then either fixed exposure (image stays dark, as the training slide specifies)
    or an ISO-capped auto gain (brightness restored up to max_gain, noise amplified). Re-gamma, 8-bit.
    """
    g = lux / cfg.baseline_lux
    lin = _LUT_LIN[frame]                                  # 0..1 linear
    e_full = 255.0 * cfg.e_per_dn                          # electrons at full scale for the baseline exposure
    mean_e = lin * np.float32(g * e_full)
    # shot noise: Poisson(mean_e) ~ N(mean_e, mean_e) at these counts (>= tens of electrons), ~20x faster;
    # read noise added in quadrature
    sd = np.sqrt(mean_e + np.float32(cfg.read_noise_e ** 2))
    electrons = mean_e + sd * rng.standard_normal(mean_e.shape, dtype=np.float32)
    electrons = np.maximum(electrons, 0)
    out = electrons / e_full                               # linear, fixed exposure (dark)
    if mode == "auto":
        out *= min(1.0 / g, cfg.max_gain)
    idx = np.clip(out * 65535.0, 0, 65535).astype(np.uint16)
    return _LUT_SRGB16[idx]


# ---------------------------------------------------------------- C4
def c4_resize(frame: np.ndarray, w_max: int, h_max: int) -> np.ndarray:
    """Fit inside w_max x h_max (portrait frames inside h_max x w_max), bicubic with antialiasing."""
    h, w = frame.shape[:2]
    if h > w:
        w_max, h_max = h_max, w_max
    s = min(w_max / w, h_max / h)
    if s >= 1:
        return frame
    sigma = 0.5 / s * 0.6                                   # Gaussian pre-blur ~ MATLAB imresize antialias kernel
    blurred = cv2.GaussianBlur(frame, (0, 0), sigmaX=sigma, sigmaY=sigma)
    return cv2.resize(blurred, (max(2, int(round(w * s))), max(2, int(round(h * s)))), interpolation=cv2.INTER_CUBIC)


# ---------------------------------------------------------------- C5
def ffmpeg_exe() -> str:
    import imageio_ffmpeg
    return imageio_ffmpeg.get_ffmpeg_exe()


def c5_params(opts: list[str], cfg: C5Config) -> dict:
    p = dict(kbps=cfg.kbps, fps=cfg.fps, max_side=cfg.max_side, bframes=cfg.bframes, preset=cfg.preset,
             temporal_avg=cfg.temporal_avg, tune=cfg.tune, x264_params=cfg.x264_params)
    for o in opts:
        if o.endswith("k"):
            p["kbps"] = int(o[:-1])
        elif o.endswith("fps"):
            p["fps"] = float(o[:-3])
        elif o == "bf":            # default x264 B-frames (stress test of the receiver-side comb)
            p["bframes"] = 3
        elif o == "native":        # no sender downscale
            p["max_side"] = 0
        elif o == "drop":          # plain frame dropping, no temporal pre-filter (ablation)
            p["temporal_avg"] = False
    return p


def c5_encode(src: str, opts: list[str], cfg: C5Config, out_dir: str | None = None) -> tuple[str, dict]:
    """Re-encode `src` under the C5 budget. Returns (path_to_temp_mp4, params incl. achieved kbps)."""
    p = c5_params(opts, cfg)
    out_dir = out_dir or tempfile.gettempdir()
    fd, out = tempfile.mkstemp(suffix=".mp4", dir=out_dir)
    os.close(fd)
    filters = []
    if p["max_side"]:
        m = p["max_side"]
        filters.append(f"scale='if(gt(iw,ih),min({m},iw),-2)':'if(gt(iw,ih),-2,min({m},ih))':flags=bicubic")
    cap = cv2.VideoCapture(src)
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 0.0
    cap.release()
    n_avg = int(round(src_fps / p["fps"])) if src_fps > p["fps"] else 1
    if p["temporal_avg"] and n_avg > 1:                  # box average over one output frame period
        filters.append(f"tmix=frames={min(n_avg, 1024)}")
    p["src_fps"], p["frames_averaged"] = round(src_fps, 3), (n_avg if p["temporal_avg"] else 1)
    filters.append(f"fps={p['fps']:g}")
    vf = ",".join(filters)
    limit = p["kbps"]
    target = 0.90 * limit                 # x264 only meets the target on average: aim below the hard cap
    for _ in range(4):
        cmd = [ffmpeg_exe(), "-y", "-hide_banner", "-loglevel", "error", "-i", src, "-an", "-vf", vf,
               "-c:v", "libx264", "-preset", p["preset"], "-bf", str(p["bframes"]),
               "-b:v", f"{target:.0f}k", "-maxrate", f"{0.95 * limit:.0f}k", "-bufsize", f"{0.95 * limit:.0f}k",
               "-pix_fmt", "yuv420p", "-threads", "1"]   # x264 frame threads make rate control nondeterministic
        if p["tune"]:
            cmd += ["-tune", p["tune"]]
        if p["x264_params"]:
            cmd += ["-x264-params", p["x264_params"]]
        cmd.append(out)
        subprocess.run(cmd, check=True)
        cap = cv2.VideoCapture(out)
        n, fps = cap.get(cv2.CAP_PROP_FRAME_COUNT), cap.get(cv2.CAP_PROP_FPS)
        cap.release()
        dur = n / fps if fps else 0
        p["achieved_kbps"] = round(os.path.getsize(out) * 8 / 1000 / dur, 1) if dur else None   # incl. container
        p["target_kbps"] = round(target)
        if p["achieved_kbps"] is None or p["achieved_kbps"] <= limit:
            break
        target *= 0.9 * limit / p["achieved_kbps"]                                              # re-encode lower
    p["frame_types"] = frame_types(out)     # display-order I/P/B pattern, for tools/codec_diagnostic.py
    return out, p


def parse_frame_types(showinfo_log: str) -> str:
    """Picture types ('I', 'P', 'B') in display order from an ffmpeg `-vf showinfo` log."""
    return "".join(re.findall(r"\bn:\s*\d+.*?\btype:([IPB])", showinfo_log))


def frame_types(path: str) -> str:
    """Decode `path` once with ffmpeg's showinfo filter (ffprobe is not bundled with imageio-ffmpeg)."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-nostats", "-i", path, "-an", "-vf", "showinfo",
                        "-f", "null", "-"], capture_output=True, text=True, errors="replace")
    return parse_frame_types(r.stderr)


def ondevice_traces(a: dict, fps: float = 10.0) -> dict:
    """C5 on-device mode: the phone runs the front end and transmits only the per-ROI mean colours, head
    motion and face box, box-averaged over each 1/fps period (= a 10 fps capture with full-period exposure).
    Returns trace arrays in the same format as the front end, plus the transmitted payload in kbps."""
    t = a["t"]
    T = 1.0 / fps
    k = np.floor((t - t[0]) / T).astype(int)
    groups = [g for g in np.split(np.arange(len(t)), np.flatnonzero(np.diff(k)) + 1) if len(g)]
    out = {kk: v for kk, v in a.items() if kk not in ("kf_t", "kf_pts")}
    with np.errstate(invalid="ignore"), __import__("warnings").catch_warnings():
        __import__("warnings").simplefilter("ignore", RuntimeWarning)
        out["t"] = np.array([t[g].mean() for g in groups])
        for kk in ("rgb", "cnt", "motion", "box"):
            out[kk] = np.stack([np.nanmean(a[kk][g], 0) for g in groups])
        # ablation / baseline-only arrays (not used by our method, so not counted in the payload below)
        for kk in ("fskin", "fskin_cnt", "skin_corr", "skin_frozen", "skin_frozen_cnt"):
            if kk in a and len(a[kk]) == len(t):
                out[kk] = np.stack([np.nanmean(a[kk][g], 0) for g in groups])
            else:
                out.pop(kk, None)
    out["face_ok"] = np.array([a["face_ok"][g].mean() >= 0.5 for g in groups])
    out["enhanced"] = np.array([a["enhanced"][g].any() for g in groups])
    out["kf_t"], out["kf_pts"] = np.zeros(0), np.zeros((0, a["kf_pts"].shape[1] if "kf_pts" in a else 0, 2), np.float32)
    n_vals = 1 + out["rgb"][0].size + out["cnt"][0].size + 4 + 4 + 1          # t, rgb, counts, motion, box, face flag
    meta = dict(a.get("meta") or {})
    meta["c5"] = dict(mode="on-device traces", fps=fps, values_per_sample=int(n_vals),
                      payload_kbps=round(n_vals * 32 * fps / 1000, 1), frames_averaged=round(len(t) / len(groups), 2))
    out["meta"] = meta
    out["condition"] = ONDEVICE
    return out


class FrameDegrader:
    """Applies the per-frame constraints (C1, C4) of a condition, in sensor -> optics/resolution order."""

    def __init__(self, cond: str, c1cfg: C1Config, seed: int = 0, hd_max: int = 1280):
        self.p = {k: v for k, v in parse_condition(cond).items() if k in ("c1", "c4")}
        self.hd_max = hd_max
        self.c1cfg = c1cfg
        self.rng = np.random.default_rng(seed)

    def __call__(self, frame: np.ndarray) -> np.ndarray:
        if self.p and max(frame.shape[:2]) > self.hd_max:     # constraint branches start from the HD baseline
            h, w = frame.shape[:2]                            # (rule book: 1280x720 Task-1 baseline)
            s = self.hd_max / max(h, w)
            frame = cv2.resize(frame, (int(round(w * s)), int(round(h * s))), interpolation=cv2.INTER_AREA)
        if "c1" in self.p:
            lux, mode = self.p["c1"]
            frame = c1_lowlight(frame, lux, mode, self.rng, self.c1cfg)
        if "c4" in self.p:
            frame = c4_resize(frame, *self.p["c4"])
        return frame
