"""Live heart-rate viewer: webcam -> F1-CHROM (our best development candidate) -> HR on screen.

    python -m facevitals.apps.live_hr                     # Mac webcam 0
    python -m facevitals.apps.live_hr --camera 1          # another camera
    python -m facevitals.apps.live_hr --source clip.mp4   # a recorded video instead of the camera
    python -m facevitals.apps.live_hr --log session.csv   # also save HR values (numbers only, no video)

Pipeline: the frozen R0 runtime config (``configs/deployment/round1_classical.yaml``) with the
full-face skin mask (``roi.ids=['full_skin']``, F1-CHROM as evaluated in D50-D69), run frame by
frame through ``HrPipeline`` exactly as offline. The value shown is the pipeline's CHROM output; it
is only shown when the pipeline marks it valid, otherwise the reason is shown (warming up, no face,
low quality, ...). Nothing is recorded unless ``--log`` is given, and then only numbers.

Keys: space = start / pause measuring, r = reset, m = mirror view, q / Esc = quit.
Research prototype only: not a medical device; development MAE on SRMC is about 11 bpm.
"""

from __future__ import annotations

import argparse
import csv
import sys
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

from facevitals.contracts import Validity
from facevitals.roi.full_skin import SCHEME, full_skin_mask
from facevitals.rppg.classical.extract import extract_waveform
from facevitals.runtime import HrPipeline, apply_overrides, load_config

CFG = Path("configs/deployment/round1_classical.yaml")
OVERRIDES = ["roi.ids=['full_skin']"]  # F1-CHROM
METHOD = "chrom"
PANEL_W, H = 420, 720
BG, FG, DIM, ACCENT, WARN, GOOD = (24, 24, 28), (235, 235, 235), (140, 140, 150), (90, 170, 255), (60, 160, 240), (120, 210, 120)
MESSAGES = {
    Validity.WARMING_UP: "Warming up - keep still",
    Validity.NO_FACE: "No face - look at the camera",
    Validity.TARGET_LOST: "Face lost - look at the camera",
    Validity.LOW_QUALITY: "Low signal quality - keep still, even light",
    Validity.INSUFFICIENT_SAMPLES: "Not enough data yet",
    Validity.DROPPED_FRAMES: "Frames dropped - waiting",
    Validity.UNSUPPORTED_SAMPLING: "Camera frame rate too low",
    Validity.OUT_OF_RANGE: "Estimate outside 40-180 bpm",
    Validity.STALE: "Waiting for a fresh estimate",
}


@dataclass
class ViewState:
    measuring: bool = False
    hr: float | None = None
    message: str = "Press SPACE to start"
    progress: float = 0.0  # warm-up fraction of the 10 s window
    fps: float = float("nan")
    history: deque = field(default_factory=lambda: deque(maxlen=120))  # (t, hr or None)
    wave: np.ndarray | None = None
    session_values: list = field(default_factory=list)


def _text(img, s, org, scale=0.6, color=FG, thick=1):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def render_panel(st: ViewState, height: int = H, width: int = PANEL_W) -> np.ndarray:
    """Right-hand information panel (BGR)."""
    p = np.full((height, width, 3), BG, np.uint8)
    _text(p, "FaceVitals - live heart rate", (20, 40), 0.7, FG, 2)
    _text(p, "F1-CHROM (full-face skin, CHROM)", (20, 66), 0.5, DIM)
    big = f"{st.hr:.0f}" if st.hr is not None else "--"
    _text(p, big, (20, 180), 3.2, GOOD if st.hr is not None else DIM, 6)
    (tw, _), _ = cv2.getTextSize(big, cv2.FONT_HERSHEY_SIMPLEX, 3.2, 6)
    _text(p, "bpm", (20 + tw + 14, 180), 0.9, DIM, 2)
    _text(p, st.message, (20, 225), 0.55, WARN if st.hr is None else FG)
    # warm-up bar
    x0, y0, bw = 20, 245, width - 40
    cv2.rectangle(p, (x0, y0), (x0 + bw, y0 + 10), (60, 60, 66), -1)
    cv2.rectangle(p, (x0, y0), (x0 + int(bw * np.clip(st.progress, 0, 1)), y0 + 10), ACCENT, -1)
    _text(p, "signal window (10 s)", (20, 275), 0.45, DIM)
    # pulse waveform
    _text(p, "pulse signal (last window, display only)", (20, 310), 0.45, DIM)
    wy, wh = 320, 100
    cv2.rectangle(p, (x0, wy), (x0 + bw, wy + wh), (40, 40, 46), -1)
    if st.wave is not None and len(st.wave) > 2 and np.std(st.wave) > 0:
        w = (st.wave - st.wave.mean()) / (3 * st.wave.std())
        xs = np.linspace(x0, x0 + bw, len(w))
        ys = wy + wh / 2 - np.clip(w, -1, 1) * wh / 2 * 0.9
        cv2.polylines(p, [np.column_stack([xs, ys]).astype(np.int32)], False, ACCENT, 2, cv2.LINE_AA)
    # HR trend
    _text(p, "heart rate, last 2 min", (20, 450), 0.45, DIM)
    ty, th = 460, 130
    cv2.rectangle(p, (x0, ty), (x0 + bw, ty + th), (40, 40, 46), -1)
    lo, hi = 40.0, 160.0
    for v in (60, 80, 100, 120, 140):
        yy = int(ty + th - (v - lo) / (hi - lo) * th)
        cv2.line(p, (x0, yy), (x0 + bw, yy), (55, 55, 62), 1)
        _text(p, str(v), (x0 + bw - 32, yy - 3), 0.35, DIM)
    pts = list(st.history)
    if pts:
        t_end = pts[-1][0]
        seg = []
        for t, v in pts:
            if v is None:
                if len(seg) > 1:
                    cv2.polylines(p, [np.array(seg, np.int32)], False, GOOD, 2, cv2.LINE_AA)
                seg = []
                continue
            x = x0 + bw - (t_end - t) / 120.0 * bw
            seg.append((x, ty + th - (np.clip(v, lo, hi) - lo) / (hi - lo) * th))
        if len(seg) > 1:
            cv2.polylines(p, [np.array(seg, np.int32)], False, GOOD, 2, cv2.LINE_AA)
        elif len(seg) == 1:
            cv2.circle(p, tuple(int(c) for c in seg[0]), 3, GOOD, -1)
    if st.session_values:
        _text(p, f"session median {np.median(st.session_values):.0f} bpm  ({len(st.session_values)} values)",
              (20, 620), 0.5, FG)
    _text(p, f"camera {st.fps:.1f} fps" if np.isfinite(st.fps) else "camera -- fps", (20, 650), 0.45, DIM)
    _text(p, "SPACE start/pause   R reset   M mirror   Q quit", (20, 678), 0.45, DIM)
    _text(p, "Research prototype - not a medical device", (20, 702), 0.45, (110, 110, 200))
    return p


def _overlay(bgr: np.ndarray, fr, active: bool) -> None:
    """Face box and the F1 skin mask (as used for the signal) on the camera view (in place)."""
    tg = fr.target
    if tg is None:
        return
    x, y, w, h = (round(v) for v in tg.bbox_xywh)
    cv2.rectangle(bgr, (x, y), (x + w, y + h), (255, 255, 255) if active else (150, 150, 150), 2)
    if tg.landmarks_xy is not None and tg.landmark_scheme == SCHEME:
        m = full_skin_mask(tg.landmarks_xy, bgr.shape[:2])
        if m is not None:
            mask, mx, my = m
            hh, ww = bgr.shape[:2]
            fx0, fy0, fx1, fy1 = max(mx, 0), max(my, 0), min(mx + mask.shape[1], ww), min(my + mask.shape[0], hh)
            if fx0 < fx1 and fy0 < fy1:
                sub = mask[fy0 - my:fy1 - my, fx0 - mx:fx1 - mx]
                roi = bgr[fy0:fy1, fx0:fx1]
                tint = np.zeros_like(roi)
                tint[:] = (120, 200, 60) if active else (130, 130, 130)
                roi[sub] = cv2.addWeighted(roi, 0.75, tint, 0.25, 0)[sub]


def _wave(pipe: HrPipeline) -> np.ndarray | None:
    """CHROM waveform of the current window, display only (same filters as the estimator)."""
    est = pipe.signal.estimator
    bw = pipe.signal.buffer.window()
    if not bw.roi_ready.any():
        return None
    k = int(np.argmax(bw.roi_ready))
    try:
        c = extract_waveform(bw.window, METHOD, bw.window.roi_ids[k], band=est.band, max_gap_s=est.max_gap_s,
                             max_fill_frac=est.max_fill_frac, detrend=est.detrend,
                             detrend_cutoff_hz=est.detrend_cutoff_hz, bandpass_order=est.bandpass_order)
    except Exception:  # noqa: BLE001 - display only
        return None
    return None if not c.valid.all() else np.asarray(c.values, float)


def run(frames, pipe: HrPipeline, show: bool = True, log_path: Path | None = None, start: bool = False,
        mirror: bool = True, on_update=None, win_s: float = 10.0) -> ViewState:
    st = ViewState(measuring=start, message="Measuring..." if start else "Press SPACE to start")
    t_fps = deque(maxlen=30)
    writer, fh = None, None
    if log_path is not None:
        fh = open(log_path, "w", newline="")  # noqa: SIM115 - closed below
        writer = csv.writer(fh)
        writer.writerow(["time_s", "hr_bpm", "validity"])
    t0 = None
    try:
        for frame in frames:
            t_fps.append(time.monotonic())
            if len(t_fps) > 2:
                st.fps = (len(t_fps) - 1) / (t_fps[-1] - t_fps[0])
            t0 = frame.timestamp_s if t0 is None else t0
            fr = None
            if st.measuring:
                fr, _rec, u = pipe.process(frame)
                bw = pipe.signal.buffer.window()
                st.progress = float(np.max(bw.roi_span_s) / win_s) if len(bw.roi_span_s) else 0.0
                if u is not None:
                    res = u.results[METHOD]
                    ok = res.validity == Validity.OK and res.value is not None
                    st.hr = float(res.value) if ok else None
                    st.message = "Measuring - keep still" if ok else MESSAGES.get(res.validity, res.validity.value)
                    st.history.append((frame.timestamp_s - t0, st.hr))
                    if ok:
                        st.session_values.append(st.hr)
                    st.wave = _wave(pipe)
                    if writer is not None:
                        writer.writerow([f"{frame.timestamp_s - t0:.2f}", "" if st.hr is None else f"{st.hr:.1f}",
                                         res.validity.value])
                    if on_update is not None:
                        on_update(u, st)
            if not show:
                continue
            bgr = cv2.cvtColor(np.asarray(frame.rgb), cv2.COLOR_RGB2BGR)
            if fr is not None:
                _overlay(bgr, fr, st.hr is not None)
            if mirror:
                bgr = cv2.flip(bgr, 1)  # display only; the pipeline sees the unmirrored frame
            scale = H / bgr.shape[0]
            view = cv2.resize(bgr, (int(bgr.shape[1] * scale), H))
            cv2.imshow("FaceVitals live HR", np.hstack([view, render_panel(st)]))
            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                st.measuring = not st.measuring
                st.message = "Measuring..." if st.measuring else "Paused - press SPACE"
                if not st.measuring:
                    pipe.reset()
                    st.hr, st.progress, st.wave = None, 0.0, None
            if key == ord("r"):
                pipe.reset()
                st.hr, st.progress, st.wave = None, 0.0, None
                st.history.clear()
                st.session_values.clear()
                st.message = "Reset - measuring..." if st.measuring else "Press SPACE to start"
            if key == ord("m"):
                mirror = not mirror
    finally:
        if fh is not None:
            fh.close()
        if show:
            cv2.destroyAllWindows()
    return st


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Live HR viewer (F1-CHROM).")
    p.add_argument("--camera", type=int, default=0)
    p.add_argument("--source", type=Path, help="video file instead of the camera")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=float, default=30.0)
    p.add_argument("--log", type=Path, help="save HR values to a CSV (numbers only)")
    p.add_argument("--headless", action="store_true", help="no window; print updates (testing)")
    a = p.parse_args(argv)
    cfg = apply_overrides(load_config(CFG), OVERRIDES)
    pipe = HrPipeline.from_config(cfg)
    from facevitals.acquisition import CameraSource, VideoFileSource

    src = VideoFileSource(a.source) if a.source else CameraSource(a.camera, width=a.width, height=a.height,
                                                                     fps=a.fps)

    def report(u, st):
        r = u.results[METHOD]
        print(f"{u.output_timestamp_s:7.1f} s  {r.validity.value:14s} "
              f"{'' if st.hr is None else f'{st.hr:5.1f} bpm'}", file=sys.stderr)

    try:
        with src:
            st = run(src, pipe, show=not a.headless, log_path=a.log, start=a.headless,
                     on_update=report if a.headless else None, win_s=float(cfg["buffer"]["observation_window_s"]))
    finally:
        pipe.close()
    if st.session_values:
        print(f"session: {len(st.session_values)} valid updates, median {np.median(st.session_values):.1f} bpm",
              file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
