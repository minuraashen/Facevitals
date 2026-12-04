"""FaceVitals Round 1: interactive heart-rate app (recorded video or live camera).

The organizers evaluate with recorded videos *and* a live camera feed (training session, docs/11 §1; rule book
§2.1 "offline and online (live-stream) inference"). This app runs the same frozen pipeline as
process_round1.py, frame by frame, and shows:
  * the video with the face box and the measurement regions (full-skin mask, forehead, cheeks),
  * the pulse signal, the spectrum of the latest window with the chosen peak, and the HR over time,
  * the live HR (updated every second after the first 8 s window), and at the end the final clip HR,
    which is the scored number (one HR per whole video),
  * processing speed (frames per second, front-end ms per frame, back-end ms per update).

Usage (from the repo root, inside .venv):
  python app_round1.py                                   # launcher window: choose a video or the camera
  python app_round1.py --video path/to/clip.mp4          # analyse a recorded video (real-time playback)
  python app_round1.py --camera 0 --seconds 30           # live camera, 30 s session (q to stop early)
  python app_round1.py --video clip.mp4 --condition c1_50 --record     # under a constraint, record the display
Keys: q / Esc stop, p pause (video).
Outputs (outputs/app/<name>_<condition>_<time>/): processed_output.csv, summary.json, and with --record the
display as app_display.mp4; for the camera also the raw session video target_video.mp4.
Constraints: base, c1_50, c1_50_auto, c4_640x480, c4_320x240, c5_ondevice; c5 (H.264 500 kbps, 10 fps) is
available for recorded videos (the clip is encoded first, as in process_round1.py).
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from pathlib import Path

REPO = Path(__file__).resolve().parent
sys.path.insert(0, str(REPO))
os.environ.setdefault("GLOG_minloglevel", "2")

import cv2            # noqa: E402
import numpy as np    # noqa: E402

from facevitals import export                                     # noqa: E402
from facevitals.constraints import ONDEVICE, c5_encode, parse_condition   # noqa: E402
from facevitals.live import LiveHR                                 # noqa: E402
from facevitals.pipeline import per_second_table                   # noqa: E402
from facevitals.roi import OVAL, REGIONS                           # noqa: E402
from facevitals.video import iter_frames                           # noqa: E402

CONDITIONS = ["base", "c1_50", "c1_50_auto", "c4_640x480", "c4_320x240", "c5", ONDEVICE]
LIVE_CONDITIONS = [c for c in CONDITIONS if c != "c5"]
W, H = 1280, 720
VID = (10, 50, 800, 600)                 # x, y, w, h of the video area
COL = dict(bg=(24, 24, 28), panel=(38, 38, 44), text=(235, 235, 235), dim=(150, 150, 150), skin=(80, 200, 80),
           roi=(0, 200, 255), box=(255, 180, 60), pulse=(80, 220, 255), spec=(120, 200, 120), peak=(60, 60, 255),
           hr=(255, 160, 80), warn=(60, 170, 255))


# ---------------------------------------------------------------- drawing
def put(img, text, x, y, scale=0.55, color=COL["text"], thick=1):
    cv2.putText(img, text, (int(x), int(y)), cv2.FONT_HERSHEY_SIMPLEX, scale, color, thick, cv2.LINE_AA)


def plot(img, rect, x, y, color, title, ylim=None, marker=None, xlabel="", xticks=None):
    """Line plot of y(x) inside rect = (x0, y0, w, h); optional x tick labels and y limits labels."""
    x0, y0, w, h = rect
    cv2.rectangle(img, (x0, y0), (x0 + w, y0 + h), COL["panel"], -1)
    put(img, title, x0 + 6, y0 + 16, 0.45, COL["dim"])
    if xlabel:
        put(img, xlabel, x0 + 6, y0 + h - 6, 0.38, COL["dim"])
    x, y = np.asarray(x, float), np.asarray(y, float)
    ok = np.isfinite(x) & np.isfinite(y)
    if ok.sum() < 2:
        return
    x, y = x[ok], y[ok]
    lo, hi = ylim if ylim else (np.min(y), np.max(y))
    if hi - lo < 1e-9:
        hi = lo + 1.0
    if ylim:
        put(img, f"{hi:g}", x0 + w - 30, y0 + 30, 0.35, COL["dim"])
        put(img, f"{lo:g}", x0 + w - 30, y0 + h - 18, 0.35, COL["dim"])
    for tx in (xticks or []):
        if x[0] <= tx <= x[-1]:
            px_ = x0 + 4 + (tx - x[0]) / max(x[-1] - x[0], 1e-9) * (w - 8)
            cv2.line(img, (int(px_), y0 + h - 4), (int(px_), y0 + h - 9), COL["dim"], 1)
            put(img, f"{tx:g}", px_ - 9, y0 + h - 12, 0.33, COL["dim"])
    xs = x0 + 4 + (x - x[0]) / max(x[-1] - x[0], 1e-9) * (w - 8)
    ys = y0 + h - 6 - (np.clip(y, lo, hi) - lo) / (hi - lo) * (h - 28)
    cv2.polylines(img, [np.stack([xs, ys], 1).astype(np.int32)], False, color, 1, cv2.LINE_AA)
    if marker is not None:
        mx = x0 + 4 + (marker - x[0]) / max(x[-1] - x[0], 1e-9) * (w - 8)
        cv2.line(img, (int(mx), y0 + 22), (int(mx), y0 + h - 4), COL["peak"], 1)


def draw_video(canvas, frame, L, box):
    x0, y0, w, h = VID
    fh, fw = frame.shape[:2]
    s = min(w / fw, h / fh)
    dw, dh = int(fw * s), int(fh * s)
    ox, oy = x0 + (w - dw) // 2, y0 + (h - dh) // 2
    canvas[oy:oy + dh, ox:ox + dw] = cv2.resize(frame, (dw, dh), interpolation=cv2.INTER_AREA)
    if L is not None:
        P = (np.asarray(L) * s + [ox, oy]).astype(np.int32)
        cv2.polylines(canvas, [P[OVAL]], True, COL["skin"], 1, cv2.LINE_AA)
        for idx in REGIONS.values():
            cv2.polylines(canvas, [P[idx]], True, COL["roi"], 1, cv2.LINE_AA)
    if box is not None and np.all(np.isfinite(box)):
        bx, by, bw, bh = (np.asarray(box, float) * s + [ox, oy, 0, 0]).astype(int)
        cv2.rectangle(canvas, (bx, by), (bx + bw, by + bh), COL["box"], 1)


def render(eng: LiveHR, frame, L, box, source, fps_proc, paused=False, final=None):
    c = np.full((H, W, 3), COL["bg"], np.uint8)
    put(c, "FaceVitals  |  Round 1 heart rate (rPPG, frozen pipeline v2)", 12, 30, 0.7, COL["text"], 2)
    put(c, f"source: {source}   condition: {eng.condition}", 820, 30, 0.45, COL["dim"])
    if frame is not None:
        draw_video(c, frame, L, box)
    if L is None and frame is not None:
        put(c, "no face", VID[0] + 12, VID[1] + 28, 0.7, COL["warn"], 2)
    px = 825
    res = eng.res
    if final is not None:
        put(c, "FINAL clip HR", px, 80, 0.6, COL["dim"])
        put(c, f"{final.clip_hr:5.1f} bpm" if final else "no signal", px, 130, 1.5, COL["hr"], 3)
        if final:
            put(c, f"physics only {final.clip_hr_raw:.1f}   confidence {final.confidence:.2f}", px, 158, 0.5, COL["dim"])
    elif res is not None:
        put(c, "live HR (last window)", px, 80, 0.6, COL["dim"])
        put(c, f"{eng.hr_hist[-1][1]:5.1f} bpm", px, 130, 1.5, COL["hr"], 3)
        put(c, f"clip so far {res.clip_hr:.1f}   confidence {res.confidence:.2f}", px, 158, 0.5, COL["dim"])
    else:
        put(c, "warming up", px, 80, 0.6, COL["dim"])
        put(c, f"{eng.warmup_left_s():4.1f} s", px, 130, 1.3, COL["warn"], 2)
        put(c, f"first HR after one {eng.cfg.back.win_s:.0f} s window", px, 158, 0.5, COL["dim"])
    r = final if final else res
    if r is not None and r.bvp is not None and len(r.bvp) > 2:
        k = r.bvp_t >= r.bvp_t[-1] - 10
        plot(c, (px, 180, 445, 140), r.bvp_t[k], r.bvp[k], COL["pulse"], "pulse signal (CHROM, full skin, last 10 s)", xlabel="time")
    else:
        plot(c, (px, 180, 445, 140), [], [], COL["pulse"], "pulse signal (CHROM, full skin, last 10 s)")
    if r is not None and r.window_spectra is not None and len(r.window_spectra):
        sp = r.window_spectra[-1]
        hr_mark = float(r.hr[-1]) if len(r.hr) else float(r.grid[np.argmax(sp)])   # the HR being reported
        plot(c, (px, 330, 445, 140), r.grid, sp, COL["spec"], "spectrum of the latest 8 s window, red = reported HR",
             marker=hr_mark, xticks=(60, 90, 120, 150))
    else:
        plot(c, (px, 330, 445, 140), [], [], COL["spec"], "spectrum of the latest 8 s window (40-180 bpm)")
    if final is not None and final:
        plot(c, (px, 480, 445, 140), final.t, final.hr, COL["hr"], "HR track over the recording (bpm, 40-180)", ylim=(40, 180), xlabel="time")
    else:
        h = np.array(eng.hr_hist) if eng.hr_hist else np.zeros((0, 2))
        plot(c, (px, 480, 445, 140), h[:, 0] if len(h) else [], h[:, 1] if len(h) else [], COL["hr"],
             "live HR history (bpm, 40-180)", ylim=(40, 180), xlabel="time")
    fe = np.mean(eng.frontend_ms[-30:]) if eng.frontend_ms else 0.0
    put(c, f"processing {fps_proc:4.1f} fps   front end {fe:5.1f} ms/frame   back end {eng.update_ms:5.0f} ms/update",
        12, H - 40, 0.5, COL["dim"])
    put(c, f"collected {eng.collected_s():5.1f} s   keys: q stop" + ("   p pause" if source.startswith("video") else "")
        + ("   [PAUSED]" if paused else ""), 12, H - 16, 0.5, COL["dim"])
    if final is not None:
        put(c, "done - results saved; press any key to close", px, H - 16, 0.5, COL["warn"])
    return c


# ---------------------------------------------------------------- sources
def camera_frames(index: int, seconds: float, raw_writer_holder: dict):
    cap = cv2.VideoCapture(index, cv2.CAP_DSHOW) if os.name == "nt" else cv2.VideoCapture(index)
    if not cap.isOpened():
        raise IOError(f"cannot open camera {index}")
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    cap.set(cv2.CAP_PROP_FPS, 30)
    t0 = time.perf_counter()
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                break
            t = time.perf_counter() - t0
            if seconds and t > seconds:
                break
            if raw_writer_holder.get("path") and raw_writer_holder.get("w") is None:
                raw_writer_holder["w"] = cv2.VideoWriter(raw_writer_holder["path"], cv2.VideoWriter_fourcc(*"mp4v"),
                                                         30.0, (f.shape[1], f.shape[0]))
            if raw_writer_holder.get("w") is not None:
                raw_writer_holder["w"].write(f)
            yield t, f
    finally:
        cap.release()


# ---------------------------------------------------------------- main loop
def run(args) -> dict:
    cond = args.condition
    if args.camera is not None and cond == "c5":
        raise SystemExit("c5 (H.264 stream) needs a recorded video; for live use choose c5_ondevice")
    stem = Path(args.video).stem if args.video else f"camera{args.camera}"
    out = Path(args.out) if args.out else REPO / "outputs" / "app" / f"{stem}_{cond}_{time.strftime('%Y%m%d-%H%M%S')}"
    out.mkdir(parents=True, exist_ok=True)
    eng = LiveHR(cond, name=os.path.basename(args.video) if args.video else stem, seed_key=stem)
    tmp = None
    raw = {}
    if args.video:
        src = args.video
        if cond == "c5":                                        # real H.264 encode first, as process_round1 does
            tmp, _ = c5_encode(src, parse_condition(cond)["c5"], eng.cfg.c5, tempfile.gettempdir())
            src = tmp
        frames = iter_frames(src, eng.cfg.front.max_fps)
        source = f"video {Path(args.video).name}"
    else:
        raw["path"] = str(out / "target_video.mp4")
        frames = camera_frames(args.camera, args.seconds, raw)
        source = f"camera {args.camera}"
    show = not args.no_display
    rec = None
    wall0 = time.perf_counter()
    n, paused, fps_proc, last = 0, False, 0.0, (None, None, None)
    tick = time.perf_counter()
    try:
        for t, f in frames:
            if show and args.video and not args.fast:            # play recorded video at its real speed
                lag = t - (time.perf_counter() - wall0)
                if lag > 0:
                    time.sleep(lag)
            eng.push(t, f)
            eng.maybe_update()
            n += 1
            if eng.emitted:
                _, fr, L, box = eng.emitted[-1]
                last = (fr, L, box)
                eng.emitted.clear()
            if time.perf_counter() - tick > 0.5:
                fps_proc = n / (time.perf_counter() - wall0)
                tick = time.perf_counter()
            if show:
                canvas = render(eng, *last, source, fps_proc, paused)
                if args.record:
                    if rec is None:
                        rec = cv2.VideoWriter(str(out / "app_display.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (W, H))
                    rec.write(canvas)
                cv2.imshow("FaceVitals", canvas)
                k = cv2.waitKey(1) & 0xFF
                if k in (ord("q"), 27):
                    break
                if k == ord("p") and args.video:
                    paused = True
                    while paused:
                        k = cv2.waitKey(50) & 0xFF
                        if k in (ord("p"), ord("q"), 27):
                            paused = False
                    wall0 = time.perf_counter() - t                  # resume playback clock
                    if k in (ord("q"), 27):
                        break
    finally:
        if raw.get("w") is not None:
            raw["w"].release()
        if tmp:
            try:
                os.remove(tmp)
            except OSError:
                pass
    final, arrays = eng.finish()
    wall = time.perf_counter() - wall0
    rows = per_second_table(final)
    export.write_output_csv(str(out / "processed_output.csv"), {cond: rows})
    summ = dict(source=str(args.video or f"camera {args.camera}"), condition=cond, frames=n,
                duration_s=round(float(arrays["t"][-1] - arrays["t"][0]), 2) if len(arrays["t"]) > 1 else 0.0,
                clip_hr_bpm=None if final is None else round(final.clip_hr, 1),
                clip_hr_raw_bpm=None if final is None else round(final.clip_hr_raw, 1),
                confidence=None if final is None else round(final.confidence, 3),
                flags=["NO_SIGNAL"] if final is None else final.flags,
                processing_fps=round(n / wall, 1) if wall > 0 else None,
                frontend_ms_per_frame=round(float(np.median(eng.frontend_ms)), 2) if eng.frontend_ms else None,
                backend_ms_per_update=round(eng.update_ms, 1), output_dir=str(out))
    (out / "summary.json").write_text(json.dumps(summ, indent=2))
    if show:
        canvas = render(eng, *last, source, fps_proc, final=final if final is not None else False)
        if rec is not None:
            for _ in range(60):                                   # hold the final screen 2 s in the recording
                rec.write(canvas)
            rec.release()
        cv2.imshow("FaceVitals", canvas)
        cv2.waitKey(0 if not args.auto_close else 1500)
        cv2.destroyAllWindows()
    print(json.dumps(summ, indent=2))
    return summ


# ---------------------------------------------------------------- launcher
def launcher():
    """Small start window: choose a recorded video or the camera, the condition and options."""
    import tkinter as tk
    from tkinter import filedialog, ttk
    root = tk.Tk()
    root.title("FaceVitals - Round 1 heart rate")
    v = dict(src=tk.StringVar(value="video"), path=tk.StringVar(), cam=tk.IntVar(value=0), secs=tk.IntVar(value=30),
             cond=tk.StringVar(value="base"), rec=tk.BooleanVar(value=False))
    chosen = {}
    pad = dict(padx=8, pady=4, sticky="w")
    ttk.Label(root, text="Source").grid(row=0, column=0, **pad)
    ttk.Radiobutton(root, text="Recorded video", variable=v["src"], value="video").grid(row=0, column=1, **pad)
    ttk.Radiobutton(root, text="Live camera", variable=v["src"], value="camera").grid(row=0, column=2, **pad)
    ttk.Label(root, text="Video file").grid(row=1, column=0, **pad)
    ttk.Entry(root, textvariable=v["path"], width=48).grid(row=1, column=1, columnspan=2, **pad)
    ttk.Button(root, text="Browse...", command=lambda: v["path"].set(filedialog.askopenfilename(
        filetypes=[("Video", "*.mp4 *.mov *.MOV *.avi *.mkv *.m4v"), ("All", "*.*")]))).grid(row=1, column=3, **pad)
    ttk.Label(root, text="Camera index / seconds").grid(row=2, column=0, **pad)
    ttk.Spinbox(root, from_=0, to=9, textvariable=v["cam"], width=5).grid(row=2, column=1, **pad)
    ttk.Spinbox(root, from_=10, to=600, textvariable=v["secs"], width=6).grid(row=2, column=2, **pad)
    ttk.Label(root, text="Condition").grid(row=3, column=0, **pad)
    ttk.Combobox(root, textvariable=v["cond"], values=CONDITIONS, state="readonly", width=16).grid(row=3, column=1, **pad)
    ttk.Checkbutton(root, text="Record the display (demo video)", variable=v["rec"]).grid(row=4, column=1, columnspan=2, **pad)

    def start():
        chosen.update({k: x.get() for k, x in v.items()})
        root.destroy()
    ttk.Button(root, text="Start", command=start).grid(row=5, column=1, **pad)
    root.mainloop()
    if not chosen:
        return None
    a = argparse.Namespace(video=None, camera=None, seconds=chosen["secs"], condition=chosen["cond"],
                           record=chosen["rec"], fast=False, no_display=False, auto_close=False, out=None)
    if chosen["src"] == "video":
        if not chosen["path"]:
            return None
        a.video = chosen["path"]
    else:
        a.camera = int(chosen["cam"])
    return a


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--video", help="recorded video file")
    src.add_argument("--camera", type=int, help="camera index (live)")
    ap.add_argument("--seconds", type=float, default=30.0, help="camera session length (0 = until q)")
    ap.add_argument("--condition", default="base", choices=CONDITIONS)
    ap.add_argument("--record", action="store_true", help="record the display to app_display.mp4 (demo video)")
    ap.add_argument("--fast", action="store_true", help="recorded video: process as fast as possible")
    ap.add_argument("--no-display", action="store_true", help="no window (testing / batch)")
    ap.add_argument("--auto-close", action="store_true", help="close the window by itself at the end")
    ap.add_argument("--out", help="output folder")
    a = ap.parse_args(argv)
    if a.video is None and a.camera is None:
        a = launcher()
        if a is None:
            return
    run(a)


if __name__ == "__main__":
    main()
