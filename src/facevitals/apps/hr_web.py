"""FaceVitals app in the browser: record 30 s with the camera, then show one final heart rate.

Method: the patch network (D113 to D115), the best of our methods on 50 new people (D114). It shows its result only if
it is sure enough; otherwise the page says "Not sure, please record again". The small live values come from F1+.

    python -m facevitals.apps.hr_web                  # opens http://127.0.0.1:8765 in the browser
    python -m facevitals.apps.hr_web --camera 1       # start with another camera (it can also be changed on the page)
    python -m facevitals.apps.hr_web --video clip.mp4 # use a whole recorded video instead of the camera

``--video`` trusts the times written in the file. About 1 in 4 MCD-rPPG files has a wrong frame rate, which gives a wrong
heart rate (D112); the benchmarks use the separate time files of that dataset.

The camera must give at least 20 pictures per second, and the light must be steady: light that gets brighter and darker in
a rhythm can be mistaken for a pulse (D115).

The recording rules are ``session.Session``; this file adds the page and the method. Python reads the camera, and the page
gets a preview and the numbers. Everything stays on this computer: the server listens on 127.0.0.1 only, refuses
requests from other websites, needs no internet, and never writes video to disk.

The camera is released on the result screen, and when no page has been open for a few seconds.
Stop the app with Ctrl+C. Research prototype, not a medical device; tested on recordings of two datasets, not on other webcams.
"""

from __future__ import annotations

import argparse
import json
import math
import queue
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import cv2
import numpy as np

from facevitals.acquisition.app_video import iter_frames, probe
from facevitals.apps.session import MAX_S, RECORD_S, Session, open_camera, report
from facevitals.methods.patch_net.core import FILE
from facevitals.methods.patch_net.live import PatchNetEngine

WEB = Path(__file__).with_name("web")
FILES = {  # the only files served
    "/": ("index.html", "text/html; charset=utf-8"),
    "/app.css": ("app.css", "text/css; charset=utf-8"),
    "/app.js": ("app.js", "text/javascript; charset=utf-8"),
    "/icon.svg": ("icon.svg", "image/svg+xml"),
    "/red-hat-display.woff2": ("red-hat-display.woff2", "font/woff2"),
    "/red-hat-text.woff2": ("red-hat-text.woff2", "font/woff2"),
}
COMMANDS = ("start", "cancel", "camera", "retry")
IDLE_S = 10.0  # no page for this long: release the camera
PREVIEW_S = 1 / 15
PREVIEW_H = 540
MAX_CAMERAS = 5


def _nums(x, digits=3) -> list:
    return [round(float(v), digits) for v in np.nan_to_num(np.asarray(x, float))]


def result_json(s: Session) -> dict:
    """What the result screen shows: the final HR, the last 10 s of pulse signal and the HR track."""
    r = s.result
    k = r.bvp_t >= r.bvp_t[-1] - 10
    track = np.asarray(r.hr, float)
    track = track[np.isfinite(track)]
    return {"hr": round(s.hr), "wave_t": _nums(r.bvp_t[k]), "wave": _nums(r.bvp[k], 5), "track": _nums(track, 1),
            "low": round(float(track.min())), "high": round(float(track.max()))}


class App:
    """Owns the camera and the measurement. ``run`` stays on the main thread (macOS camera, MediaPipe);
    the page's requests only read ``state()`` and ``jpeg``, and queue commands."""

    def __init__(self, camera=0, seconds=RECORD_S, video: Path | None = None, show_live=True,
                 session: Session | None = None, opener=open_camera):
        self.camera, self.video, self.show_live, self.opener = camera, video, show_live, opener
        self.s = session or Session(seconds=None if video else seconds, engine=PatchNetEngine)
        self.total = seconds
        if video:
            info = probe(str(video))
            self.total = info["frames"] / (info["fps"] or 30.0)
        self.cap, self.clip, self.error = None, None, ""
        self.commands: queue.Queue[str] = queue.Queue()
        self.last_seen = time.monotonic()
        self.stop = threading.Event()
        self.jpeg, self.jpeg_n, self.fresh = b"", 0, threading.Condition()
        self._last_preview = 0.0
        self._publish()

    # -- read by the page ------------------------------------------------------------------------------------------
    def state(self) -> dict:
        self.last_seen = time.monotonic()
        return self._state

    def _publish(self) -> None:
        s = self.s
        recording = s.state == "recording"
        live = s.live_hr if recording and self.show_live else None
        self._state = {
            "state": s.state, "total": round(self.total, 1), "elapsed": round(min(s.elapsed, self.total), 2),
            "face_lost": recording and s.face_lost, "show_live": self.show_live,
            "live": None if live is None or not math.isfinite(live) else round(live),
            "problem": s.problem, "error": self.error, "video": self.video is not None,
            "camera": self.camera, "camera_on": self.cap is not None,
            "result": self._result if s.state == "done" and s.hr is not None else None}

    _result: dict | None = None

    # -- main thread -----------------------------------------------------------------------------------------------
    def _release(self) -> None:
        if self.cap is not None:
            self.cap.release()
            self.cap = None

    def _reset(self) -> None:
        self.s.close()
        self.s = Session(seconds=self.s.seconds, engine=self.s.engine)
        self.clip = None

    def command(self, name: str) -> None:
        busy = self.s.state == "recording"
        if name == "start" and not busy and (self.video or self.cap is not None):
            self.s.start()
            self.clip = iter_frames(str(self.video)) if self.video else None
        elif name == "cancel":
            self._reset()
        elif name == "retry":
            self.error = ""
        elif name == "camera" and not busy and not self.video:
            self._release()
            self.error = ""
            for i in range(1, MAX_CAMERAS + 1):  # the next one that opens; back to the same one if it is the only one
                index = (self.camera + i) % MAX_CAMERAS
                self.cap = self.opener(index)
                if self.cap is not None:
                    self.camera = index
                    return
            self.error = "No camera could be opened."

    def _finish(self) -> None:
        self.s.state = "processing"
        self._publish()
        self.s.process()
        self._result = result_json(self.s) if self.s.hr is not None else None
        report(self.s)

    def _preview(self, frame: np.ndarray) -> None:
        now = time.monotonic()
        if now - self._last_preview < PREVIEW_S:
            return
        self._last_preview = now
        h, w = frame.shape[:2]
        small = cv2.resize(frame, (max(1, w * PREVIEW_H // h), PREVIEW_H), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.fresh:
                self.jpeg, self.jpeg_n = buf.tobytes(), self.jpeg_n + 1
                self.fresh.notify_all()

    def _next_frame(self):
        """(t, frame), or None when there is nothing to read now."""
        if self.video:
            if self.s.state != "recording":
                return None
            item = next(self.clip, None)
            if item is None:
                self._finish()
            return item
        wanted = not (self.s.state == "done" and self.s.hr is not None)
        if not wanted or self.error:
            self._release()
            return None
        if self.cap is None:
            self.cap = self.opener(self.camera)
            if self.cap is None:
                self.error = f"Camera {self.camera} could not be opened."
                return None
        ok, frame = self.cap.read()
        if ok:
            return time.perf_counter(), frame
        self._release()
        self._reset()  # an interrupted recording gives no result
        self.error = "The camera stopped."
        return None

    def step(self) -> bool:
        """One turn of the main loop; False when there was no frame."""
        while not self.commands.empty():
            self.command(self.commands.get())
        if time.monotonic() - self.last_seen > IDLE_S:
            self._release()
            if self.s.state == "recording":
                self._reset()
            self._publish()
            return False
        item = self._next_frame()
        if item is not None:
            t, frame = item
            if self.s.state == "recording":
                self.s.push(t, frame)
                if self.s.state == "processing":
                    self._finish()
            self._preview(frame)
        self._publish()
        return item is not None

    def run(self) -> None:
        try:
            while not self.stop.is_set():
                if not self.step():
                    time.sleep(0.05)
        finally:
            self.stop.set()
            self.s.close()
            self._release()


class Handler(BaseHTTPRequestHandler):
    app: App

    def log_message(self, *args) -> None:  # keep the terminal for results
        pass

    def _allowed(self) -> bool:
        """Only this app's own page: blocks other websites, including ones that rename themselves to 127.0.0.1."""
        port = self.server.server_address[1]
        ok = (self.headers.get("Host") in (f"127.0.0.1:{port}", f"localhost:{port}")
              and self.headers.get("Sec-Fetch-Site", "none") in ("same-origin", "none"))
        if not ok:
            self._send(403, b"", "text/plain")
        return ok

    def _head(self, code: int, ctype: str, length: int | None = None) -> None:
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        if length is not None:
            self.send_header("Content-Length", str(length))
        for k, v in (("Cache-Control", "no-store"), ("X-Content-Type-Options", "nosniff"),
                     ("Cross-Origin-Resource-Policy", "same-origin"),
                     ("Content-Security-Policy", "default-src 'self'; frame-ancestors 'none'")):
            self.send_header(k, v)
        self.end_headers()

    def _send(self, code: int, body: bytes, ctype: str) -> None:
        self._head(code, ctype, len(body))
        self.wfile.write(body)

    def do_GET(self) -> None:
        if not self._allowed():
            return
        path = self.path.split("?")[0]
        if path in FILES:
            name, ctype = FILES[path]
            self._send(200, (WEB / name).read_bytes(), ctype)
        elif path == "/api/state":
            self._send(200, json.dumps(self.app.state(), allow_nan=False).encode(), "application/json")
        elif path == "/preview":
            self._stream()
        else:
            self._send(404, b"", "text/plain")

    def do_POST(self) -> None:
        if not self._allowed():
            return
        name = self.path.removeprefix("/api/")
        # a custom header cannot be sent by another website without permission, which is never given
        if name not in COMMANDS or self.headers.get("X-FaceVitals") != "1":
            self._send(403, b"", "text/plain")
            return
        self.app.commands.put(name)
        self._send(202, b"{}", "application/json")

    def _stream(self) -> None:
        app, seen = self.app, self.app.jpeg_n
        self._head(200, "multipart/x-mixed-replace; boundary=frame")
        try:
            while not app.stop.is_set():
                with app.fresh:
                    app.fresh.wait_for(lambda n=seen: app.jpeg_n != n or app.stop.is_set(), timeout=1.0)
                    jpeg, new = app.jpeg, app.jpeg_n != seen
                    seen = app.jpeg_n
                if new:
                    self.wfile.write(b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: %d\r\n\r\n" % len(jpeg)
                                     + jpeg + b"\r\n")
        except OSError:  # the page was closed
            pass


def serve(app: App, port: int) -> ThreadingHTTPServer:
    server = ThreadingHTTPServer(("127.0.0.1", port), type("AppHandler", (Handler,), {"app": app}))
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return server


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = p.add_mutually_exclusive_group()
    src.add_argument("--camera", type=int, default=0, help="camera number to start with (default 0)")
    src.add_argument("--video", type=Path, help="recorded video instead of the camera (the whole file is used)")
    p.add_argument("--seconds", type=float, default=RECORD_S, help="camera recording length (default 30)")
    p.add_argument("--hide-live", action="store_true", help="do not show the small live value while recording")
    p.add_argument("--port", type=int, default=8765)
    p.add_argument("--no-browser", action="store_true", help="do not open the page automatically")
    a = p.parse_args(argv)
    if not PatchNetEngine.min_s <= a.seconds <= MAX_S:
        p.error(f"--seconds must be between {PatchNetEngine.min_s:.0f} and {MAX_S:.0f}")
    if not FILE.is_file():
        p.error(f"the trained network is missing: {FILE} (it is not in Git; copy it there)")
    if a.video and not a.video.is_file():
        p.error(f"no such file: {a.video}")
    app = App(a.camera, a.seconds, a.video, show_live=not a.hide_live)
    try:
        server = serve(app, a.port)
    except OSError:
        raise SystemExit(f"port {a.port} is in use: is the app already running? Otherwise add --port "
                         f"{a.port + 1}") from None
    url = f"http://127.0.0.1:{a.port}"
    print(f"FaceVitals is running at {url}  (Ctrl+C to stop)", flush=True)
    if not a.no_browser:
        webbrowser.open(url)
    try:
        app.run()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        server.shutdown()
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
