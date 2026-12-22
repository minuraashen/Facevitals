"""Known-answer sanity check: inject a synthetic pulse into a still face photo and write it as a UBFC-rPPG-style
recording, so it runs through the same loader, front end, degradations and evaluation as real data.

  python tools/make_synthetic.py --image face.jpg --out <dir>
  FACEVITALS_DATA=<dir> python tools/run_benchmark.py --dataset ubfc-rppg2

The pulse modulates only the face-oval skin (MediaPipe landmarks of the first frame), with blood-absorption-like
channel ratios, an HR ramp, slow head sway, a slow light drift and sensor noise. The background carries no pulse.
This checks the implementation (timing, ROI, projections, tracking, degradations); it says nothing about real
skin optics. Use a public-domain or self-owned photo and keep it out of the repo.
"""
from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from facevitals.constraints import ffmpeg_exe     # noqa: E402
from facevitals.extract import Landmarker         # noqa: E402
from facevitals.roi import HOLES, OVAL            # noqa: E402


def face_mask(frame: np.ndarray) -> np.ndarray:
    lm = Landmarker(0.3)
    try:
        L = lm.detect(frame, 0.0)
    finally:
        lm.close()
    if L is None:
        sys.exit("no face found in the image")
    m = np.zeros(frame.shape[:2], np.uint8)
    cv2.fillPoly(m, [L[OVAL].astype(np.int32)], 255)
    for h in HOLES.values():
        cv2.fillPoly(m, [L[h].astype(np.int32)], 0)
    return cv2.GaussianBlur(m.astype(np.float32) / 255, (9, 9), 0)[..., None]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--image", required=True)
    ap.add_argument("--out", required=True, help="data root to create (UBFC-rPPG/DATASET_2/subject<k>)")
    ap.add_argument("--hr", nargs=2, type=float, default=(68, 88), help="HR ramp start/end (bpm)")
    ap.add_argument("--amp", type=float, default=0.004, help="pulsatile amplitude (fraction of skin intensity)")
    ap.add_argument("--dur", type=float, default=40.0)
    ap.add_argument("--fs", type=int, default=30)
    ap.add_argument("--size", default="640x480")
    ap.add_argument("--subject", default="subject1")
    a = ap.parse_args()

    w, h = map(int, a.size.split("x"))
    img = cv2.imread(a.image)
    if img is None:
        sys.exit(f"cannot read {a.image}")
    s = min(w / img.shape[1], h / img.shape[0])                    # fit inside, pad with edge pixels
    img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
    py, px = h - img.shape[0], w - img.shape[1]
    frame0 = cv2.copyMakeBorder(img, py // 2, py - py // 2, px // 2, px - px // 2, cv2.BORDER_REPLICATE)
    mask = face_mask(frame0)
    frame0 = frame0.astype(np.float32)

    t = np.arange(int(a.dur * a.fs)) / a.fs
    ramp = np.clip((t - 0.25 * a.dur) / (0.5 * a.dur), 0, 1)
    hr = a.hr[0] + (a.hr[1] - a.hr[0]) * ramp
    pulse = np.sin(2 * np.pi * np.cumsum(hr / 60) / a.fs)
    gain = np.array([0.33, 0.77, 0.53], np.float32) * a.amp        # B, G, R: green strongest (haemoglobin)
    rng = np.random.default_rng(0)

    d = Path(a.out) / "UBFC-rPPG" / "DATASET_2" / a.subject
    d.mkdir(parents=True, exist_ok=True)
    p = subprocess.Popen([ffmpeg_exe(), "-loglevel", "error", "-y", "-f", "rawvideo", "-pix_fmt", "bgr24",
                          "-s", f"{w}x{h}", "-r", str(a.fs), "-i", "-", "-c:v", "rawvideo", "-pix_fmt", "bgr24",
                          str(d / "vid.avi")], stdin=subprocess.PIPE)
    for i, ti in enumerate(t):
        f = frame0 * (1 - mask * gain * pulse[i]) * (1 + 0.01 * np.sin(2 * np.pi * 0.05 * ti))
        M = np.float32([[1, 0, 2 * np.sin(2 * np.pi * 0.2 * ti)], [0, 1, 1.5 * np.sin(2 * np.pi * 0.13 * ti)]])
        f = cv2.warpAffine(f, M, (w, h), borderMode=cv2.BORDER_REPLICATE) + rng.normal(0, 1.5, f.shape)
        p.stdin.write(np.clip(f, 0, 255).astype(np.uint8).tobytes())
    p.stdin.close()
    p.wait()

    tt = np.arange(0, a.dur, 1 / 60)                               # 60 Hz contact reference, like CMS50E
    ref = np.sin(2 * np.pi * np.cumsum(np.interp(tt, t, hr) / 60) / 60)
    rows = (ref, np.interp(tt, t, hr), tt)
    (d / "ground_truth.txt").write_text("\n".join(" ".join(f"{v:.6e}" for v in r) for r in rows))
    print(f"wrote {d} (face-skin fraction {float((mask > 0.5).mean()):.2f})")


if __name__ == "__main__":
    main()
