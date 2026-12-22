"""Store uncompressed dataset videos (e.g. UBFC-rPPG vid.avi) as bit-exact FFV1 copies to save disk space.

  python tools/compress_lossless.py <folder or video> [...]                     # convert + verify, keep originals
  python tools/compress_lossless.py <folder> --delete-original                   # delete each original once verified

Each <name>.avi becomes <name>.mkv (FFV1 level 3, intra-only, slice CRCs) in the same folder. The copy is
verified frame by frame against the original through the same OpenCV decode the pipeline uses; the original
is deleted only after every frame matches exactly. FFV1 is lossless, so results on the copy are identical
to results on the original (the loaders prefer the .mkv when both exist).
"""
from __future__ import annotations

import argparse
import hashlib
import subprocess
import sys
from pathlib import Path

import cv2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from facevitals.constraints import ffmpeg_exe  # noqa: E402

RGB_FORMATS = {"bgr24": "bgr0", "rgb24": "bgr0", "bgra": "bgra", "rgba": "bgra", "bgr0": "bgr0", "gbrp": "gbrp"}


def pix_fmt(path: Path) -> str:
    """Input pixel format, read from ffmpeg's stream description."""
    r = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True)
    for line in r.stderr.splitlines():
        if "Video:" in line:
            parts = [p.strip() for p in line.split("Video:")[1].split(",")]
            return parts[1].split("(")[0].strip() if len(parts) > 1 else ""
    return ""


def frame_digests(path: Path):
    cap = cv2.VideoCapture(str(path))
    try:
        while True:
            ok, f = cap.read()
            if not ok:
                return
            yield hashlib.blake2b(f.tobytes(), digest_size=16).digest()
    finally:
        cap.release()


def same_frames(a: Path, b: Path) -> tuple[bool, int]:
    n = 0
    da, db = frame_digests(a), frame_digests(b)
    while True:
        x, y = next(da, None), next(db, None)
        if x is None and y is None:
            return n > 0, n
        if x != y:
            return False, n
        n += 1


def convert(src: Path, delete: bool) -> str:
    dst = src.with_suffix(".mkv")
    if dst.exists():
        ok, n = same_frames(src, dst)
        if not ok:
            return f"{src}: existing {dst.name} does NOT match ({n} frames equal) - left untouched"
    else:
        pf = pix_fmt(src)
        out_fmt = RGB_FORMATS.get(pf, pf)          # RGB stays RGB (no YUV conversion); YUV formats kept as-is
        tmp = dst.with_suffix(".tmp.mkv")
        cmd = [ffmpeg_exe(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(src), "-map", "0:v:0",
               "-c:v", "ffv1", "-level", "3", "-g", "1", "-slicecrc", "1"]
        if out_fmt:
            cmd += ["-pix_fmt", out_fmt]
        subprocess.run(cmd + [str(tmp)], check=True)
        ok, n = same_frames(src, tmp)
        if not ok:
            tmp.unlink(missing_ok=True)
            return f"{src}: FFV1 copy differs after {n} frames - removed, original kept"
        tmp.rename(dst)
    a, b = src.stat().st_size, dst.stat().st_size
    msg = f"{src}: {n} frames bit-exact, {a / 1e9:.2f} -> {b / 1e9:.2f} GB ({b / a:.0%})"
    if delete:
        src.unlink()
        msg += ", original deleted"
    return msg


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("paths", nargs="+")
    ap.add_argument("--ext", default=".avi")
    ap.add_argument("--delete-original", action="store_true")
    a = ap.parse_args()
    files = []
    for p in map(Path, a.paths):
        files += sorted(p.rglob(f"*{a.ext}")) if p.is_dir() else [p]
    for f in files:
        print(convert(f, a.delete_original), flush=True)


if __name__ == "__main__":
    main()
