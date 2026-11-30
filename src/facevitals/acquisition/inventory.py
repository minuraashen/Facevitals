"""Per-clip timing inventory of a video folder (first part of a dataset manifest).

Run::

    python -m facevitals.acquisition.inventory datasets/raw/FaceVitals \
        --out outputs/manifests/organizer_srmc_timing.csv

Reads container info and per-frame timestamps only (no pixels kept). Writes one CSV row per
clip; clips that cannot be read get an ``error`` instead of guessed values. The output holds
file names and video properties only, no images or labels.

Task 1 baseline columns follow the official Task 1 specification (1280x720 minimum,
>= 30 fps). Frame-rate check uses ``TASK1_MIN_FPS = 29.9`` so that 29.97 fps (the usual
"30 fps" camera rate) passes; this tolerance is our choice, not an official value.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from facevitals.acquisition.video_file import VideoFileSource

__all__ = ["COLUMNS", "VIDEO_EXTENSIONS", "find_videos", "main", "summarize_clip"]

VIDEO_EXTENSIONS = {".mp4", ".mov", ".avi", ".mkv", ".m4v"}
TASK1_MIN_SIDES = (720, 1280)
TASK1_MIN_FPS = 29.9
MIN_SUPPORTED_FPS = 6.0

COLUMNS = [
    "file", "source_id", "codec", "width", "height", "rotation_deg",
    "nominal_fps", "frame_count", "nominal_duration_s",
    "frames_decoded", "frames_accepted", "skipped_non_increasing",
    "measured_fps", "duration_s", "min_interval_ms", "max_interval_ms", "gaps",
    "possibly_high_speed", "meets_task1_resolution", "meets_task1_fps",
    "below_min_supported_fps", "error",
]


def find_videos(root: Path) -> list[Path]:
    """All video files under ``root`` (recursive, case-insensitive extension), sorted."""
    return sorted(
        p for p in root.rglob("*")
        if p.is_file() and p.suffix.lower() in VIDEO_EXTENSIONS and not p.name.startswith(".")
    )


def _round(x: float, nd: int = 4) -> float | str:
    return "" if not math.isfinite(x) else round(x, nd)


def summarize_clip(path: Path, root: Path | None = None) -> dict:
    """Timing summary row for one clip. Never raises for unreadable files."""
    rel = str(path.relative_to(root)) if root else str(path)
    row = {c: "" for c in COLUMNS}
    row["file"] = rel
    try:
        src = VideoFileSource(path)
        stats = src.scan()
    except Exception as exc:  # noqa: BLE001 - report any decode failure per clip
        row["error"] = f"{type(exc).__name__}: {exc}"
        return row

    info = src.info
    short_side, long_side = sorted((info.width, info.height))
    measured = stats.measured_fps
    row.update(
        source_id=info.source_id,
        codec=info.codec,
        width=info.width,
        height=info.height,
        rotation_deg=info.rotation_deg,
        nominal_fps=_round(info.nominal_fps),
        frame_count=info.frame_count,
        nominal_duration_s=_round(info.nominal_duration_s, 3),
        frames_decoded=stats.frames_decoded,
        frames_accepted=stats.frames_yielded,
        skipped_non_increasing=stats.skipped_non_increasing,
        measured_fps=_round(measured),
        duration_s=_round(stats.duration_s, 3),
        min_interval_ms=_round(stats.min_interval_s * 1000, 2),
        max_interval_ms=_round(stats.max_interval_s * 1000, 2) if stats.frames_yielded > 1 else "",
        gaps=stats.gaps,
        possibly_high_speed=info.possibly_high_speed,
        meets_task1_resolution=short_side >= TASK1_MIN_SIDES[0] and long_side >= TASK1_MIN_SIDES[1],
        meets_task1_fps=math.isfinite(measured) and measured >= TASK1_MIN_FPS,
        below_min_supported_fps=math.isfinite(measured) and measured < MIN_SUPPORTED_FPS,
    )
    if stats.frames_yielded == 0:
        row["error"] = "no frames with valid timestamps"
    return row


def _summarize(args: tuple[Path, Path]) -> dict:
    return summarize_clip(*args)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("root", type=Path, help="folder with videos (searched recursively)")
    parser.add_argument("--out", type=Path, required=True, help="output CSV path")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) - 1))
    args = parser.parse_args(argv)

    root = args.root.resolve()
    videos = find_videos(root)
    if not videos:
        print(f"no videos found under {root}", file=sys.stderr)
        return 1
    print(f"{len(videos)} videos, {args.workers} workers", file=sys.stderr)

    jobs = [(p, root) for p in videos]
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            rows = list(pool.map(_summarize, jobs))
    else:
        rows = [_summarize(j) for j in jobs]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)

    errors = sum(1 for r in rows if r["error"])
    print(f"wrote {len(rows)} rows to {args.out} ({errors} with errors)", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
