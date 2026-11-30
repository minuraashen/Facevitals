"""Local-only check of VideoFileSource timestamps against ffprobe on organizer clips.

Skipped when the organizer dataset or ffprobe is not present (e.g. CI, other machines).
Reads local data only; nothing is written or committed.
"""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from facevitals.acquisition import VideoFileSource

DATA = Path(__file__).resolve().parents[2] / "datasets/raw/FaceVitals"
# Small, varied sample: HEVC MOV with negative first PTS, 20 fps MP4, odd-size MP4, rotated clip.
CLIPS = [
    "SRMC_N/S_N47_Med_Task1.MOV",
    "SRMC_N/S_N22_Resting.mp4",
    "SRMC_N 2/S_N76_Dim_Task2.mp4",
    "SRMC_N/S_N96_Resting.mp4",
]
TOLERANCE_S = 0.002

pytestmark = pytest.mark.skipif(
    not DATA.is_dir() or shutil.which("ffprobe") is None,
    reason="organizer dataset or ffprobe not available locally",
)


def ffprobe_timestamps(path: Path) -> np.ndarray:
    out = subprocess.run(
        ["ffprobe", "-v", "error", "-select_streams", "v:0",
         "-show_entries", "frame=best_effort_timestamp_time", "-of", "json", str(path)],
        capture_output=True, text=True, check=True,
    ).stdout
    frames = json.loads(out)["frames"]
    return np.array([float(f["best_effort_timestamp_time"]) for f in frames])


@pytest.mark.parametrize("clip", CLIPS)
def test_timestamps_match_ffprobe(clip):
    path = DATA / clip
    if not path.is_file():
        pytest.skip(f"{clip} not present")
    with VideoFileSource(path) as src:
        ts = np.array([f.timestamp_s for f in src])
        stats = src.stats
    ref = ffprobe_timestamps(path)
    assert stats.skipped_non_increasing == 0 and stats.skipped_retrieve_failed == 0
    assert len(ts) == len(ref)
    assert np.max(np.abs(ts - ref)) <= TOLERANCE_S
