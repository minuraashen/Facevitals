"""Download the MediaPipe FaceLandmarker model.

Model weights are not committed (see .gitignore), so a fresh clone has no
landmark model and the MediaPipe tests skip. This fetches it and checks the
hash, so the file a run used is the file this script says it is.

    python tools/fetch_models.py

The runtime never downloads anything: inference must work offline on the Pi.
"""

from __future__ import annotations

import hashlib
import sys
import urllib.request
from pathlib import Path

MODELS = {
    "face_landmarker.task": {
        "url": (
            "https://storage.googleapis.com/mediapipe-models/face_landmarker/"
            "face_landmarker/float16/1/face_landmarker.task"
        ),
        "sha256": "64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff",
        "bytes": 3758596,
    },
}

DEST = Path(__file__).resolve().parents[1] / "deployment" / "models"


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def fetch(name: str, spec: dict) -> bool:
    DEST.mkdir(parents=True, exist_ok=True)
    target = DEST / name

    if target.is_file():
        actual = sha256_of(target)
        if actual == spec["sha256"]:
            print(f"  {name}: already present, hash matches")
            return True
        print(f"  {name}: present but hash differs, re-downloading")
        print(f"    expected {spec['sha256']}")
        print(f"    found    {actual}")

    print(f"  {name}: downloading {spec['bytes'] / 1e6:.1f} MB ...")
    # Download beside the target, then move, so an interrupted run cannot leave
    # a truncated file that looks valid.
    partial = target.with_suffix(target.suffix + ".part")
    urllib.request.urlopen  # noqa: B018 - documents the call used below
    with urllib.request.urlopen(spec["url"]) as response, partial.open("wb") as out:
        while chunk := response.read(1 << 20):
            out.write(chunk)

    actual = sha256_of(partial)
    if actual != spec["sha256"]:
        partial.unlink(missing_ok=True)
        print(f"  {name}: HASH MISMATCH, discarded")
        print(f"    expected {spec['sha256']}")
        print(f"    got      {actual}")
        return False

    partial.replace(target)
    print(f"  {name}: ok, sha256 {actual[:16]}...")
    return True


def main() -> int:
    print(f"models -> {DEST}")
    ok = all(fetch(name, spec) for name, spec in MODELS.items())
    if not ok:
        print("\nAt least one model failed. Nothing was left in a partial state.")
        return 1
    print("\nAll models present.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
