"""Pinned model files for vision backends: download, SHA-256 check, path lookup.

Model files are not in Git. Fetch them once::

    python -m facevitals.vision.models fetch            # all models
    python -m facevitals.vision.models fetch yunet_2023mar

They are stored in ``deployment/models/vision/`` (override with ``FACEVITALS_MODEL_DIR``).
A file whose SHA-256 differs from the pinned value is refused, so every run uses exactly
the model recorded in its log.
"""

from __future__ import annotations

import argparse
import hashlib
import os
import sys
import urllib.request
from dataclasses import dataclass
from pathlib import Path

__all__ = ["MODELS", "ModelSpec", "fetch", "file_sha256", "model_dir", "model_path"]


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha256: str
    license: str
    source: str


#: SHA-256 values pinned on 2026-12-01 from the URLs below.
MODELS: dict[str, ModelSpec] = {
    "yunet_2023mar": ModelSpec(
        filename="face_detection_yunet_2023mar.onnx",
        url="https://github.com/opencv/opencv_zoo/raw/main/models/face_detection_yunet/"
            "face_detection_yunet_2023mar.onnx",
        sha256="8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4",
        license="MIT (opencv_zoo face_detection_yunet)",
        source="OpenCV Zoo; YuNet, Wu et al. 2023",
    ),
    "blaze_face_short_range": ModelSpec(
        filename="blaze_face_short_range.tflite",
        url="https://storage.googleapis.com/mediapipe-models/face_detector/"
            "blaze_face_short_range/float16/1/blaze_face_short_range.tflite",
        sha256="b4578f35940bf5a1a655214a1cce5cab13eba73c1297cd78e1a04c2380b0152f",
        license="Apache-2.0 (MediaPipe models)",
        source="MediaPipe Face Detector; BlazeFace, Bazarevsky et al. 2019",
    ),
}


#: Repository root when running from a source checkout (src/facevitals/vision/models.py).
_REPO_ROOT = Path(__file__).resolve().parents[3]
_RELATIVE_DIR = Path("deployment/models/vision")


def model_dir() -> Path:
    """``FACEVITALS_MODEL_DIR`` if set, else ``deployment/models/vision`` in the repository
    checkout (independent of the current working directory), else relative to the cwd."""
    if env := os.environ.get("FACEVITALS_MODEL_DIR"):
        return Path(env)
    if (_REPO_ROOT / "pyproject.toml").is_file():
        return _REPO_ROOT / _RELATIVE_DIR
    return _RELATIVE_DIR


def file_sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def model_path(name: str, directory: Path | None = None) -> Path:
    """Path to a verified model file; raises if missing or the hash differs."""
    spec = MODELS[name]
    path = (directory or model_dir()) / spec.filename
    if not path.is_file():
        raise FileNotFoundError(
            f"model {name!r} not found at {path}; run: python -m facevitals.vision.models fetch {name}")
    digest = file_sha256(path)
    if digest != spec.sha256:
        raise ValueError(f"model {name!r} at {path} has SHA-256 {digest}, expected {spec.sha256}")
    return path


def fetch(names: list[str] | None = None, directory: Path | None = None) -> list[Path]:
    directory = directory or model_dir()
    directory.mkdir(parents=True, exist_ok=True)
    out = []
    for name in names or list(MODELS):
        spec = MODELS[name]
        dest = directory / spec.filename
        if dest.is_file() and file_sha256(dest) == spec.sha256:
            out.append(dest)
            continue
        tmp = dest.with_name(dest.name + ".part")
        with urllib.request.urlopen(spec.url, timeout=60) as resp, tmp.open("wb") as fh:
            fh.write(resp.read())
        digest = file_sha256(tmp)
        if digest != spec.sha256:
            tmp.unlink()
            raise ValueError(f"download of {name!r} has SHA-256 {digest}, expected {spec.sha256}")
        tmp.replace(dest)
        out.append(dest)
    return out


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch pinned vision model files.")
    parser.add_argument("command", choices=["fetch", "list"])
    parser.add_argument("names", nargs="*", help=f"subset of {sorted(MODELS)}")
    args = parser.parse_args(argv)
    unknown = set(args.names) - set(MODELS)
    if unknown:
        parser.error(f"unknown model(s): {sorted(unknown)}")
    if args.command == "list":
        for name, spec in MODELS.items():
            print(f"{name}: {spec.filename} sha256={spec.sha256[:12]} {spec.license}")
        return 0
    for path in fetch(args.names or None):
        print(f"ok {path}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
