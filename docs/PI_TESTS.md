# Raspberry Pi test checkpoints

Ordered list of everything to run on the Pi, plus a log of measured results. **Status: waiting for the Pi** (provisional target Pi 5 / 8 GB, 64-bit Raspberry Pi OS; see `PROJECT_PLAN.md` §5).

Rules for every run:

- **Report only measured numbers.** Never copy Mac numbers into this file as Pi results.
- Run with nothing else active. Record the cooling, the power supply and the temperature before and after.
- Log the git commit, the config version and the model SHA-256 values (the benchmark JSON files contain them).
- Organizer videos are private clinical data. Copy only the clips a test needs, keep the Pi offline or encrypted, and delete the clips afterwards. Never record faces in screenshots or logs.

Add checkpoints here as modules are completed; keep the order (later checkpoints depend on earlier ones).

## Hardware record (fill in once)

| Item | Value |
|---|---|
| Pi model / RAM | |
| OS release, kernel (`cat /etc/os-release`, `uname -a`) | |
| Python (`python3 --version`; Bookworm ships 3.11) | |
| Cooling (active fan / case / none) | |
| Power supply | |
| Camera (Pi Camera module or USB, model) | |
| Storage (SD card / SSD) | |

## Checkpoints

| # | Checkpoint | Command / action | Record | Depends on | Status |
|---|---|---|---|---|---|
| P0 | Base system | Update the OS; `python3 --version`; `vcgencmd measure_temp`; `vcgencmd get_throttled` | Versions, idle temperature, throttle flags (`0x0` = none) | Pi available | Waiting |
| P1 | Python environment | Python venv (or Miniforge for aarch64); `pip install numpy scipy pyyaml opencv-python-headless pillow pytest`; `pip install --no-deps -e .` from the repo | Installed versions | P0 | Waiting |
| P2 | **MediaPipe on aarch64** | `pip install --no-deps mediapipe==1.2.3 absl-py flatbuffers` (no deps: avoids a second OpenCV), then `python -c "from mediapipe.tasks.python import vision"`. **Check that a wheel exists for this Python and aarch64**; if not, record it and test YuNet only (D18 fallback) | Version installed or exact error | P1 | Waiting |
| P3 | Models and unit tests | `python -m facevitals.vision.models fetch`; `python -m pytest -q` | Hashes OK; pass/skip/fail counts | P2 | Waiting |
| P4 | Test data on the Pi | Copy `datasets/manifests/manifest.csv`, `datasets/splits/srmc_v1.csv`, and the 3 clips the latency benchmark picks (one per resolution class, SRMC train split). Delete them after the session | Which clips were copied and when they were deleted | P3 | Waiting |
| P5 | **Face detector latency (decides D18)** | `python -m facevitals.benchmarks.round1.face_detection_latency --frames 40 --repeats 3` | Median / p95 ms per detector and input size; JSON from `outputs/benchmarks/face_detection_latency/` | P4 | Waiting |
| P6 | Camera capture | Live source (`CameraSource`; Picamera2 source still to be written) for 60 s at the target resolution | Delivered fps, interval min/max, gaps, `stop_reason` | P1, camera | Waiting (Picamera2 source not implemented) |
| P7 | Tracker + designated target (decides D19) | `python -m facevitals.benchmarks.round1.tracking --n-clips 3 --max-duration-s 20 --n-pairs 1` (same clips as P4) | Tracker ms per frame (A/B/KLT) vs detection ms. **If MediaPipe detection on the Pi is much slower than KLT, test KLT with detection every 3/5 frames.** ID switches must be 0 | P5 | Waiting (Mac: A 0.06 ms, KLT 1.8–2.3 ms, detection 2.0 ms) |
| P8 | Landmarks (decides D20) | `conda install -c conda-forge dlib` (or skip dlib: comparison only); `python -m facevitals.vision.models fetch`; `python -m facevitals.benchmarks.round1.landmarks --n-clips 3 --max-duration-s 10 --margin 0.35 0.25 0.25 0.20` | ms per frame per landmark model (A MediaPipe, B dlib, C keypoints) and per condition; success % | P7 | Waiting (Mac: A 4–9 ms, ≈ 3.6 ms at QVGA; B 1.4–7 ms; C ≈ 0) |
| P9 | ROI extraction + buffer | ROI: `RoiExtractor` timing at the camera resolution (720p); `SignalBuffer` push and window timing | ms per frame | P8 | Implemented (Mac: ROI 0.4 ms at 848×480, 1.0 ms at 1080p, 6.2 ms at 4K; buffer push 4–7 µs, window 0.1 ms) |
| P10 | End-to-end sustained run | Full pipeline, live camera, **10 minutes** | Effective fps, p50/p95 latency per step and in total, CPU, RAM, temperature over time, throttling, queue sizes stay bounded | P6–P9 | Not implemented |

Mac reference numbers, for comparison only (not Pi results): `archive/round1/ROUND1_WORKPLAN.md` §1 status row (detector latency 2.1–6.5 ms per frame on an M-series Mac).

## Results log

Add one entry per session, newest first.

<!--
### YYYY-MM-DD, checkpoint P#
- Commit / config version:
- Conditions (temperature before/after, throttling, cooling):
- Result:
- Notes / blockers:
-->

No Pi sessions yet.
