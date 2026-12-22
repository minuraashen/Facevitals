# FaceVitals Round 1: heart rate from facial video (Team Voxel)

IEEE SP Cup 2027, Round 1. Heart rate (HR) from RGB facial video, for the baseline and for the three constraints we address: **C1 low light (50 lux)**, **C4 low resolution (640×480)** and **C5 low bandwidth (500 kbps, 10 fps)**. The method and results are in `report.pdf`.

Everything runs offline on a CPU; no GPU or internet connection is needed after installation.

## Contents
| Path | What it is |
|---|---|
| `process_round1.py` | **Main function**: runs the baseline and all constraints on one or more videos |
| `process_round1.m` | MATLAB entry point (calls `process_round1.py` with the same arguments) |
| `app_round1.py` | Interactive app: recorded video or **live camera** |
| `facevitals/` | Pipeline code (front end, constraint simulation, HR estimation, file export) |
| `config/round1_frozen.json` | Frozen parameters (fitted on our training split; do not edit) |
| `models/face_landmarker.task` | MediaPipe face landmark model (Apache-2.0) |
| `requirements.txt` | Python packages, pinned versions |
| `Round1_Baseline/` | Our submission files for our held-out test split (55 recordings) |
| `report.pdf`, `slides.pptx`, `demo_video.mp4` | Report (IEEE conference format), presentation, demonstration |

## Setup (once)
Tested with **Python 3.14** on Windows 11. Run from this folder.

Windows:
```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
Linux / macOS:
```
python3.14 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
```
FFmpeg (for the C5 encode) is installed with the `imageio-ffmpeg` package; nothing else is needed. On Linux, the app's start window needs Tk (`sudo apt install python3-tk`); `process_round1.py` does not.

In the commands below, `python` means `.venv\Scripts\python` (Windows) or `.venv/bin/python` (Linux/macOS).

## Run on your videos
```
python process_round1.py --input <video files and/or folders> --out results
```
- Folders are searched recursively for `.mp4 .mov .avi .mkv .m4v` files. No reference values are needed.
- Each video is processed under five conditions: baseline, C1 (50 lux), C4 (640×480), C5 video stream (500 kbps, 10 fps) and C5 on-device mode (see the report, Section IV).
- Time: about 1–1.5 min per 30 s clip on one laptop core for all five conditions (most of it is the C5 encode).
- Options: `--no-video-copy` skips copying each input into the output folder; `--stress` adds the stress variants (320×240, C1 auto exposure, C5 with B-frames).

From MATLAB (in this folder):
```
process_round1('--input', 'path/to/videos', '--out', 'results')
```

## Outputs
```
results/
  Round1_Baseline_None.mat
  Round1_LowLight_C1.mat
  Round1_LowResolution_C4.mat
  Round1_LowBandwidth_C5.mat          (C5 on-device mode and stress variants: in its stress_tests field)
  <video name>/
    processed_output.csv
    target_video.mp4                  (copy of the input)
```
**`processed_output.csv`**: one row per second and condition.

| Column | Meaning |
|---|---|
| `condition` | `Baseline_None`, `LowLight_C1`, `LowResolution_C4`, `LowBandwidth_C5`, `LowBandwidth_C5_ondevice` |
| `t_s` | Centre (s) of the 8 s analysis window; the first row (t = 4 s) needs the first 8 s of video |
| `hr_bpm` | Per-second HR (tracked) |
| **`clip_hr_bpm`** | **Final HR of the clip: the value to score** |
| `clip_hr_raw_bpm` | Clip HR before the confidence-weighted prior (physics only) |
| `confidence` | 0–1, estimated probability that the raw clip HR is within 10 bpm |
| `flags` | `LOW_CONF` (confidence < 0.5), `SHORT` (< 8 s), `NO_FACE` (face in < 50 % of frames), `NO_SIGNAL` (no estimate) |

**`.mat` files**: one per condition, each with the six variables of the submission format (`facial_video`, `roi_data`, `reference_signal`, `processed_signal`, `metrics`, `params`) as structs with one field per video. For your videos the reference is not known, so `reference_signal.hr_bpm` is NaN and `metrics` holds only the estimates.

## Live camera
```
python app_round1.py --camera 0 --seconds 30
python app_round1.py --video clip.mp4                 (recorded video, real-time playback)
python app_round1.py                                   (start window: choose a video or the camera)
```
The window shows the face box and measurement regions, the pulse signal, the spectrum, and the HR (first after 8 s, then every second). At the end it shows the **final clip HR**, the same number `process_round1.py` gives for a recorded video. `--condition c1_50` (or `c4_640x480`, `c5_ondevice`; `c5` for recorded videos only) applies a constraint. Keys: `q` stops, `p` pauses. Results are written to `outputs/app/`.

For the camera, sit 40–60 cm from it, face it, and keep still during the 30 s.

## Troubleshooting
| Symptom | Cause / fix |
|---|---|
| Console lines such as `W0000 ... Feedback manager requires a model with a single signature` | Informational MediaPipe messages; harmless, results are not affected |
| `NO_SIGNAL` or `NO_FACE` | No face found in most frames: check the framing and that the face is visible |
| Error about `face_landmarker.task` | `models/face_landmarker.task` is missing; it must stay next to `facevitals/` |
| `pip` cannot find a pinned version | Use Python 3.14, the version the pins were tested with |
| MATLAB cannot find Python | Create `.venv` in this folder as above, or put `python` on the system path |
