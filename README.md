# FaceVitals — IEEE SP Cup 2027

Contactless heart rate (Round 1; SpO₂ and BP in later rounds) from RGB face video. The approach is classical chrominance rPPG with artefact regression, Bayesian spectral fusion and tracking. Constraints addressed: **C1 low light, C4 low resolution, C5 low bandwidth**.

- Design and decision record: [docs/14_architecture.md](docs/14_architecture.md)
- Rules, constraints, literature: [docs/README.md](docs/README.md)

## Setup (once)
```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
```
The face model `models/face_landmarker.task` (MediaPipe, Apache-2.0) is included. It comes from https://storage.googleapis.com/mediapipe-models/face_landmarker/face_landmarker/float16/1/face_landmarker.task (SHA-256 `64184e22…0bc9ff`).

## Run Round 1 (one main function: baseline + C1 + C4 + C5)
```
.venv\Scripts\python process_round1.py --input <video files or folders> --out results
.venv\Scripts\python process_round1.py --split test --out Round1_Baseline      # our held-out recordings
```
From MATLAB: `process_round1('--input', 'target_video.mp4', '--out', 'results')`.

The outputs follow docs/04:
- one `Round1_<Condition>_<Constraint>.mat` per condition;
- per recording, `target_video.mp4`, `reference_signal.csv` and `processed_output.csv`.

`processed_output.csv` has one row per second per condition: `hr_bpm` (tracked), `clip_hr_bpm` (final clip estimate), `clip_hr_raw_bpm` (physics only, no prior), `confidence` and `flags`.

## Development workflow
| Step | Command |
|---|---|
| Organise the organizer data | `python tools/organize_dataset.py --apply` (see Dataset/README.md) |
| Frozen subject-independent splits | `python tools/make_splits.py` |
| Cache front-end traces | `python tools/extract_traces.py --conditions base c4_640x480 c5 ...` |
| Tune the back end (train only) | `python tools/sweep_backend.py` |
| Freeze configuration | `python tools/freeze_round1.py` → `config/round1_frozen.json` |
| Evaluate the frozen pipeline | `python tools/evaluate_frozen.py --conditions base c1_50 ...` (add `--report-test` once, at the end) |

## Layout
```
facevitals/     package: video, constraints, extract (front end), roi, dsp, hr (back end), quality,
                metrics, evaluation, pipeline, export
tools/          batch scripts (dataset organisation, splits, extraction, sweeps, evaluation, freezing)
config/         frozen splits and Round 1 configuration
models/         face landmarker model
Dataset/, Public_Datasets/, cache/, outputs/, Round1_Baseline/   git-ignored (data and results)
```
