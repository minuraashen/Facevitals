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

## Results (Round 1, held-out test split: 55 recordings, run once)
| | MAE (bpm) | r | Within 5 / 10 bpm |
|---|---|---|---|
| Mean predictor | 13.5 | — | 27 / 44 % |
| Textbook CHROM | 17.5 | 0.34 | 27 / 51 % |
| **Ours, final** (`clip_hr_bpm`) | **12.5** | 0.36 | **40 / 62 %** |
| Ours, raw physics | 13.6 | **0.50** | 36 / 60 % |

Under constraints (same 55 recordings, final MAE):
- C1 50 lux: 12.4;
- C4 640×480: 12.6;
- C5 video stream (500 kbps, 10 fps): 12.8;
- C5 on-device mode: 12.1.

Latency at ≤640 px input: about 11.5 ms per frame on one laptop core, and the first HR after 8 s.

Details, validation, strata, degradation curves, edge estimates and limitations: [docs/14 §6](docs/14_architecture.md#6-results).

## Development workflow
| Step | Command |
|---|---|
| Organise the organizer data | `python tools/organize_dataset.py --apply` (see Dataset/README.md) |
| Frozen subject-independent splits | `python tools/make_splits.py` |
| Cache front-end traces | `python tools/extract_traces.py --conditions base c4_640x480 c5 ...` |
| Tune the back end (train only) | `python tools/sweep_backend.py` |
| Validate (out-of-fold) and freeze | `python tools/freeze_round1.py` → `config/round1_frozen.json` |
| Evaluate the frozen pipeline | `python tools/evaluate_frozen.py --conditions base c1_50 ...` (add `--report-test` once, at the end) |
| Constraint vs baseline (paired) | `python tools/constraint_table.py --split train` (or `test`) |
| Benchmark vs textbook POS/CHROM/GREEN | `python tools/benchmark_round1.py` (add `--report-test` once) |
| Latency per stage | `python tools/profile_latency.py --ids <video_ids> --conditions base c4_640x480` |

## Layout
```
facevitals/     package: video, constraints, extract (front end), roi, dsp, hr (back end), quality,
                metrics, evaluation, pipeline, export
tools/          batch scripts (dataset organisation, splits, extraction, sweeps, evaluation, freezing)
config/         frozen splits and Round 1 configuration
models/         face landmarker model
Dataset/, Public_Datasets/, cache/, outputs/, Round1_Baseline/   git-ignored (data and results)
```
