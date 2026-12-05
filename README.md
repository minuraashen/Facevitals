# FaceVitals — IEEE SP Cup 2027

Contactless heart rate (Round 1; SpO₂ and BP in later rounds) from RGB face video. The approach is classical chrominance rPPG with artefact regression, geometric spectral fusion, tracking and a confidence-weighted clip-level prior. Constraints addressed: **C1 low light, C4 low resolution, C5 low bandwidth**.

- Design and decision record: [docs/14_architecture.md](docs/14_architecture.md)
- Rules, constraints, literature: [docs/README.md](docs/README.md)
- Report: [report/main.tex](report/main.tex). Evaluator guide for the submission zip: [submission/README.md](submission/README.md)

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

## Interactive app: recorded video or live camera
The organizers evaluate with recorded videos **and** a live camera feed (training session, [docs/11](docs/11_video_intro_notes.md) §1). `app_round1.py` runs the same frozen pipeline frame by frame. A recorded video gives exactly the same result as `process_round1.py`.
```
.venv\Scripts\python app_round1.py                                  # start window: choose a video or the camera
.venv\Scripts\python app_round1.py --video clip.mp4                  # recorded video, real-time playback
.venv\Scripts\python app_round1.py --camera 0 --seconds 30           # live camera, 30 s session
.venv\Scripts\python app_round1.py --video clip.mp4 --condition c1_50 --record   # under a constraint, record the screen
```
**What it shows:**
- the face box and the measurement regions;
- the pulse signal;
- the spectrum of the latest 8 s window, with the reported HR marked;
- the live HR (first value after 8 s, then every second) and its history;
- at the end, the **final clip HR**, which is the scored number;
- processing speed.

**Keys:** `q` stops, `p` pauses a video.

**Outputs:** `outputs/app/<name>_<condition>_<time>/` holds `processed_output.csv` and `summary.json`. With `--record` it also holds the screen recording (`app_display.mp4`, usable as the demo video); for the camera, the raw session video (`target_video.mp4`).

## Results (Round 1, configuration v3, held-out test split: 55 recordings)
| | MAE (bpm) [95 % CI] | r | Within 5 / 10 bpm |
|---|---|---|---|
| Mean predictor | 13.5 [9.1, 18.8] | — | 27 / 44 % |
| Textbook CHROM | 17.5 [12.7, 22.7] | 0.34 | 27 / 51 % |
| **Ours, final** (`clip_hr_bpm`) | **11.2** [7.3, 16.2] | 0.50 | **40 / 69 %** |
| Ours, raw physics | 12.7 [9.1, 17.0] | **0.59** | 33 / 60 % |

Ours vs textbook CHROM: −6.3 bpm MAE, significant. Ours vs the mean predictor: −2.2 on test (not significant), −2.8 on train validation (significant). Train validation (238 recordings): final 9.8 / r 0.55, raw 11.7 / r 0.51. The test split has been run three times (v1, v2, v3), each after freezing on train.

Under constraints (same 55 recordings, final MAE):
- C1 50 lux: 12.9;
- C4 640×480: 11.7;
- C5 video stream (500 kbps, 10 fps): 14.1;
- C5 on-device mode: 11.5.

Latency at ≤640 px input: about 11.5 ms per frame on one laptop core, and the first HR after 8 s.

- **All final tables** (baselines, ablation, constraints, strata, latency): [docs/15](docs/15_final_results.md).
- **Design details and limitations:** [docs/14 §6](docs/14_architecture.md#6-results).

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
| Leave-one-out ablation (train OOF) | `python tools/ablation_round1.py` |
| Main results table vs baselines | `python tools/final_results.py` |
| Bland–Altman figures | `python tools/plot_bland_altman.py --split test` |
| Latency per stage | `python tools/profile_latency.py --ids <video_ids> --conditions base c4_640x480` |

## Layout
```
facevitals/     package: video, constraints, extract (front end), roi, dsp, hr (back end), quality,
                metrics, evaluation, pipeline, export, live (frame-by-frame engine for the app)
app_round1.py   interactive app (recorded video or live camera)
tools/          batch scripts (dataset organisation, splits, extraction, sweeps, evaluation, freezing)
config/         frozen splits and Round 1 configuration
models/         face landmarker model
Dataset/, cache/, outputs/, Round1_Baseline/   git-ignored (data and results)
```
