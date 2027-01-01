# FaceVitals | IEEE SP Cup 2027

Edge-first, RGB-only physiological measurement research. Round 1 estimates heart rate (HR); Round 2 adds SpO₂; Round 3 adds systolic and diastolic blood pressure (SBP/DBP). Raspberry Pi CPU inference is our chosen engineering target, not a mandatory platform in the supplied competition document.

Status (2027-01-02): no longer a competition entry; the official PDF remains the roadmap. The main app uses the patch network ([D115](docs/DECISIONS.md)), a small trained network (76,911 numbers) in `src/facevitals/methods/patch_net/`, which also decides whether its result is clear enough to show. Its model file, `deployment/models/patch_net/patch-net-1.0.npz`, is not in Git, and the app does not start without it. Earlier choices are kept as separate methods: F1+ v1.0 with its checker ([D107, D112](docs/DECISIONS.md)) in `src/facevitals/methods/f1_plus/`, and ([D90](docs/DECISIONS.md)) HR v3 in `src/facevitals/methods/hr_v3/`, ported from the pipeline on `main` without its population shrinkage. Run the main app with `python -m facevitals.apps.hr_web` (HR v3: `hr_app`). The older `runtime/` pipeline (R0-CHROM) and `apps/live_hr.py` (F1-CHROM) are kept for comparison. SpO₂ and BP are not started. Datasets, licensed PDFs and new model weights are never committed (see `.gitignore`). The only weights in Git are the organizer's starter files in `baselines/organizer_spo2/` and the 1,665 numbers of our checker (`checker.json`, D112).

## Setup

```bash
conda activate myenv          # Python 3.12 dev environment (numpy, scipy, OpenCV, h5py, pytest)
pip install -e ".[dev]"       # optional editable install; tests also run without it
python -m pytest              # unit tests
```

Vision backends and the detector comparison:

```bash
# mediapipe depends on a different OpenCV wheel (non-headless 5.x); two cv2 packages clash,
# so install it without dependencies and add only what it needs:
pip install --no-deps mediapipe==1.2.3 absl-py flatbuffers
pip install matplotlib pillow                 # benchmark plots, C4 bicubic resize
python -m facevitals.vision.models fetch      # YuNet + BlazeFace model files, SHA-256 checked
```

The code targets Python ≥3.11 so it runs on Raspberry Pi OS Bookworm.

## Start here

1. Read [AGENTS.md](AGENTS.md) for Codex instructions.
2. Read [Project plan](docs/PROJECT_PLAN.md) and [Dataset design](docs/DATASET_DESIGN.md).
3. Review [architecture notes](docs/architecture/README.md), [edge diagram](docs/architecture/edge-runtime.svg), [development diagram](docs/architecture/dataset-development.svg), and their Mermaid sources.
4. Put the official document and research papers in `docs/references/` locally; see [reference index](docs/references/README.md).
5. Confirm the actual target Pi, dataset access, constraint choices and submission requirements before implementing.
6. Implement the first milestone: offline and live shared frontend + GREEN/POS/CHROM + HR evaluation, then profile on the Pi.
7. Follow [Round 1 workplan](docs/archive/round1/ROUND1_WORKPLAN.md); record decisions in [DECISIONS.md](docs/DECISIONS.md).

## Repository layout

| Directory | Responsibility |
|---|---|
| `src/facevitals/acquisition/` | Live and recorded RGB frame sources, timestamps |
| `src/facevitals/vision/` | Face detection, tracking, landmarks |
| `src/facevitals/roi/` | Forehead/cheek masks and spatial averaging |
| `src/facevitals/buffer/` | Bounded timestamped temporal buffers |
| `src/facevitals/signal/` | Resampling, filtering and spectra |
| `src/facevitals/rppg/classical/` | GREEN, POS, CHROM, ICA |
| `src/facevitals/rppg/neural/` | Model-specific preprocessing and inference |
| `src/facevitals/methods/` | **The heart-rate methods, each in its own file or folder** ([list](src/facevitals/methods/README.md)) |
| `src/facevitals/benchmarks/` | Current tests; `round1/` holds the finished Round 1 experiments |
| `src/facevitals/apps/` | Webcam apps: `hr_web` (the patch network in the browser, the main app), `hr_app` (HR v3 in a plain window), `live_hr` (older F1-CHROM) |
| `src/facevitals/vitals/` | HR, future SpO₂ and BP estimators |
| `src/facevitals/contracts.py` | Typed records shared by all modules (frames, tracks, ROI observations, windows, results) |
| `src/facevitals/degradation/` | Official C1/C4/C5/C7 constraint simulation recipes |
| `baselines/organizer_spo2/` | Organizer starter code (SpO₂ baseline B0), kept unchanged for comparison |
| `src/facevitals/runtime/` | Scheduler, inference modes, output and logging |
| `src/facevitals/datasets/` | Dataset adapters (SRMC, AiPEX), manifest builder, frozen splits |
| `datasets/` | Generated manifests (local only), committed split files, local raw/processed data |
| `configs/` | Dataset rules and deployment settings |
| `deployment/` | Raspberry Pi setup and local model artifacts |
| `tests/` | Unit and integration tests |
| `outputs/` | Local results (ignored) |
| `docs/` | Design, decisions, results, references; `archive/round1/` holds finished Round 1 documents |

Dependencies are declared in `pyproject.toml` (extras: `vision`, `export`, `dev`). Do not publish participant data, restricted papers, checkpoints or credentials.
