# FaceVitals | IEEE SP Cup 2027

Edge-first, RGB-only physiological measurement research. Round 1 estimates heart rate (HR); Round 2 adds SpO₂; Round 3 adds systolic and diastolic blood pressure (SBP/DBP). Raspberry Pi CPU inference is our chosen engineering target, not a mandatory platform in the supplied competition document.

Status (2026-12-29): no longer a competition entry; the official PDF remains the roadmap. The HR method is chosen (provisional, [D90](docs/DECISIONS.md)): HR v3 in `src/facevitals/hr_v3/`, ported from the pipeline on `main` without its population shrinkage. Try it on the webcam with `python -m facevitals.apps.hr_app`. The older `runtime/` pipeline (R0-CHROM) and `apps/live_hr.py` (F1-CHROM) are kept for comparison. SpO₂ and BP are not started. Datasets, licensed PDFs and new model weights are never committed (see `.gitignore`). The only weights in Git are the organizer's starter files in `baselines/organizer_spo2/`.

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
7. Follow [Round 1 workplan](docs/ROUND1_WORKPLAN.md); record decisions in [DECISIONS.md](docs/DECISIONS.md).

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
| `src/facevitals/hr_v3/` | The chosen HR method (D90), settings in `configs/deployment/hr_v3.json` |
| `src/facevitals/apps/` | Webcam apps: `hr_web` (HR v3 in the browser, the main app), `hr_app` (HR v3 in a plain window), `live_hr` (older F1-CHROM) |
| `src/facevitals/vitals/` | HR, future SpO₂ and BP estimators |
| `src/facevitals/contracts.py` | Typed records shared by all modules (frames, tracks, ROI observations, windows, results) |
| `src/facevitals/io/` | Shared readers and official submission export (.mat v7.3, CSV, MP4) |
| `src/facevitals/degradation/` | Official C1/C4/C5/C7 constraint simulation recipes |
| `baselines/organizer_spo2/` | Organizer starter code (SpO₂ baseline B0), kept unchanged for comparison |
| `src/facevitals/quality/` | Image and physiological signal quality |
| `src/facevitals/runtime/` | Scheduler, inference modes, output and logging |
| `src/facevitals/datasets/` | Dataset adapters (SRMC, AiPEX), manifest builder, frozen splits |
| `datasets/` | Generated manifests (local only), committed split files, local raw/processed data |
| `configs/` | Training and deployment settings |
| `training/` | Offline GPU training and export |
| `evaluation/` | Metrics, subgroup and cross-dataset evaluation |
| `benchmarks/` | Target-device profiling |
| `deployment/` | Raspberry Pi setup and local model artifacts |
| `tests/` | Unit and integration tests |
| `experiments/` | Reproducible experiment specifications |
| `outputs/` | Local results (ignored) |
| `submissions/` | Official-format export staging |
| `docs/` | Design, roadmap, references |

Empty directories contain `.gitkeep` so Git retains them. Dependencies are declared in `pyproject.toml` (extras: `vision`, `export`, `dev`). Do not publish participant data, restricted papers, checkpoints or credentials.
