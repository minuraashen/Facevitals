# FaceVitals: deployment-robust, training-free rPPG (research branch)

Contactless heart rate from RGB face video that keeps working under low light, low resolution and low bitrate/frame rate. It is evaluated on open public datasets against unsupervised and cross-dataset deep baselines. SpO₂ and blood pressure follow later.

This branch (`research/robust-rppg`) continues our IEEE SP Cup 2027 work as independent research. **It does not use the SP Cup organizer dataset, or anything fitted on it.** Plan, data policy and claims: [docs/research_plan.md](docs/research_plan.md).

## Setup
```
py -3.14 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt -r requirements-dev.txt
```
- The face model `models/face_landmarker.task` (MediaPipe, Apache-2.0) is included.
- Datasets live outside the repo (`FACEVITALS_DATA`). See [docs/datasets.md](docs/datasets.md).

## Method (training-free)
```
video ─► degradation (optional: low light sensor model | resolution | real H.264 encode | on-device traces)
      ─► MediaPipe 478-landmark face mesh at ~10 Hz, One-Euro smoothing, interpolation between keyframes
      ─► ROIs: full-skin mask + forehead (2) + malar (2), adaptive skin gate; references: 2 background patches,
           frame mean, head motion  ─►  per-frame mean RGB traces (cached)
      ─► CHROM + POS per ROI, band-pass 0.5–3.3 Hz, 8 s windows / 1 s hop
      ─► ridge regression of background / frame / motion references per window
      ─► SNR-weighted geometric spectral fusion over ROIs and projections ─► Viterbi HR track
      ─► per-second HR; clip HR = median of the track
```
Settings: `facevitals/config.py`, overridden by `config/method.json`. Nothing in the method is fitted to labels.

## Run
| Step | Command |
|---|---|
| Datasets found | `python tools/run_benchmark.py --list` |
| Benchmark (all default degradations) | `python tools/run_benchmark.py --dataset ubfc-rppg2` |
| Quick smoke test | `python tools/run_benchmark.py --dataset ubfc-rppg2 --conditions base --limit 2` |
| Codec frame-type artefact diagnostic (B-frames at 10 fps) | `python tools/codec_diagnostic.py --dataset ubfc-rppg2 --limit 6` |
| Store uncompressed videos losslessly | `python tools/compress_lossless.py <folder> --delete-original` |
| Known-answer synthetic check | `python tools/make_synthetic.py --image <face photo> --out <dir>`, then run the benchmark with `FACEVITALS_DATA=<dir>` |
| Tests | `python -m pytest tests` |
| Interactive app (video or camera) | `python app_round1.py` (SP Cup demo app; now runs the prior-free method) |

- **Outputs:** `outputs/bench/<dataset>/`: per-recording CSV, per-window CSV and `summary.csv` (video and window protocols, MAE/RMSE/MAPE/r ± SE).
- **Trace cache:** `cache/bench/<dataset>/<condition>/`.

## Layout
```
facevitals/            package: video, constraints (degradations), extract + roi (front end), dsp + hr (back end),
                       reference (toolbox-compatible reference HR), bench (per-recording evaluation),
                       baselines (OMIT, ASF, GREEN+SSA, 2SR; ported from origin/round1-setup-lahiru),
                       metrics, quality (confidence), pipeline, live (frame-by-frame engine)
facevitals/datasets/   public dataset loaders (registry; UBFC-rPPG so far)
tools/                 benchmark runner, codec diagnostic, lossless storage, synthetic check, deep baselines (to be ported)
config/method.json     structural back-end settings (no fitted values)
docs/                  research plan, datasets, literature review
paper/refs.bib         bibliography
```
