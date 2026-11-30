# Round 1 workplan: HR from RGB facial video

Goal: a classical (GREEN, POS) HR pipeline that runs offline and live with identical code paths, evaluated with MAE, RMSE, Pearson r and Bland–Altman under baseline conditions and at least two constraints, exported in the official format, and profiled on the Raspberry Pi.

Run all tests with `conda activate myenv && python -m pytest`.

## 0. Decisions and access (team / organizer)

- [ ] Confirm constraint set (proposed C4 + C5 + C7; D6 in `DECISIONS.md`).
- [ ] Request the organizer dataset (signed agreement) and inventory its actual files and fields.
- [ ] Download UBFC-rPPG (dataset 2) as the first public baseline; check terms.
- [ ] Ask the organizer: `.mat` v7.3 or video by reference? `process_round1.m` vs `.py`? Exact Round 1 submission folder mapping?
- [ ] Confirm Pi model and camera.

## 1. Frontend (`acquisition`, `vision`, `roi`, `buffer`)

| Task | Acceptance check |
|---|---|
| Video file source producing `Frame` with per-frame timestamps from the container (not index/nominal fps) | Test on a variable-frame-rate clip: timestamps strictly increasing, match decoder PTS |
| Live source (OpenCV now, Picamera2 on Pi) with monotonic clock timestamps | Same `Frame` stream format as file source |
| Face detection at reduced resolution + landmark model; coordinates mapped to native frame | Mapping round-trip test; landmarks inside bbox |
| Designated-target policy + tracker with persistent ID (C3-ready) | Synthetic two-face sequence: target ID never switches; loss → `TARGET_LOST` |
| Landmark-polygon ROIs (forehead, both cheeks) → `RoiObservation` (means, spatial std, counts, visibility) | Synthetic image with known colours gives exact means; masked ROI → invalid + NaN |
| Bounded ring buffer per target → `SignalWindow`; reset on target change or gap > `max_gap_s` | Memory constant over a long run; reset test |

## 2. Signal and HR (`signal`, `rppg/classical`, `vitals`, `quality`)

| Task | Acceptance check |
|---|---|
| GREEN: temporal normalization + band-pass | Synthetic sinusoid at f in 0.7–3 Hz recovered within ±1 bpm at 30 fps and at 10 fps |
| POS (Wang 2017), 1.6 s windows, overlap-add, guarded std ratio | Same synthetic tests; constant input → no NaN, flagged low quality |
| HR estimator: Welch/periodogram peak in 0.7–3 Hz → `VitalResult` | Harmonic, flat and noise-only inputs → correct value or invalid state |
| Validity logic: warm-up, insufficient samples, fps < 6, dropped frames, stale | Each state reachable in a unit test; invalid results never carry values |
| Causal/streaming update every 1 s after warm-up; offline mode uses the same code | Offline and simulated-live runs on one clip give identical outputs |

## 3. Evaluation and constraints (`evaluation`, `degradation`)

| Task | Acceptance check |
|---|---|
| Paired metrics: MAE, RMSE, Pearson r, Bland–Altman (bias, LoA, sample SD N−1), subject-level summary | Hand-computed fixture matches; coverage/failure rate reported |
| Reference alignment for UBFC (PPG/HR + timestamps) via a dataset adapter | Alignment provenance logged; no index-only alignment |
| Degradation generator: C4 bicubic VGA/QVGA, C5 frame-skip 10 fps + ≤500 kbps re-encode, C7 landmark-aligned lower-face occlusion (≥40 %) | Output resolution/fps/bitrate verified; clips tagged `simulated` with parent ID |
| Baseline vs constrained comparison table per method | Same frozen config across all conditions |

## 4. Edge and submission (`benchmarks`, `io`, `submissions`)

| Task | Acceptance check |
|---|---|
| Pi benchmark: effective fps, p50/p95 latency, CPU, RAM, temperature, frontend vs rPPG split | Measured numbers, not estimates; sustained 10-minute run |
| Export: `Round1_Baseline_None.mat` (facial_video, roi_data, reference_signal, processed_signal, metrics, params), `target_video.mp4`, `reference_signal.csv`, `processed_output.csv` | Re-load in MATLAB/h5py; IDs match across files |
| Technical report (IEEE conference format): pipeline, metrics, ≥2 constraints justified | Only measured results; no clinical-validation claims |

## Not in Round 1

CHROM/ICA (after GREEN/POS are evaluated), neural models (after Round 2), SpO₂ (before Round 2), BP.
