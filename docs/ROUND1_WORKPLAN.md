# Round 1 workplan: HR from RGB facial video

Goal: a classical (GREEN, POS, CHROM) HR pipeline that runs offline and live with identical code paths, evaluated with MAE, RMSE, Pearson r and Bland–Altman under baseline conditions and at least two constraints, exported in the official format, and profiled on the Raspberry Pi.

Run all tests with `conda activate myenv && python -m pytest`.

**Comparison protocol (applies to every "compare" row).** Shortlist candidates from papers or published benchmarks, then decide on our own measurements. Compare one step at a time with everything else frozen; keep the winner and move to the next step (no full grid). Use the same development clips for every candidate. Report accuracy (HR MAE), coverage (% of windows with a valid output) and latency of that step (ms/frame or ms/update) measured on the Pi. Record each choice in `DECISIONS.md` and bump `config_version`. Selection uses development/validation data only; the test set is run once, after freezing.

## 0. Decisions and access (team / organizer)

- [ ] Confirm constraint set (proposed C4 + C5 + C7; D6 in `DECISIONS.md`).
- [x] Request the organizer dataset (signed agreement) and inventory its actual files and fields (videos inventoried 2026-11-30, see `DATASET_DESIGN.md`).
- [ ] Obtain from the organizer: reference HR/SpO₂ files, meaning of Task1/2/3, lux for Bright/Med/Dim, data-collection protocol, missing Annexure 1 rows 2–3, MATLAB starter app.
- [ ] Download UBFC-rPPG (datasets 1 and 2) and AiPEX rPPG biases into `datasets/raw/`; record licence, citation and terms.
- [ ] Inventory both public datasets like the organizer set (files, subjects, resolution, fps, label format) and add to `DATASET_DESIGN.md`.
- [ ] Ask the organizer: `.mat` v7.3 or video by reference? `process_round1.m` vs `.py` (official list says "MATLAB/Python script")? Exact Round 1 submission folder mapping?
- [ ] Confirm Pi model and camera.

## 1. Frontend (`acquisition`, `vision`, `roi`, `buffer`)

| Task | Acceptance check |
|---|---|
| Video file source producing `Frame` with per-frame timestamps from the container (not index/nominal fps) | Test on a variable-frame-rate clip: timestamps strictly increasing, match decoder PTS |
| Live source (OpenCV now, Picamera2 on Pi) with monotonic clock timestamps | Same `Frame` stream format as file source |
| Face detection at reduced resolution + landmark model; coordinates mapped to native frame | Mapping round-trip test; landmarks inside bbox |
| Designated-target policy + tracker with persistent ID (C3-ready) | Synthetic two-face sequence: target ID never switches; loss → `TARGET_LOST` |
| Detector/tracker comparison in Python: detectors (MediaPipe face detector, OpenCV YuNet, Haar cascade) × tracking (Kalman + Hungarian matching via `scipy.optimize.linear_sum_assignment`, mirroring the official MATLAB C3 recipe; IoU matching). Published benchmarks used only to shortlist candidates | Same clips for all candidates (organizer two-person clips if available, else side-by-side composites tagged `simulated`); reports ID switches (must be 0), track-loss rate, landmark jitter, ms/frame and CPU measured on the Pi; choice recorded in `DECISIONS.md` |
| Landmark-polygon ROIs (forehead, both cheeks) → `RoiObservation` (means, spatial std, counts, visibility) | Synthetic image with known colours gives exact means; masked ROI → invalid + NaN |
| Bounded ring buffer per target → `SignalWindow`; reset on target change or gap > `max_gap_s` | Memory constant over a long run; reset test |
| Compare landmark models: MediaPipe Face Mesh 468 (Kartynnik et al. 2019), dlib 68-point (Kazemi & Sullivan 2014), YuNet 5-point + fixed geometry (Wu et al. 2023); papers not local | Landmark jitter on still subjects, ROI-on-skin rate under head turns, ms/frame on Pi |
| Compare ROI types: landmark polygons (official Task 1), full-face box, YCrCb skin mask (organizer `App.py`; Jeyakumar 2022) | HR MAE, coverage; C7 clips show whether forehead-only fallback holds |
| ROI image-quality checks: blur (Laplacian variance), saturated-pixel fraction, ROI motion | Each check unit-tested on synthetic images; thresholds fitted on development data only |
| Compare observation window: 10 / 20 / 30 s | HR MAE, coverage and warm-up time per window length |
| Compare uneven-sampling handling: resample to uniform grid (linear) vs raw timestamps with Lomb–Scargle (Lomb 1976, Scargle 1982; not local) | Accuracy on jittered/variable-frame-rate clips, incl. C5 |

## 2. Signal and HR (`signal`, `rppg/classical`, `vitals`, `quality`)

| Task | Acceptance check |
|---|---|
| GREEN: temporal normalization + band-pass | Synthetic sinusoid at f in 0.7–3 Hz recovered within ±1 bpm at 30 fps and at 10 fps |
| POS (Wang 2017), 1.6 s windows, overlap-add, guarded std ratio | Same synthetic tests; constant input → no NaN, flagged low quality |
| CHROM (de Haan 2013), band-passed Xs/Ys, Hann-windowed overlap-add, guarded std ratio | Same synthetic tests as GREEN/POS; constant input → no NaN, flagged low quality |
| Compare detrending: none vs smoothness-priors detrend (Tarvainen 2002; not local) | HR MAE, coverage, ms/update |
| Compare band-pass filter: causal Butterworth vs FIR | HR MAE, latency added by filter delay |
| Compare HR estimators: FFT/periodogram peak vs Welch (Welch 1967; not local) vs time-domain peak counting | HR MAE on harmonic/noisy clips; ms/update |
| Waveform quality: spectral SNR around HR peak and harmonic (de Haan 2013), ROI agreement | Synthetic clean vs noise inputs separate correctly |
| Fit quality thresholds (SNR, ROI agreement) on development data only; choose operating point on the accuracy–coverage curve; freeze in config | Curve plotted on validation data; thresholds in config are not `null` before test |
| Compare ROI combination: best-SNR ROI vs SNR-weighted average vs median | HR MAE, coverage, C7 behaviour |
| Compare HR output smoothing: none vs median vs Kalman | HR MAE vs added latency (s) |
| HR estimator: Welch/periodogram peak in 0.7–3 Hz → `VitalResult` | Harmonic, flat and noise-only inputs → correct value or invalid state |
| Validity logic: warm-up, insufficient samples, fps < 6, dropped frames, stale | Each state reachable in a unit test; invalid results never carry values |
| Causal/streaming update every 1 s after warm-up; offline mode uses the same code | Offline and simulated-live runs on one clip give identical outputs |

## 3. Evaluation and constraints (`evaluation`, `degradation`)

| Task | Acceptance check |
|---|---|
| Paired metrics: MAE, RMSE, Pearson r, Bland–Altman (bias, LoA, sample SD N−1), subject-level summary | Hand-computed fixture matches; coverage/failure rate reported |
| Dataset adapters (organizer SRMC, UBFC-rPPG, AiPEX) → one canonical manifest | Every clip has source, subject, resolution, measured fps and label type; unknown fields left empty, not guessed |
| Reference alignment for UBFC (PPG/HR + timestamps) via a dataset adapter | Alignment provenance logged; no index-only alignment |
| Subject-disjoint splits per dataset, frozen and versioned before any tuning | No subject appears in two splits; organizer test subjects never used for tuning |
| Multi-dataset evaluation: per-dataset metrics first, then pooled; label-level matched (per-video mean HR for all, per-window HR where a waveform/HR series exists) | Tables report n subjects/clips per dataset; pooled result never shown alone |
| Leave-one-dataset-out: tune settings/thresholds on two datasets, test on the third, for each choice of held-out dataset | Gap between in-dataset and held-out results reported per method |
| Degradation generator: C4 bicubic VGA/QVGA, C5 frame-skip 10 fps + ≤500 kbps re-encode, C7 landmark-aligned lower-face occlusion (≥40 %) | Output resolution/fps/bitrate verified; clips tagged `simulated` with parent ID |
| Baseline vs constrained comparison table per method (GREEN, POS, CHROM) | Same frozen config across all conditions |

## 4. Edge and submission (`benchmarks`, `io`, `submissions`)

| Task | Acceptance check |
|---|---|
| Pi benchmark: effective fps, p50/p95 latency, CPU, RAM, temperature; latency per step (detection, tracking, landmarks, ROI, buffer, rPPG, HR, quality) | Measured numbers, not estimates; sustained 10-minute run |
| Export: `Round1_Baseline_None.mat` (facial_video, roi_data, reference_signal, processed_signal, metrics, params), `target_video.mp4`, `reference_signal.csv`, `processed_output.csv` | Re-load in MATLAB/h5py; IDs match across files |
| Technical report (IEEE conference format): pipeline, metrics, ≥2 constraints justified | Only measured results; no clinical-validation claims |

## Not in Round 1

ICA (paper not local; after GREEN/POS/CHROM are evaluated), neural models (after Round 2), SpO₂ (before Round 2), BP.
