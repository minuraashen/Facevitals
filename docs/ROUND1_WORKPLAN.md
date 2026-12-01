# Round 1 workplan: HR from RGB facial video

Goal: a classical (GREEN, POS, CHROM) HR pipeline that runs offline and live with identical code paths, evaluated with MAE, RMSE, Pearson r and Bland–Altman under baseline conditions and at least two constraints, exported in the official format, and profiled on the Raspberry Pi.

Run all tests with `conda activate myenv && python -m pytest`.

**Comparison protocol (applies to every "compare" row).** Shortlist candidates from papers or published benchmarks, then decide on our own measurements. Compare one step at a time with everything else frozen; keep the winner and move to the next step (no full grid). Use the same development clips for every candidate. Report accuracy (HR MAE), coverage (% of windows with a valid output) and latency of that step (ms/frame or ms/update) measured on the Pi. Record each choice in `DECISIONS.md` and bump `config_version`. Selection uses development/validation data only; the test set is run once, after freezing.

## Work packages (team split)

Module order and dependencies: `docs/architecture/module-map.svg`. Packages 1–3 can run in parallel because they exchange data only through `contracts.py`; change `contracts.py` only by team agreement.

| Package | Modules | Depends on | Can start |
|---|---|---|---|
| 1. Face frontend | `vision/`, `roi/` | `acquisition` (done) | Now, starting with the detector comparison |
| 2. Signal core | `rppg/classical/`, `signal/` | Nothing (synthetic tests) | Now |
| 3. Decision | `buffer/`, `quality/`, `vitals/` | Contracts; joins 1 and 2 | Now, with synthetic inputs |
| 4. Data and evaluation | `datasets/` adapters, `degradation/`, `evaluation/` | Datasets; ground truth for full results | Degradation and metric code now |
| 5. System and delivery | `runtime/`, `io/`, `benchmarks/` | All other packages | Later; Pi setup once hardware is confirmed |

## 0. Decisions and access (team / organizer)

- [ ] Confirm constraint set (proposed C4 + C5 + C7; D6 in `DECISIONS.md`).
- [x] Request the organizer dataset (signed agreement) and inventory its actual files and fields (videos inventoried 2026-11-30, see `DATASET_DESIGN.md`).
- [ ] Obtain from the organizer: reference HR/SpO₂ files, meaning of Task1/2/3, lux for Bright/Med/Dim, data-collection protocol, missing Annexure 1 rows 2–3, MATLAB starter app.
- [ ] Download UBFC-rPPG (datasets 1 and 2) and AiPEX rPPG biases into `datasets/raw/`; record licence, citation and terms. **AiPEX done; UBFC partial (DATASET_1 + DATASET_2 subject1); re-download the rest of DATASET_2 in parts.**
- [ ] Inventory both public datasets like the organizer set (files, subjects, resolution, fps, label format) and add to `DATASET_DESIGN.md`.
- [ ] Ask the organizer: `.mat` v7.3 or video by reference? `process_round1.m` vs `.py` (official list says "MATLAB/Python script")? Exact Round 1 submission folder mapping?
- [ ] Confirm Pi model and camera.

## 1. Frontend (`acquisition`, `vision`, `roi`, `buffer`)

| Task | Acceptance check |
|---|---|
| Video file source producing `Frame` with per-frame timestamps from the container (not index/nominal fps) | Test on a variable-frame-rate clip: timestamps strictly increasing, match decoder PTS |
| Live source (OpenCV now, Picamera2 on Pi) with monotonic clock timestamps | Same `Frame` stream format as file source |
| Face detection at reduced resolution + landmark model; coordinates mapped to native frame | Mapping round-trip test; landmarks inside bbox |
| **Detector comparison done (2026-12-01, Mac):** 30 SRMC train clips × baseline/C4/C1, `python -m facevitals.benchmarks.face_detection`. Detection rate baseline / C1: MediaPipe 100 / 100 %, YuNet 89.7 / 81.3 %, Haar 87.6 / 29.4 %. Latency 2.1–5.1 / 4.0–6.5 / 3.7–6.4 ms per frame (`face_detection_latency`). YuNet has the steadiest boxes. S_AB59_Resting (detected only by MediaPipe) confirmed by eye to be a correct face. Still to do: Pi latency (`docs/PI_TESTS.md` P5), then the final decision (D18) | See D18 |
| **Tracker comparison done (2026-12-01, Mac):** `python -m facevitals.benchmarks.tracking`, MediaPipe detections. A Kalman+Hungarian, B IoU, C KLT (detect every 1/3/5 frames). 30 single-person SRMC train clips (30 s each) and 18 simulated two-person composites: **every variant had 0 target switches, 0 losses and 100 % correct target**, so this data does not separate them (no crossings or occlusions in real clips). The 31 synthetic scenario tests also pass for all three. Tracker cost per frame: A 0.06 ms, B 0.01 ms, KLT 1.8–2.3 ms (about the cost of a MediaPipe detection, 2.0 ms, so detecting every 3–5 frames saves no time on the Mac). KLT gives the steadiest boxes (jitter 0.19–0.23 % vs 0.70 %; flow-box IoU with detections 0.98) but locks 0.1–0.3 s later. See D19 | See D19 |
| Designated-target policy + tracker with persistent ID (C3-ready) | Synthetic two-face sequence: target ID never switches; loss → `TARGET_LOST` |
| Detector/tracker comparison in Python: detectors (MediaPipe face detector, OpenCV YuNet, Haar cascade) × tracking (Kalman + Hungarian matching via `scipy.optimize.linear_sum_assignment`, mirroring the official MATLAB C3 recipe; IoU matching). Published benchmarks used only to shortlist candidates | Same clips for all candidates (organizer two-person clips if available, else side-by-side composites tagged `simulated`); reports ID switches (must be 0), track-loss rate, landmark jitter, ms/frame and CPU measured on the Pi; choice recorded in `DECISIONS.md` |
| Landmark-polygon ROIs (forehead, both cheeks) → `RoiObservation` (means, spatial std, counts, visibility) | Synthetic image with known colours gives exact means; masked ROI → invalid + NaN. **The landmark crop is the detector box expanded by a tested margin (MediaPipe's box top is only about 0.5 eye-to-mouth units above the eyes, vs about 1.1 for YuNet); every forehead landmark must fall inside the crop** |
| **ROI extraction done (2026-12-01, Mac):** `facevitals.roi.RoiExtractor`, target only, native resolution. Pixel-centre-inside rule (exact scanline fill over each polygon's bounding box, no full-frame mask); clipped pixels (any channel ≤ 5 or ≥ 250) excluded; raw 0–255 mean and population std; invalid (NaN) when < 50 px or < 0.5 of the polygon inside the frame or no landmarks; `motion_px` = box-centre shift within one target epoch. 21 synthetic tests (exact means, brute-force rasteriser check, validity rules, failure states) + real-clip check (S_N36: all ROIs valid > 95 %, plausible skin values, steady). Four train clips: 94–100 % valid frames (S_AB59 tilted head 94 %). Demo shows live ROI values and green traces. See D21 | See D21 |
| Bounded ring buffer per target → `SignalWindow`; reset on target change or gap > `max_gap_s` | Memory constant over a long run; reset test |
| Compare observation window length: 10 / 20 / 30 s (provisional 20 s) | HR MAE and coverage (% of time with a valid HR), time to first value; on train/validation only |
| Compare gap handling: `max_gap_s` 0.25 / 0.5 / 1.0 s and `max_fill_frac` 0 / 0.05 / 0.1 / 0.2 (provisional 0.5 s, 0.1) | HR MAE and coverage on clips with gaps (head turns, C5, C7); clean clips are unaffected |
| **Signal buffer done (2026-12-01, Mac):** `facevitals.buffer.SignalBuffer` + `signal.gaps.check_gaps` (short-hole bridging in `extract_waveform`, off by default). 28 synthetic tests: constant memory over a simulated hour, every reset trigger, per-ROI restart, short hole kept as NaN, ready/warm-up/unsupported states, dropped frames, frame-by-frame = batch, known 75 bpm pulse recovered through a bridged 0.3 s hole (GREEN and POS). Real clips (4 train clips, full length): 0 resets, READY at 21.05–21.16 s, 91–100 % of ROI windows usable (S_AB59 lowest, max fill 6 %), push 4–7 µs, window 0.1 ms. S_N36 (21.3 s) never reaches a 20 s window. See D22 | See D22 |
| Compare landmark models: MediaPipe Face Mesh 468 (Kartynnik et al. 2019), dlib 68-point (Kazemi & Sullivan 2014), YuNet 5-point + fixed geometry (Wu et al. 2023); papers not local | Landmark jitter on still subjects, ROI-on-skin rate under head turns, ms/frame on Pi |
| **Landmark comparison done (2026-12-01, Mac):** `python -m facevitals.benchmarks.landmarks --margin 0.35 0.25 0.25 0.20`, 30 SRMC train clips × 10 s × 4 conditions (baseline, C4 VGA, C4 QVGA, C1 low). A MediaPipe 478: success 99.6 %, ROI jitter 0.15 % of box height (C1 0.17), 4–9 ms. B dlib 68: 100 %, 0.32 % (C1 0.50), 1.4–7 ms. C keypoints: 100 %, 0.31 %, ≈ 0 ms. Roll alignment raised the tilted-head clip S_AB59 from 11 % to 87 % for A. See D20 | See D20 |
| Compare ROI types: landmark polygons (official Task 1), full-face box, YCrCb skin mask (organizer `App.py`; Jeyakumar 2022) | HR MAE, coverage; C7 clips show whether forehead-only fallback holds. **Box-based and 5-keypoint ROIs place the forehead from the eye keypoints, never from the box top** (detector boxes differ in how much forehead they include) |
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

**Status (2026-12-01):** GREEN, POS and CHROM are implemented in `rppg/classical/`, with band-pass, periodogram peak and linear resampling in `signal/`. Synthetic tests pass: 45–174 bpm recovered within ±0.2 bpm at 30 and 10 fps, jittered timestamps handled, POS/CHROM cancel an in-band common intensity change that fools GREEN, constant input gives zeros flagged `quality=0`.

**First HR baseline (2026-12-01, D23):** `python -m facevitals.benchmarks.hr_baseline` (SRMC train, 195 clips; frontend cached, 5 parallel workers, about 18 min; replay of the cache about 10 s). Clip level, within ±5 bpm / MAE: CHROM 28.3 % / 14.0 bpm, POS 27.7 % / 17.3, GREEN 19.5 % / 23.3; Pearson r ≤ 0.20; all methods biased low (−6 to −21 bpm); 159/195 clips get a value (short clips cannot fill a 20 s window). Next comparisons replay the cache, one change at a time: window 10/20/30 s (coverage), detrending, Welch vs periodogram, ROI combination, SNR-based quality gating (thresholds on train/val only).

**Synthetic observation to check on real data:** with strong independent sensor noise per channel, GREEN stays accurate while POS and CHROM degrade, especially at 10 fps. Example: noise σ = 0.3, pulse amplitude 0.385 in G, max error 0.6 / 1.1 / 47 bpm for GREEN / POS / CHROM at 10 fps. Changing the window from 1.6 to 3.2 s does not change this. POS/CHROM trade noise for robustness to intensity and motion changes, so GREEN must stay in the C1 (low light) and C5 (10 fps) comparisons.
| HR estimator: Welch/periodogram peak in 0.7–3 Hz → `VitalResult` | Harmonic, flat and noise-only inputs → correct value or invalid state |
| Validity logic: warm-up, insufficient samples, fps < 6, dropped frames, stale | Each state reachable in a unit test; invalid results never carry values |
| Causal/streaming update every 1 s after warm-up; offline mode uses the same code | Offline and simulated-live runs on one clip give identical outputs |

## 3. Evaluation and constraints (`evaluation`, `degradation`)

| Task | Acceptance check |
|---|---|
| Paired metrics: MAE, RMSE, Pearson r, Bland–Altman (bias, LoA, sample SD N−1), subject-level summary | Hand-computed fixture matches; coverage/failure rate reported |
| Dataset adapters (organizer SRMC, UBFC-rPPG, AiPEX) → one canonical manifest. **SRMC, AiPEX and UBFC done (2026-12-01; UBFC partial data)** | Every clip has source, subject, resolution, measured fps and label type; unknown fields left empty, not guessed |
| Reference alignment for UBFC (PPG/HR + timestamps) via a dataset adapter | Alignment provenance logged; no index-only alignment |
| Subject-disjoint splits per dataset, frozen and versioned before any tuning. **`srmc_v1`, `aipex_v1` created (2026-12-01)** | No subject appears in two splits; organizer test subjects never used for tuning |
| Multi-dataset evaluation: per-dataset metrics first, then pooled; label-level matched (per-video mean HR for all, per-window HR where a waveform/HR series exists) | Tables report n subjects/clips per dataset; pooled result never shown alone |
| Leave-one-dataset-out: tune settings/thresholds on two datasets, test on the third, for each choice of held-out dataset | Gap between in-dataset and held-out results reported per method |
| Degradation generator: C4 bicubic VGA/QVGA, C5 frame-skip 10 fps + ≤500 kbps re-encode, C7 landmark-aligned lower-face occlusion (≥40 %) | Output resolution/fps/bitrate verified; clips tagged `simulated` with parent ID |
| Baseline vs constrained comparison table per method (GREEN, POS, CHROM) | Same frozen config across all conditions |

## 4. Edge and submission (`benchmarks`, `io`, `submissions`)

| Task | Acceptance check |
|---|---|
| Pi benchmark: effective fps, p50/p95 latency, CPU, RAM, temperature; latency per step (detection, tracking, landmarks, ROI, buffer, rPPG, HR, quality). Ordered checkpoints and results log: `docs/PI_TESTS.md` | Measured numbers, not estimates; sustained 10-minute run |
| Export: `Round1_Baseline_None.mat` (facial_video, roi_data, reference_signal, processed_signal, metrics, params), `target_video.mp4`, `reference_signal.csv`, `processed_output.csv` | Re-load in MATLAB/h5py; IDs match across files |
| Technical report (IEEE conference format): pipeline, metrics, ≥2 constraints justified | Only measured results; no clinical-validation claims |

## Not in Round 1

ICA (paper not local; after GREEN/POS/CHROM are evaluated), neural models (after Round 2), SpO₂ (before Round 2), BP.
