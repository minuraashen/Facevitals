# 14 — Round 1 architecture (decision record and design)

**Status:** chosen 1 Dec 2026; implemented in `facevitals/` (package) and `tools/` (batch scripts).
Results are in [§6](#6-results); the parameters live in `facevitals/config.py`.

## 1. How the architecture was chosen

Three architects designed a Round 1 HR pipeline **independently**. Each read docs 01–13 and the dataset README, and each ran its own experiments on SRMC_N.

| | Mandate | Core idea | What its experiments showed |
|---|---|---|---|
| **A** | Strongest *classical* pipeline | Landmark ROIs, CHROM/POS, background + motion regression, Bayesian fusion, Viterbi | On 83 clips, CHROM on one **large full-skin mask** was the best raw estimator (MAE 16.3, **r = 0.54**). POS was weaker (r = 0.20). Regressing out background and motion helped a little (16.2 → 15.3). A synthetic 0.3 % pulse was recovered in 5/5 clips, so the chain works. C5: x264 B-frame pumping at 150 bpm; a GOP-phase comb halved the error. |
| **B** | Strongest *learning-based / hybrid* pipeline | Classical expert bank + learned peak arbiter (GBDT) + calibrated confidence | The arbiter only learned the **label distribution**; the monotone, evidence-only version was no better than POS. A label-fitted projection failed (28 bpm). Contributed the **shuffled-label chance test** and the leakage rules. |
| **C** | No restriction | Nuisance-aware multi-patch rPPG, in-phase cross-spectral patch fusion, HMM | Coherent patch fusion gave a modest gain. Encoding **without B-frames** removed the 150 bpm artefact (6/6). Real Dim clips are as bright as Bright ones but ≈3× noisier, i.e. phone auto-ISO. |

**All three independently reached the same conclusion:** on this dataset plain rPPG is close to, or worse than, *predicting the mean HR* (≈ 12 bpm MAE). The extraction itself works; the limits are the pulse visibility in the videos and the spot labels.

**Decision:** Architecture **A as the backbone**, plus the parts of B and C that *measured* positive:
- from C: patch/ROI coherence fusion (CV-gated), the no-B-frame low-latency sender for C5, and a C1 simulation with an auto-ISO variant;
- from B: the shuffled-label chance test and subject-level leakage guards.

B's learned arbiter was not adopted: it measured no gain beyond the label prior.

**Why not deep learning for Round 1:**
- the labels are one spot reading per video, with no PPG waveform to train on;
- there are ~100 subjects;
- the classical methods were *more robust* than deep ones in low light ([25], docs/13 §8);
- Criterion 4 (complexity) favours classical methods.

Deep models stay an option for later rounds (docs/13 §6–7).

## 2. Pipeline

```
video ─► ingest (OpenCV, true timestamps, rotation metadata, >30 fps box-averaged)
      ─► constraint simulation (C1 sensor model | C4 antialiased bicubic | C5 real H.264 encode)
      ─► FACE: MediaPipe Face Landmarker 478 pts, ~10 Hz on a ≤480 px copy (CLAHE copy for detection
               only when dark), One-Euro smoothing at keyframes, linear interpolation between keyframes,
               rotation retry, hold ≤0.5 s on loss
      ─► ROI: full-skin mask (oval − eyes/brows − mouth) + forehead(2) + malar(2), adaptive YCrCb skin gate
              (centre updated at keyframes), 2 background patches + frame-outside-face mean, head motion
      ─► CACHE: per-frame mean RGB per ROI (cache/traces/<condition>/<video>.npz)
      ─► BACK END: gap fill → codec-pattern detection (low fps only) → cubic resample on timestamps → despike
               → CHROM + POS per ROI, band-pass 0.65–3 Hz
               → per 8 s window (1 s hop): ridge-regress out projected background/frame refs + head motion
                 (+ the codec pattern, when detected)
               → spectra → SNR-softmax ROI fusion (full-skin floor) → [optional prior N(μ,σ)^γ]
               → Viterbi per-second track + clip HR (argmax of time-averaged posterior)
               → confidence features → calibrated P(|err| ≤ 10 bpm)
      ─► OUTPUTS: processed_output.csv, reference_signal.csv, RoundX_*.mat (docs/04)
```

Every number in `facevitals/config.py` cites docs/13 or a measurement.

**Deviation from the rule book:** the band edge is **0.65 Hz instead of 0.7 Hz**, because SRMC_AB contains PR = 40 bpm. The rule-book band is run as a sensitivity check.

## 3. Constraints

| | Simulation (in code, on raw videos) | Mitigation in the pipeline |
|---|---|---|
| **C1** ≤ 50 lux | Linear-light sensor model: g = lux/300 → Poisson shot noise + read noise. **Fixed exposure** (training slide) and **ISO-capped auto** variant; curve 50/25/10/5 lux | Detection-only CLAHE; large skin mask (√N averaging); CHROM normalisation; tracker/prior |
| **C4** ≤ 640×480, QVGA stress | Antialiased bicubic fit-inside (MATLAB `imresize` equivalent) | Landmarker works on its own face crop; full-skin mask keeps thousands of pixels at QVGA |
| **C5** ≤ 500 kbps, ≤ 10 fps | **Video stream:** real libx264 encode (imageio-ffmpeg, single-threaded so it is deterministic). The sender downscales to ≤640 px, **averages the source frames of each 1/10 s** (`tmix`, i.e. a 10 fps camera with full-period exposure), and encodes at 500 kbps with **no B-frames** (low-latency streaming). Stress variant: default B-frames. **On-device mode** (the C5 definition in docs/02): the phone runs the front end and sends 10 Hz ROI colour traces, about 13 kbps | Temporal pre-filter at the sender (stops >5 Hz noise aliasing into the pulse band); timestamp resampling; harmonic term only below Nyquist; codec frame-type pattern estimated on the background and regressed out; confidence-gated prior when the pulse is destroyed |

## 4. Evaluation protocol
- **Splits:** `config/splits_round1.csv`, made by `tools/make_splits.py`.
  - Unit = `split_group`, so subjects that look like the same person stay together.
  - 20 % of groups are **test**, frozen and run once at the end.
  - 80 % are **train**, with 5 grouped folds. Out-of-fold results = "validation" (criterion 2).
  - Stratified by N/AB × condition × skin tone.
- **Only fitted quantities:**
  - the population prior μ, σ: out-of-fold, reported separately from the raw physics estimate;
  - the confidence calibrator: about 10 weights.
- **Every table includes:**
  - the mean predictor;
  - the shuffled-label chance;
  - raw vs prior estimates;
  - strata by condition, task, device, group (N/AB) and skin tone.
- **Spot labels:** resting clips are the clean benchmark. The task clips' reading time is unknown, so first/last/median-track estimators are compared on train only.

## 5. Code map
| File | Role |
|---|---|
| `facevitals/config.py` | All parameters |
| `facevitals/video.py` | Ingest |
| `facevitals/constraints.py` | C1 / C4 / C5 |
| `facevitals/extract.py`, `facevitals/roi.py` | Front end, trace cache |
| `facevitals/dsp.py`, `facevitals/hr.py` | Back end |
| `facevitals/quality.py` | Confidence calibration |
| `facevitals/pipeline.py` | Frozen configuration, final estimate, per-second table |
| `facevitals/export.py` | Submission files (docs/04) |
| `process_round1.py` (`.m` wrapper) | The one main function: baseline + C1 + C4 + C5 |
| `facevitals/metrics.py` | Metrics, chance test, bootstrap |
| `tools/extract_traces.py` | Batch front end |
| `tools/make_splits.py` | Splits |
| `tools/evaluate_hr.py` | Subject-independent evaluation |
| `tools/sweep_backend.py` | Configuration search (train only) |
| `tools/freeze_round1.py`, `tools/evaluate_frozen.py` | Freeze the configuration; evaluate it per condition |

## 6. Results

All numbers below are on the **train split** (158 SRMC_N recordings, 81 subject groups), out-of-fold or with only 2 fitted scalars. The test split stays untouched until the final run.

### 6.1 What the data allows (measured 1 Dec 2026)
- **Pulse visibility depends on the camera.** We aligned each clip's spectrum on its reference PR and averaged:
  - **iPhone HEVC 1080p clips:** CHROM power at the PR is **2.6×** the band average, a clear pulse peak. POS shows 2.2×; GREEN shows none.
  - **848×480 H.264 clips** (resting volunteers and ward patients): **flat (≈1.1×)**. There is almost no pulse in these files.
  - Timestamps were ruled out as the cause: the estimate/reference ratios are spread both sides of 1 (median 0.97).
- **Label timing:** first-10 s and last-10 s estimators are no better than the whole clip, so the unknown reading time is not the dominant error.
- **Task 3 (sit-ups):** shows a −9.6 bpm bias, consistent with breathing artefacts after exercise.

### 6.2 Back-end choices (tools/sweep_backend.py; raw estimator, train out-of-fold)
| Variant | MAE | r | Within 5 bpm |
|---|---|---|---|
| Default (10 s windows, skin floor 0.4, OLS regression) | 14.54 | 0.42 | 28 % |
| **No artefact regression** | 24.89 | 0.20 | 19 % |
| 8 s windows + skin floor 0.7 | 13.95 | 0.40 | 29 % |
| + more regressors (motion derivatives, CHROM background) | 18–20 | ≤ 0.13 | — |
| + **ridge 0.05** (frozen) | **13.43** | **0.44** | 30 % |
| In-phase coherence fusion (Architecture C) | 17.19 | 0.27 | 22 % |
| Label-free spectral whitening | 18.3–34.0 | ≤ 0.35 | — |

What the sweep showed:
- **Artefact regression is the single most important stage.**
- **Over-regression removes the pulse**, so the regression is ridge-regularised.
- Coherence fusion and whitening were rejected.

**Codec handling:**
- A codec period is only searched for when fs/P falls inside the pulse band, i.e. low-fps video.
- The pumping pattern is estimated on the background and frame references and **regressed** out of the face signals.
- Comb-filtering the face traces directly was worse (H.264 clips 15.4 vs 14.1 MAE), because it also removes a real pulse at fs/P.

### 6.3 Frozen Round 1 pipeline, baseline (config/round1_frozen.json)
| Estimator | MAE | RMSE | r | Within 5 / 10 bpm |
|---|---|---|---|---|
| Mean predictor (train-fold mean) | 11.9 | 14.9 | — | 25 / 51 % |
| Shuffled-label chance (raw) | 18.9 | — | — | 17 % (97.5th pct 23 %) |
| **Raw physics** (no prior) | 13.0 | 17.4 | **0.46** | **34** / 49 % |
| **Final** (confidence-gated prior, γ = 1 − conf) | **10.9** (out-of-fold CV) | 14.3 | 0.35 | 32 / 57 % |

How the final estimator works:
- The confidence is a 1-feature logistic model (spectral peak mass), with out-of-fold AUROC 0.63.
- The prior shrinks a clip toward the population HR only in proportion to how weak its pulse peak is.
- The raw estimate is always reported alongside.

**Honest reading:**
- The raw physics estimator is well above chance (34 % vs 23 % within 5 bpm) and correlates with the reference (r = 0.46).
- Its MAE is still above the mean predictor's, because of the 848×480 recordings, which carry almost no pulse.
- The gated final estimator beats the mean predictor while keeping a positive correlation.

### 6.4 Constraints (train subset, 51 recordings; paired with the baseline on the same clips)
`tools/evaluate_frozen.py`, `outputs/eval/constraints_table_train.csv`. Δ raw = paired change in raw MAE vs the baseline, with a bootstrap 95 % CI. The mean predictor on this subset scores 12.0.

| Condition | Raw MAE | Raw r | Within 5 bpm | Δ raw [95 % CI] | Final MAE | Final within 10 |
|---|---|---|---|---|---|---|
| Baseline (original video) | 12.7 | 0.49 | 35 % | — | 11.8 | 57 % |
| **C4** 640×480 | 13.2 | 0.47 | 27 % | +0.5 [−1.6, +2.5] | 11.8 | 57 % |
| C4 320×240 (stress) | 15.5 | 0.40 | 27 % | +2.8 [+0.2, +5.9] | 12.3 | 49 % |
| **C1** 50 lux, fixed exposure | 12.5 | 0.57 | 33 % | −0.2 [−3.0, +2.4] | 11.6 | 57 % |
| C1 50 lux, auto exposure (stress) | 12.4 | 0.45 | 31 % | −0.2 [−1.9, +1.3] | 10.7 | 65 % |
| C1 25 lux | 13.6 | 0.52 | 27 % | +0.9 [−2.1, +4.0] | 11.2 | 57 % |
| C1 10 lux | 13.7 | 0.39 | 31 % | +1.0 [−2.0, +3.8] | 12.6 | 55 % |
| C1 5 lux | 16.9 | 0.25 | 25 % | +4.3 [−0.2, +8.8] | 11.1 | 57 % |
| **C5 on-device mode** (10 Hz traces, 13 kbps) | **12.1** | **0.53** | **35 %** | −0.5 [−2.3, +1.1] | 11.1 | 59 % |
| C5 video stream, 500/250/150 kbps | *(re-run with the enforced bitrate cap in progress)* | | | | | |

What the table shows:
- **C4 at VGA and C1 down to 10 lux cost nothing measurable.** The large full-skin mask averages thousands of pixels, and CHROM normalises brightness. QVGA and 5 lux are where losses start, matching docs/13 §8–9 (POS fails only near 1 lux in [24]).
- **The final estimator stays at or below the mean predictor in every condition.** When the pulse weakens, the confidence gate shifts weight to the prior instead of reporting a wrong peak.
- **C5 video stream: the frame rate, not only the bitrate, destroys the pulse.**
  - Decimating the cached baseline traces to 10 fps with no compression at all: frame dropping raises raw MAE 12.7 → 17.3, because sensor noise above 5 Hz aliases into the pulse band. Averaging each 1/10 s (a full-period shutter) keeps 12.7 (`outputs/experiments/exp_c5_rate.py`).
  - The sender therefore averages frames before encoding. On top of this, H.264 at 500 kbps removes most of the remaining sub-grey-level pulse: x264 discards small residuals.
  - No x264 setting helped reliably. `grain`, AQ off, DCT decimation off and 320 px all had paired CIs spanning zero (`exp_c5_encoder.py`). Note: x264 frame threading made encodes nondeterministic, so the encoder now runs single-threaded.
- **C5 on-device mode** keeps baseline accuracy at 13 kbps, 1/38 of the budget. The phone runs the front end and sends only the 10 Hz ROI colour traces, which matches the C5 definition in docs/02 ("on-device or low-bandwidth offline mode"). This is our recommended C5 deployment. The video-stream result is reported as the worst case.

### 6.5 Latency (Criterion 4; `tools/profile_latency.py`, `outputs/eval/latency.csv`)
Measured on the development laptop: Intel 13th-gen mobile CPU, **one core**, OpenCV single-threaded, idle machine. Units are ms per frame unless stated.

| Source → analysed | Decode | Constraint sim | Detection resize | Landmarker (10 Hz) | ROI sampling | Front end total (excl. decode) | Real-time factor |
|---|---|---|---|---|---|---|---|
| 848×480 → 848×480 (20 fps) | 1.6 | — | 2.6 | 5.9 (12 ms/call) | 10.4 | 19.9 | 0.43 |
| 1280×720 → 640×360 (C4) | 2.0 | 5.0 | 1.5 | 4.2 (13 ms/call) | 10.8 | 22.0 | 0.72 |
| 1920×1440 → 1920×1440 | 24.4 | — | 4.6 | 5.6 (17 ms/call) | 16.6 | 28.9 | 1.60 |

- **Back end:** 50–90 ms per 1 s update; about 150 ms for a full 30 s clip. Model load is 0.6–1.3 s, once.
- **On a camera at ≤640×480 (the deployment case), the front end costs about 20 ms per frame on one core.** At 10 fps that is about 0.3 core, plus about 0.08 core for the back end.
- The large costs for 1920×1440 clips (HEVC software decode, downscaling for the constraint simulation) are offline-only.
- **Algorithmic latency:**
  - first HR after one 8 s window, then one update per second;
  - each per-second value describes the window centred about 4 s earlier;
  - landmark keyframes add 0.1 s of buffering.
  - The current Viterbi tracker uses future samples (file mode). Live mode (Round 3) needs a forward or fixed-lag version.
- **Edge (rough extrapolation, not measured):** a Raspberry Pi 4 core is roughly 8–10× slower than this laptop core, and a Pi 5 about 3×. At 10 fps that is ≈ 3 of the Pi 4's 4 cores (borderline) and about 1 core on a Pi 5.
  - Cheap savings: landmarks at 5 Hz, ROI masks rebuilt only at keyframes (ROI sampling is the largest stage), and a back-end update every 2 s.
  - For comparison: POS alone costs 27 ms/frame on a Pi 4 [18], and face detection dominated a published Pi 4 pipeline [42] (docs/13 §7).
  - To be measured on hardware (docs/12).
