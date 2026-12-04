# 14 — Round 1 architecture (decision record and design)

**Status:** chosen 1 Dec 2026; implemented in `facevitals/` (package) and `tools/` (batch scripts). The configuration was frozen on the train split of **SRMC_N + SRMC_AB** on 2 Dec 2026 (v1), and the held-out test split was run with it. The same day, peak selection was improved (**v2**, §6.2) on train only and frozen; the test split was then run once more, with v2. A train-only error analysis then moved the population prior from every window to one clip-level shrinkage and gave the confidence three features (**v3**, §6.2); it was frozen on train and the test split was run a third time. **v3 is the submitted configuration.**
Results are in [§6](#6-results), with headline numbers in [§6.0](#60-headline-numbers). The frozen parameters are in `config/round1_frozen.json`.

## 1. How the architecture was chosen

Three architects designed a Round 1 HR pipeline **independently**. Each read docs 01–13 and the dataset README, and each ran its own experiments on SRMC_N.

| | Mandate | Core idea | What its experiments showed |
|---|---|---|---|
| **A** | Strongest *classical* pipeline | Landmark ROIs, CHROM/POS, background + motion regression, Bayesian fusion, Viterbi | On 83 clips, CHROM on one **large full-skin mask** was the best raw estimator (MAE 16.3, **r = 0.54**). POS was weaker (r = 0.20). Regressing out background and motion helped a little (16.2 → 15.3). A synthetic 0.3 % pulse was recovered in 5/5 clips, so the chain works. C5: x264 B-frame pumping at 150 bpm; a GOP-phase comb halved the error. |
| **B** | Strongest *learning-based / hybrid* pipeline | Classical expert bank + learned peak arbiter (GBDT) + calibrated confidence | The arbiter only learned the **label distribution**; the monotone, evidence-only version was no better than POS. A label-fitted projection failed (28 bpm). Contributed the **shuffled-label chance test** and the leakage rules. |
| **C** | No restriction | Nuisance-aware multi-patch rPPG, in-phase cross-spectral patch fusion, HMM | Coherent patch fusion gave a modest gain. Encoding **without B-frames** removed the 150 bpm artefact (6/6). Real Dim clips are as bright as Bright ones but ≈3× noisier, i.e. phone auto-ISO. |

**All three independently reached the same conclusion:** on this dataset plain rPPG is close to, or worse than, *predicting the mean HR* (≈ 12 bpm MAE). The extraction itself works; the limits are the pulse visibility in the videos and the spot labels.

**Decision:** Architecture **A as the backbone**, plus the parts of B and C that *measured* positive:
- from C: in-phase coherence fusion of the ROIs (CV-gated; later rejected by the sweep, §6.2), the no-B-frame low-latency sender for C5, and a C1 simulation with an auto-ISO variant;
- from B: the shuffled-label chance test and subject-level leakage guards.

B's learned arbiter was not adopted: it measured no gain beyond the label prior.

**Why not deep learning for Round 1:**
- the labels are one spot reading per video, with no PPG waveform to train on;
- there are ~100 subjects;
- the classical methods were *more robust* than deep ones in low light ([25], docs/13 §8);
- Criterion 4 (complexity) favours classical methods.

Measured afterwards: seven pretrained deep models (rPPG-Toolbox, zero-shot) all scored worse than ours on the organizer data (§6.4, docs/15 Table 7). Deep models stay an option for later rounds (docs/13 §6–7).

## 2. Pipeline

```
video ─► ingest (OpenCV, true timestamps, rotation metadata, >30 fps box-averaged)
      ─► constraint simulation (C1 sensor model | C4 antialiased bicubic | C5 real H.264 encode / on-device traces)
      ─► FACE: MediaPipe Face Landmarker 478 pts, ~10 Hz on a ≤480 px copy (CLAHE copy for detection
               only when dark), One-Euro smoothing at keyframes, linear interpolation between keyframes,
               rotation retry, hold ≤0.5 s on loss
      ─► ROI: full-skin mask (oval − eyes/brows − mouth) + forehead(2) + malar(2), adaptive YCrCb skin gate
              (centre updated at keyframes), 2 background patches + frame-outside-face mean, head motion
      ─► CACHE: per-frame mean RGB per ROI (cache/traces/<condition>/<video>.npz)
      ─► BACK END: gap fill → cubic resample on timestamps → despike
               → CHROM (0.7) + POS (0.3) per ROI, band-pass 0.5–3.3 Hz, HR search range 40–180 bpm
               → per 8 s window (1 s hop): ridge-regress (λ = 0.05) out projected background/frame refs + head motion
               → spectra → SNR-softmax weights (full-skin floor 0.7) → **geometric** fusion over ROIs and methods
               → Viterbi per-second track; raw clip HR = **median of the track**
               → confidence c = logistic(peak mass, window consistency, head motion per second) ≈ P(|err| ≤ 10 bpm)
               → final clip HR = c · raw + (1 − c) · μ   (clip-level shrinkage; μ = 86.7 bpm, the train mean)
      ─► OUTPUTS: processed_output.csv, reference_signal.csv, RoundX_*.mat (docs/04)
```

Every number in `facevitals/config.py` cites docs/13 or a measurement; the frozen values in `config/round1_frozen.json` override the defaults.

**Deviation from the rule book:** the rule-book band 0.7–3 Hz is the **search range** (we use 40–180 bpm, because SRMC_AB contains PR = 40). The band-pass filter edges sit **outside** it, at 0.5/3.3 Hz. Filter edges on the range itself (0.65/3.0 Hz) cost 4.8 dB at 40 bpm and 6 dB at 180 bpm. Overall MAE did not change significantly (Δ −0.31 [−1.46, +0.80]), and the error on PR < 55 bpm clips fell from 21.5 to 12.0 bpm (`outputs/experiments/exp_band.py`).

## 3. Constraints

| | Simulation (in code, on raw videos) | Mitigation in the pipeline |
|---|---|---|
| **C1** ≤ 50 lux | Linear-light sensor model: g = lux / 2000 → shot noise + read noise. **Fixed exposure** (training slide) and **ISO-capped auto** (×8) variant; curve 333 / 167 / 67 / 50 / 33 lux. **Calibration:** the noise strength reproduces the real Dim clips from Bright ones at 1/9 of the light. The training session gives Dim ≈ 200 and Bright ≈ 2000 lux (ratio ≈ 1/10, docs/11 §4), so the reference is 2000 lux. The phones auto-exposed every recording, so the simulation depends only on the target lux, not on each clip's original light. *(Until 2 Dec 2026 the reference was labelled 300 lux; those runs were really 333 lux and are kept under that name.)* | Detection-only CLAHE; large skin mask (√N averaging); CHROM normalisation; confidence-gated prior |
| **C4** ≤ 640×480, QVGA stress | Antialiased bicubic fit-inside (MATLAB `imresize` equivalent) | Landmarker works on its own ≤480 px copy; the full-skin mask keeps thousands of pixels even at QVGA |
| **C5** ≤ 500 kbps, ≤ 10 fps | **Video stream:** real libx264 encode (imageio-ffmpeg, single-threaded so it is deterministic). The sender downscales to ≤640 px, **averages the source frames of each 1/10 s** (`tmix`, i.e. a 10 fps camera with full-period exposure) and encodes **without B-frames** (low-latency streaming). It aims at 90 % of the cap, then verifies the achieved bitrate and re-encodes if it is over: all 496 encodes are under their limit (500 kbps clips: median 447, max 460). Stress variants: default B-frames; plain frame dropping; 250 and 150 kbps. **On-device mode** (the C5 definition in docs/02): the phone runs the front end and sends 10 Hz ROI colour traces, about 13 kbps | Temporal pre-filter at the sender (stops >5 Hz noise aliasing into the pulse band); timestamp resampling; harmonic term only below Nyquist; confidence-gated prior when compression destroys the pulse; on-device mode avoids compression entirely |

## 4. Evaluation protocol
- **Splits:** `config/splits_round1.csv`, made by `tools/make_splits.py`.
  - Unit = `split_group`, so subjects that look like the same person stay together.
  - **Test:** 20 % of groups, 40 groups / 55 recordings (36 N, 19 AB). Frozen before any tuning. Run on 2 Dec 2026 after v1 was frozen, again after v2, and a third time after v3; each configuration was frozen on train before its run, and nothing was tuned on test.
  - **Train:** 80 %, 161 groups / 238 recordings (158 N, 80 AB), with 5 grouped folds. Out-of-fold (OOF) results = "validation" (criterion 2).
  - Stratified by N/AB × condition × skin tone.
- **Fitted quantities (train only):** the population mean μ = 86.7 bpm (σ = 15.5, used by v1/v2 only), and a 3-feature logistic confidence model (3 weights + intercept). Validation refits both without the held-out fold (`tools/freeze_round1.py`).
- **Every table includes:**
  - the mean predictor;
  - the shuffled-label chance;
  - raw (physics only) vs final (prior-gated) estimates;
  - strata by group (N/AB), device, skin tone and task.
- **Constraints** are evaluated **paired**: each condition vs the baseline on the same recordings, with a bootstrap 95 % CI of the MAE change.
- **Subsets:** the constraint subset (`config/constraint_subset_round1.txt`) holds all 55 test recordings and 76 stratified train recordings (51 N, 25 AB). The degradation curves (333/167/67/33 lux, 250/150 kbps) are on the train subset only.
- **Spot labels:** one pulse-oximeter reading per recording, at an unknown time within the clip.

## 5. Code map
| File | Role |
|---|---|
| `facevitals/config.py` | All parameters (defaults; frozen values in `config/round1_frozen.json`) |
| `facevitals/video.py` | Ingest |
| `facevitals/constraints.py` | C1 / C4 / C5 simulation, C5 on-device traces |
| `facevitals/extract.py`, `facevitals/roi.py` | Front end, trace cache |
| `facevitals/dsp.py`, `facevitals/hr.py` | Back end |
| `facevitals/quality.py` | Confidence calibration |
| `facevitals/pipeline.py` | Frozen configuration, final estimate, per-second table |
| `facevitals/export.py` | Submission files (docs/04) |
| `facevitals/metrics.py`, `facevitals/evaluation.py` | Metrics, chance test, bootstrap; evaluation helpers |
| `process_round1.py` (`.m` wrapper) | The one main function: baseline + C1 + C4 + C5 (+ stress variants) |
| `app_round1.py`, `facevitals/live.py` | Interactive app: recorded video or live camera, same pipeline frame by frame (identical final result) |
| `tools/extract_traces.py` | Batch front end |
| `tools/make_splits.py` | Splits |
| `tools/sweep_backend.py` | Configuration search and textbook baselines (train only) |
| `tools/freeze_round1.py` | OOF validation, then freeze the configuration |
| `tools/evaluate_frozen.py` | Evaluate the frozen pipeline per condition (`--report-test` once) |
| `tools/constraint_table.py` | Paired constraint-vs-baseline table |
| `tools/benchmark_round1.py` | Benchmark vs textbook methods and the mean predictor |
| `tools/profile_latency.py` | Per-stage latency |

## 6. Results

### 6.0 Headline numbers (configuration v3)
Held-out **test split** (55 recordings, 40 subject groups). HR in bpm; 95 % CI in brackets, resampling subject groups.

The test split was run three times:
- first for v1;
- then for v2;
- then for v3, after v3 was frozen on train from a train-only error analysis (§6.2), with nothing tuned afterwards.

All tables, including the ablation, are in [docs/15](15_final_results.md).

| Estimator | MAE | RMSE | r | Within 5 / 10 bpm |
|---|---|---|---|---|
| Mean predictor (train mean, 86.7) | 13.5 [9.1, 18.8] | 18.7 | — | 27 / 44 % |
| Textbook CHROM (best classical baseline) | 17.5 [12.7, 22.7] | 24.7 | 0.34 | 27 / 51 % |
| Ours, raw physics (no prior) | 12.7 [9.1, 17.0] | 18.2 | **0.59** | 33 / 60 % |
| **Ours, final** (submitted `clip_hr_bpm`, v3) | **11.2 [7.3, 16.2]** | **17.1** | 0.50 | **40 / 69 %** |

- **Shuffled-label chance** (97.5th percentile of within 5 bpm): raw 25 %, final 31 %.
  - Both estimators are above it; the final estimate clearly (40 %).
  - On train (238 recordings) both are clearly above chance: raw 43 % vs 22 %, final 34 % vs 28 %.
- **Ours vs textbook CHROM:** raw −4.8 [−7.9, −1.7], final −6.3 [−9.3, −3.3] bpm MAE. Significantly better.
- **Ours vs the mean predictor:** −2.2 [−5.0, +0.4] on test, better but **not significant**; −2.8 [−4.0, −1.5] on train, significant.
- **v3 vs v2 on test:** final −1.2 [−3.3, +1.0], r 0.38 → 0.50, within 5 33 → 40 %, within 10 64 → 69 %. On train −1.5 [−2.4, −0.7] (significant). The raw estimate is identical.
- **Constraints on the same 55 test recordings (final MAE):**
  - baseline 11.2;
  - C1 50 lux 12.9;
  - C4 640×480 11.7;
  - C5 video stream 14.1;
  - C5 on-device 11.5.
- **Latency:** 11.5 ms per frame on one laptop core at ≤640 px input (≈ 85 fps), plus 30 ms per 1 s update. The first HR arrives after 8 s.
- **Honest reading:**
  - The pipeline beats the textbook rPPG methods clearly and correlates with the reference (r = 0.59 raw, 0.50 final).
  - It is **not clinical-grade**. On these recordings, with one spot reading per clip, no method we tested is far from the mean predictor.
  - True high HR (> 100 bpm, e.g. after exercise) is still underestimated: test MAE 31 on those 11 clips. Mostly the pulse is not visible there, so no choice of prior fixes it (docs/15 Table 5).
  - The test split has been seen three times, so its numbers are slightly optimistic; the train OOF value (9.8) and test (11.2) bracket the expectation.

### 6.1 What the data allows (measured 1 Dec 2026)
- **Pulse visibility depends on the camera.** We aligned each clip's spectrum on its reference PR and averaged:
  - **iPhone HEVC 1080p clips:** CHROM power at the PR is **2.6×** the band average, a clear pulse peak. POS shows 2.2×; GREEN shows none.
  - **848×480 H.264 clips** (resting volunteers and ward patients): **flat (≈1.1×)**. There is almost no pulse in these files.
  - Timestamps were ruled out as the cause: the estimate/reference ratios are spread both sides of 1 (median 0.97).
- **Label timing:** first-10 s and last-10 s estimators are no better than the whole clip, so the unknown reading time is not the dominant error.
- **Task 3 (sit-ups):** shows a −9.6 bpm bias, consistent with breathing artefacts after exercise.
- **SRMC_AB (ward patients):** PR 40–131 bpm. In train validation, AB has the best within-5 rate (56 % raw), because most AB clips are HD recordings of resting patients.

### 6.2 Back-end choices (train only)
`tools/sweep_backend.py`, raw estimator.

**Selection sweep (SRMC_N train, 158 recordings):**

| Variant | MAE | r | Within 5 bpm |
|---|---|---|---|
| Default (10 s windows, skin floor 0.4, OLS regression) | 14.54 | 0.42 | 28 % |
| **No artefact regression** | 24.89 | 0.20 | 19 % |
| 8 s windows + skin floor 0.7 | 13.95 | 0.40 | 29 % |
| + more regressors (motion derivatives, CHROM background) | 18–20 | ≤ 0.13 | — |
| + **ridge 0.05** (frozen) | **13.43** | **0.44** | 30 % |
| In-phase coherence fusion (Architecture C) | 17.19 | 0.27 | 22 % |
| Label-free spectral whitening | 18.3–34.0 | ≤ 0.35 | — |

**Checks on N+AB train (238 recordings), paired bootstrap:**

| Change | Effect | Decision |
|---|---|---|
| Filter edges 0.5/3.3 Hz instead of 0.65/3.0 | Δ MAE −0.31 [−1.46, +0.80]; PR < 55: 21.5 → 12.0 | **Adopted** (design rule, no overall cost) |
| Codec frame-type pattern regressed (vs off) | base +0.25 [−0.01, +0.66] (borderline); **C5 −2.4, C5 with B-frames −2.6 [−5.7, −0.1], frame-drop −2.0 when off** | **Turned off** |

**Peak selection (v2, 2 Dec 2026; train OOF, 238 recordings).** The diagnosis (`ceiling.py`) found that clips more than 20 bpm off are 23 % of clips but carry 59 % of the error. In 35 % of those big misses the true HR was the 2nd or 3rd spectral peak, a selection error. In the other 65 % no top-3 peak was near it, so no pulse could be recovered.

| Variant | Raw MAE / r / within 5 | Final MAE / r / within 5 | Decision |
|---|---|---|---|
| v1 (weighted-mean fusion, mean over windows, γ_max 1) | 12.86 / 0.41 / 41 % | 11.63 / 0.31 / 39 % | — |
| 2nd-harmonic support (additive or multiplicative) | 15.9–38.2 / ≤ 0.27 | worse | Rejected: no measurable harmonic in these videos |
| Longer windows 12 / 16 / 20 s | 13.3 / 14.2 / 14.5 | — | Rejected |
| Geometric fusion over ROIs/methods | 12.39 / 0.40 / 42 % | 11.50 / 0.32 / 42 % | — |
| Viterbi track median | 12.16 / 0.47 / 41 % | 11.34 / 0.34 / 39 % | — |
| Geometric fusion + geometric mean over time | 11.86 / 0.44 / 44 % | 11.22 / 0.35 / 43 % | — |
| **Geometric fusion + track median, γ_max 0.75 (v2)** | **11.68 / 0.51 / 43 %** | **11.31 / 0.39 / 39 %** | **Adopted** |

- **v2 vs v1, paired bootstrap:**
  - raw MAE −1.18 [−2.36, −0.11], which is significant;
  - final MAE −0.32, r +0.08.
- **Prior strength γ_max (0.5 / 0.75 / 1)** was chosen on the mean final MAE over baseline, C1 (the 333-lux run, then labelled 50 lux), C4 and C5 on the train constraint subset: 11.95 / **11.55** / 11.77, against 12.21 for v1.
  - γ 0.5 gave the best baseline (11.05) but hurt C5, where the prior does useful work.
  - With γ 0.75, every official condition is better than or equal to v1.
- **HD recordings (v2 raw):**
  - HEVC ≥ 1080p: MAE 10.3, r 0.61, 48 % within 5;
  - H.264 ≥ 1080p: MAE 9.8, r 0.51.
- **Weakness:** the 848×480 clips (raw 16.3, r 0.14).

**Final estimate (v3, 2 Dec 2026; train OOF, 238 recordings, test not opened).** An error analysis of the v2 OOF predictions against the reference found three things:
- **The final estimate was compressed toward the middle.** The slope of estimate vs reference was 0.55 raw and 0.28 final.
- **Low HR was hurt by the prior.** Below 70 bpm the raw MAE was 5.6–6.1, but the final 16.9. The window prior bent the Viterbi track toward 87 bpm even where the raw peak was right.
- **High HR is a data limit.** Above 100 bpm the reference was among the top 3 spectral peaks in only 34 % of clips (exercise Tasks 1 and 3 are the worst).

Two fixes followed, chosen by a rule written down before the runs (docs/15 Table 3b):
- **Fix 1:** the prior acts once, at clip level: final = c · raw + (1 − c) · μ.
- **Fix 2:** the confidence c uses peak mass, window consistency (agreement of per-window peaks) and head motion per second (independent of resolution and frame rate).

| Candidate | Final MAE / r / within 5 / within 10 | Δ vs v2 [95 % CI] | Cross-group N→AB / AB→N | Decision |
|---|---|---|---|---|
| v2 (window prior γ_max 0.75, 1 feature) | 11.31 / 0.39 / 39 % / 58 % | — | 11.2 / 11.5 | — |
| Fix 2 alone | 11.13 / 0.39 / 42 % / 60 % | −0.18 [−0.47, +0.05] | 11.4 / 11.2 | — |
| Fix 1 alone | 10.27 / 0.52 / 34 % / 60 % | −1.04 [−1.89, −0.24] | 10.4 / 10.7 | — |
| Fix 1 with c^0.5, keep raw if c ≥ 0.6, + fix 2 | 10.31 / 0.54 / 40 % / 62 % | −1.00 [−1.96, −0.09] | 10.0 / 10.7 | Rejected: C5 worse |
| **Fix 1 + fix 2 (v3)** | **9.78 / 0.55 / 34 % / 63 %** | **−1.53 [−2.39, −0.74]** | **9.8 / 10.3** | **Adopted** |

- **Calibrator:** the three weights keep their sign on both groups (peak mass +, consistency +, motion −). Confidence AUROC rises from 0.65 to 0.72.
- **Constraint check (train subset, final MAE, v2 → v3):**
  - baseline 11.5 → 9.6;
  - C4 640×480 11.7 → 10.8;
  - C1 50 lux 11.4 → 10.9;
  - C5 video 13.2 → 13.4 (neutral);
  - on-device 11.8 → 10.6;
  - mean over these 11.9 → 11.1.
- **Price of v3:**
  - Within 5 bpm on train is lower (39 → 34 %). Shrinking an uncertain clip partway to the mean reduces large errors but rarely lands within 5. On test, within 5 rose (33 → 40 %).
  - The C5 B-frame stress case is worse (13.6 → 16.0, CI includes 0).

What the sweep showed:
- **Artefact regression is the single most important stage.**
- **Over-regression removes the pulse**, so the regression is ridge-regularised.
- Coherence fusion, whitening and codec-pattern regression were rejected. The architects' earlier "GOP comb halves the C5 error" (§1) came from 6 clips with a nondeterministic encoder and did not hold on 76 clips.

### 6.3 Validation: frozen pipeline v3, train out-of-fold (N + AB, 238 recordings)
`tools/freeze_round1.py` → `outputs/eval/cv_round1.csv`. The prior mean and the calibrator are refitted without the held-out fold. Confidence AUROC (OOF) = 0.72 (v2: 0.65). Mean predictor MAE: all 12.5, N 11.9, AB 13.7, 848×480 9.5.

| Stratum (n) | Raw MAE / r / within 5 | **Final MAE** / r / within 10 |
|---|---|---|
| **All (238)** | **11.7 / 0.51 / 43 %** (chance ≤ 22 %) | **9.8** / 0.55 / 63 % |
| N (158) | 12.2 / 0.55 / 33 % | 9.8 / 0.59 / 60 % |
| AB (80) | 10.6 / 0.43 / **62 %** | 9.7 / 0.48 / 69 % |
| HEVC ≥ 1080p (142) | 10.3 / 0.61 / 48 % | 10.0 / 0.63 / 63 % |
| H.264 ≥ 1080p (38) | 9.8 / 0.51 / 55 % | **8.1** / 0.56 / **74 %** |
| H.264 848×480 (58) | 16.3 / 0.14 / 22 % | 10.4 / 0.17 / 55 % |
| Skin: Dark (84) / Medium Fair (105) / Fair (49) | 12.4 / 10.4 / 13.3 | 9.9 / 9.6 / 10.0 |
| Task: Resting (144) / 1 (34) / 2 (30) / 3 (30) | — | 9.2 / 10.5 / 9.2 / 12.6 |

- **Raw vs final:**
  - With v3 the final MAE is lower than raw in every stratum, including HD recordings, where v2's window prior made it worse.
  - On the 848×480 clips the shrinkage toward the mean is what keeps the final reasonable.
  - No resolution feature is used: under C4 every clip is low-resolution, so it would mislead the calibrator. The motion feature is per second and relative to face size, so it does not depend on resolution or frame rate.
- **Skin tone:** final MAE is within 0.3 bpm of the overall value for every skin tone.
- v2 (final 11.3 / 0.39 / 58 %) is in `outputs/eval/cv_round1_v2.csv`.

### 6.4 Benchmark: same recordings, same front end
`tools/benchmark_round1.py`. Textbook = one projection on the face-skin mask, rule-book band 0.7–3 Hz, no artefact regression, no fusion, peak of the window-averaged spectrum (the classical evaluation in rPPG-Toolbox, docs/13 §6).

| Method | Train OOF MAE / r / within 5 (238) | **Test** MAE / r / within 5 (55) |
|---|---|---|
| Mean predictor | 12.5 / — / 23 % | 13.5 / — / 27 % |
| GREEN | 28.7 / 0.01 / 13 % | 35.5 / −0.07 / 9 % |
| POS | 19.0 / 0.23 / 32 % | 21.9 / 0.40 / 18 % |
| CHROM | 16.2 / 0.27 / 34 % | 17.5 / 0.34 / 27 % |
| Ours v2 / v3, raw | 11.7 / **0.51** / **43 %** | 12.7 / **0.59** / 33 % |
| Ours v2, final | 11.3 / 0.39 / 39 % | 12.4 / 0.38 / 33 % (within 10: 64 %) |
| **Ours v3, final** | **9.8** / 0.55 / 34 % | **11.2** / 0.50 / **40 %** (within 10: 69 %) |

- **Published context** (different data, so not directly comparable; docs/13 §6): POS on MMPD (low light, 320×240, darker skin) scores MAE 12.4 / r 0.18, and CHROM 13.7 / r 0.08. Our raw estimator reaches similar MAE with a much higher correlation, on data that is at least as hard (phone recordings, ward patients, spot labels).
- **Pretrained deep models, zero-shot** (docs/15 Table 7). Setup: seven rPPG-Toolbox models (DeepPhys, TS-CAN, EfficientPhys, PhysNet, PhysFormer, RhythmFormer, FactorizePhys), with the checkpoints trained on PURE and on UBFC-rPPG, fed our tracked face box. They ran on 292 of the 293 recordings: one 5 s clip is shorter than a model chunk.

  | Method | Train MAE / r (237) | **Test** MAE / r (55) |
  |---|---|---|
  | Best deep: FactorizePhys (UBFC) | 12.5 / 0.43 | 13.3 / 0.44 |
  | PhysFormer (UBFC) | 16.4 / 0.09 | 15.2 / 0.22 |
  | RhythmFormer (UBFC) | 17.9 / 0.15 | 17.5 / 0.36 |
  | PhysNet (UBFC) | 18.6 / 0.07 | 20.5 / −0.17 |
  | DeepPhys, TS-CAN, EfficientPhys (both checkpoints) | 23–28 / ≈ 0 | 26–35 / ≈ 0 |
  | **Ours v3, final** | **9.8 / 0.55** | **11.2 / 0.50** |

  - No deep model beats ours: 12 of 14 are significantly worse on test, and all 14 on train.
  - Most deep models lock onto low frequencies (motion), with biases of −17 to −34 bpm.

### 6.5 Constraints (paired with the baseline on the same recordings)
`tools/constraint_table.py`. Configuration v3 (raw is the same as v2; v2 final numbers in docs/15 Table 4 and `outputs/eval/v2_test/`).
- **Δ raw** = change in raw MAE vs the baseline (95 % CI).
- **Final** = the submitted estimate.
- **C1 lux levels are physical** (reference = organizer Bright ≈ 2000 lux, §3). Runs labelled "50 / 25 / 10 / 5 lux" before 2 Dec 2026 were really 333 / 167 / 67 / 33 lux and are listed under those names.

**Train subset (76 recordings: 51 N, 25 AB; mean predictor 12.5):**

| Condition | Raw MAE | Raw r | Δ raw [95 % CI] | Final MAE | Final within 10 |
|---|---|---|---|---|---|
| Baseline (original video) | 12.8 | 0.47 | — | 9.6 | 62 % |
| **C4** 640×480 (79 recordings) | 14.0 | 0.37 | +1.6 [−0.7, +4.0] | 10.8 | 61 % |
| C4 320×240 (stress) | 16.6 | 0.22 | +3.8 [+1.3, +6.6] | 12.1 | 53 % |
| C1 333 lux, fixed exposure | 12.2 | 0.52 | −0.5 [−2.1, +1.0] | 10.0 | 61 % |
| C1 333 lux, auto exposure | 12.3 | 0.50 | −0.4 [−2.2, +1.2] | 9.3 | 66 % |
| C1 167 lux | 12.5 | 0.48 | −0.2 [−2.5, +2.2] | 10.2 | 66 % |
| C1 67 lux | 13.0 | 0.38 | +0.2 [−2.4, +3.0] | 10.4 | 64 % |
| **C1** 50 lux, fixed exposure | 14.0 | 0.35 | +1.2 [−1.6, +4.4] | 10.9 | 61 % |
| C1 50 lux, auto exposure (ISO ×8) | 14.9 | 0.33 | +2.1 [−0.3, +4.7] | 11.5 | 55 % |
| C1 33 lux | 16.7 | 0.24 | +3.9 [+0.4, +7.7] | 11.6 | 62 % |
| **C5** video, 500 kbps, 10 fps | 18.6 | 0.07 | +5.8 [+1.9, +10.3] | 13.4 | 49 % |
| C5 video, 250 kbps | 18.8 | 0.14 | +6.0 [+1.9, +10.4] | 13.5 | 47 % |
| C5 video, 150 kbps | 16.9 | 0.19 | +4.1 [+0.5, +8.0] | 12.2 | 54 % |
| C5 video, frame dropping instead of averaging | 18.8 | 0.10 | +6.0 [+2.0, +10.2] | 13.3 | 50 % |
| C5 video with B-frames (stress) | 24.2 | −0.06 | +11.4 [+6.4, +16.7] | 16.0 | 46 % |
| **C5 on-device** (10 Hz traces, 13 kbps) | 14.2 | 0.32 | +1.4 [−0.8, +3.8] | 10.6 | 61 % |

The calibrator was fitted on all train recordings, so these train final values are slightly optimistic (as they were for v2).

- **v3 vs v2 on this subset (final MAE):**
  - baseline 11.5 → 9.6;
  - C4 11.7 → 10.8;
  - C1 50 lux 11.4 → 10.9;
  - C5 13.2 → 13.4;
  - on-device 11.8 → 10.6;
  - stress cases: C4 320×240 11.5 → 12.1, C1 50 lux auto 11.0 → 11.5, C5 with B-frames 13.6 → 16.0 (none significant).
- **Trade-off:** v3 keeps more of the raw estimate, so where the raw estimate degrades (C4 320×240, C5 video) the final follows it a little more than with v2.
- **Raw, v2 vs v1:** the raw estimate under C4 and C5 is a little worse than v1 (C4 12.4 → 14.0, C5 17.0 → 18.6), because the track median follows the noisier low-resolution spectra.

**Test split (55 recordings; mean predictor 13.5):**

| Condition | Raw MAE | Raw r | Δ raw [95 % CI] | Final MAE | Final r | Final within 10 |
|---|---|---|---|---|---|---|
| Baseline | 12.7 | 0.59 | — | 11.2 | 0.50 | 69 % |
| **C4** 640×480 | 13.1 | 0.57 | +0.4 [−0.7, +1.4] | 11.7 | 0.51 | 60 % |
| C4 320×240 (stress) | 14.3 | 0.45 | +1.6 [−1.4, +4.9] | 12.2 | 0.45 | 55 % |
| C1 333 lux, fixed | 14.2 | 0.42 | +1.5 [−1.6, +4.8] | 12.7 | 0.30 | 58 % |
| C1 333 lux, auto | 11.1 | 0.70 | −1.6 [−3.9, +0.1] | 10.3 | 0.62 | 65 % |
| **C1** 50 lux, fixed | 14.8 | 0.42 | +2.1 [−1.2, +5.8] | 12.9 | 0.32 | 60 % |
| C1 50 lux, auto (stress) | 12.7 | 0.54 | 0.0 [−2.6, +2.6] | 12.0 | 0.42 | 58 % |
| **C5** video, 500 kbps, 10 fps | 16.6 | 0.26 | +3.9 [−0.5, +8.5] | 14.1 | 0.19 | 56 % |
| C5 video with B-frames (stress) | 21.8 | 0.14 | +9.0 [+4.2, +14.2] | 16.7 | 0.07 | 42 % |
| **C5 on-device** | 13.1 | 0.56 | +0.3 [−0.7, +1.4] | 11.5 | 0.49 | 64 % |

- **v3 − v2 final on test:** C4 −0.7, C1 50 lux +0.1, C5 video +0.1, on-device −1.4, C5 with B-frames +2.0 (no CI excludes 0; docs/15 Table 4).

What the constraint tables show:
- **C4 (640×480) and C1 down to 67 lux cost nothing measurable.** The large full-skin mask averages thousands of pixels, and CHROM normalises brightness.
  - At the official 50 lux the raw estimate loses 1–2 bpm (CIs include 0). The final estimate loses 1.6 bpm on test (CI includes 0).
  - The loss becomes significant at 33 lux. This is consistent with docs/13 §8 (POS fails near 1 lux in [24]).
- **C5 video stream:**
  - **The frame rate is fixed by the sender design.** Decimating the cached baseline traces to 10 fps without compression: dropping frames raises raw MAE 12.7 → 17.3, while averaging each 1/10 s keeps 12.7 (`outputs/experiments/exp_c5_rate.py`). On real encodes, averaging beats dropping by 3.7 bpm (v1).
  - **Compression is the remaining loss.** At 500 kbps, H.264 removes most of the sub-grey-level pulse (+3.9 raw on test). No x264 setting helped reliably: `grain`, AQ off, DCT decimation off and 320 px all had paired CIs spanning zero (`exp_c5_encoder.py`).
  - **B-frames are clearly harmful** (+9.0 on test). A low-latency, no-B-frame sender is the right C5 design.
- **The confidence-weighted shrinkage keeps the final estimate bounded:** in every official condition the final MAE stays within 9.6–13.4 on train and 11.2–14.1 on test, even where the raw estimate loses most of the pulse. Only the B-frame stress case goes above (16–17).
- **C5 on-device mode** keeps baseline accuracy (test Δ raw +0.3) at 13 kbps, 1/38 of the budget. It is our **recommended C5 deployment**. The video-stream result is reported as the worst case.

### 6.6 Latency (Criterion 4)
`tools/profile_latency.py` → `outputs/eval/latency.csv`. Development laptop: Intel 13th-gen mobile CPU, **one core**, OpenCV single-threaded, idle machine, 2 Dec 2026. Units are ms per frame unless stated.

| Source → analysed | Decode | Constraint sim | Detection resize | Landmarker (10 Hz) | ROI sampling | **Front end total** (excl. decode) | Real-time factor |
|---|---|---|---|---|---|---|---|
| 848×480 → 848×480, 20 fps | 1.3 | — | 1.4 | 3.2 (6.6 ms/call) | 5.6 | **11.8** | 0.26 |
| 848×480 → 640×362 (C4), 20 fps | 0.9 | 1.1 | 0.8 | 3.3 (6.8 ms/call) | 5.7 | **11.8** | 0.25 |
| 1280×720 → 640×360 (C4), 30 fps | 1.8 | 2.4 | 0.7 | 2.1 (6.3 ms/call) | 5.7 | **11.5** | 0.40 |
| 1920×1440 → 1920×1440, 30 fps | 19.3 | — | 2.5 | 2.4 (7.3 ms/call) | 9.0 | 15.0 | 1.03 |
| 2160×3840 (4K) → 4K, 30 fps | 59.5 | — | 8.1 | 3.8 (11.3 ms/call) | 11.6 | 24.8 | 2.53 |

- **Back end:** 30 ms per 1 s update (8 s window); 65–100 ms for a full 30 s clip; 70 ms for on-device 10 Hz traces. **Model load:** 1.2 s, once. **Model size:** `face_landmarker.task` 3.6 MB (float16). Our own fitted parameters are 5 numbers (calibrator: 3 weights + intercept; population mean μ), plus the feature standardisation.
- **Deployment case (camera delivers ≤640×480):**
  - the front end needs ≈ 11.5 ms per frame on one laptop core: up to ≈ 85 fps, or 0.35 core at 30 fps and 0.12 core at 10 fps;
  - the back end adds 0.03 core.
- **Offline-only costs:** the high real-time factors of the HD/4K rows come from software decode of the organizer files and the constraint-simulation downscale.
- **Algorithmic latency:**
  - first HR after one 8 s window, then an update every second;
  - each per-second value describes the window centred about 4 s earlier;
  - landmark keyframes add ≤ 0.1 s of buffering;
  - the clip HR is available at the end of the recording.
  - The Viterbi tracker uses future samples (file mode); live mode (Round 3) needs a forward or fixed-lag version.
- **Edge estimate (extrapolation, not measured).** We assume a Raspberry Pi 4 core is ≈ 8–10× slower than this laptop core and a Pi 5 ≈ 3× slower; these single-core ratios are our assumption.
  - **Raspberry Pi 4:** front end ≈ 90–115 ms per frame, back end ≈ 0.25–0.3 s per update.
    - **10 fps (the C5 rate): real-time on ≈ 1.3 of its 4 cores.**
    - 30 fps: ≈ 3.5 cores, borderline.
  - **Raspberry Pi 5:** ≈ 35 ms per frame. **30 fps on ≈ 1.1 cores.**
  - For comparison, docs/13 §7 quotes POS at 27 ms/frame on a Pi 4 [18], and face detection dominated a published Pi 4 pipeline [42].
  - Cheap savings if needed: landmarks at 5 Hz; ROI masks rebuilt only at keyframes (ROI sampling is the largest stage); a back-end update every 2 s.
  - To be measured on hardware (docs/12).

### 6.7 Expected numbers on unseen recordings (e.g. the organizers' private set)
These follow from the v3 test split (subject-independent) and the train OOF validation. They assume recordings like the organizer data: 30 s phone clips at 40–60 cm. The test split has been seen three times, so its point estimates are slightly optimistic.

| | Expected (test point estimate, 95 % CI of the MAE) |
|---|---|
| Final clip HR MAE | **≈ 11–12 bpm** (test 11.2, CI 7–16; train OOF 9.8) |
| Within 5 / 10 bpm | ≈ 35–40 % / ≈ 63–69 % |
| Correlation with the reference | r ≈ 0.5 (final), ≈ 0.6 (raw) |
| Bias | **−3 (train) to −6 (test) bpm**: high HR (> 100, e.g. after exercise) is underestimated |
| Under C1 (50 lux) / C4 (VGA) | ≈ baseline + 1.6 / + 0.5 bpm final on test |
| Under C5 video stream (500 kbps, 10 fps) | final ≈ 14 bpm; raw degrades by ≈ 4 bpm |
| Under C5 on-device mode | ≈ baseline |
| Throughput / first estimate | ≈ 85 fps per laptop core at VGA; first HR after 8 s |

What drives the spread:
- **Recording device:** HD clips carry a visible pulse, while the 848×480 H.264 clips carry almost none.
- **Heart rate range:** the shrinkage pulls low-confidence clips toward 87 bpm, so high HR with a weak pulse is underestimated.
- **Spot-label timing:** one reading per clip, at an unknown time.

### 6.8 Limitations and next steps
1. **The labels limit the measurable accuracy.** One spot reading per clip at an unknown time means a perfect per-second estimator would still show error. Resting clips are the clean benchmark.
2. **848×480 phone clips** carry almost no pulse. Their estimate is weak, and the gate cannot always fall back to the prior in time.
3. **High HR is underestimated** (e.g. S_N62 Task 2/3: reference 134–135, estimate 85–89). v3 removed the low-HR penalty of the prior but not this one: above 100 bpm the reference is mostly not among the top spectral peaks (train: 66 % of clips). Candidates for Round 2: task-aware windows, motion-robust projections for exercise clips, and a confidence that can tell a true high-HR peak from noise.
4. **C5 video compression** removes most of the pulse; the on-device mode is the mitigation.
5. **Next:**
   - measuring latency on a Raspberry Pi;
   - a forward-only tracker for live mode;
   - reusing the same front end and traces for SpO₂ (Round 2).
