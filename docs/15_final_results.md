# 15 — Round 1 final results and ablation (one place)

Frozen pipeline **v2** (`config/round1_frozen.json`), organizer data SRMC_N + SRMC_AB, heart rate in bpm. 2 Dec 2026.

- **Train** = out-of-fold validation: 238 recordings, 161 subject groups, 5 grouped folds. The prior and the calibrator are refitted without the held-out fold.
- **Test** = held-out split: 55 recordings, 40 groups (36 N, 19 AB).
  - It was run for **v1** first, then once more for **v2**. v2 was frozen on train before this second look, and nothing was tuned after it.
- **95 % CIs** resample subject groups, so repeated recordings of one person stay together.
- **Raw** = physics only. **Final** = confidence-gated prior, the submitted `clip_hr_bpm`.

Regenerate:

| Table | Command | Output |
|---|---|---|
| 1, 2 | `tools/final_results.py` | `outputs/eval/final_results*.csv` |
| 3 | `tools/ablation_round1.py` | `outputs/eval/ablation_round1.csv` |
| 4 | `tools/constraint_table.py --split train` / `--split test` | — |
| 5 | `tools/evaluate_frozen.py --report-test` | — |
| 6 | `tools/profile_latency.py` | — |

## Table 1 — Main results: ours vs baselines

| Method | Train MAE [95 % CI] | Train r | Train within 5 / 10 | **Test MAE [95 % CI]** | Test RMSE | Test r | Test within 5 / 10 | Test bias |
|---|---|---|---|---|---|---|---|---|
| Mean predictor (train mean 86.7) | 12.5 [11.1, 14.1] | — | 23 / 49 % | 13.5 [9.1, 18.8] | 18.7 | — | 27 / 44 % | −4.1 |
| Textbook GREEN | 28.7 [25.3, 31.8] | 0.01 | 13 / 17 % | 35.5 [28.4, 42.6] | 41.1 | −0.07 | 9 / 9 % | −35.5 |
| Textbook POS | 19.0 [16.4, 21.6] | 0.23 | 32 / 44 % | 21.9 [17.3, 26.8] | 28.4 | 0.40 | 18 / 38 % | −18.8 |
| Textbook CHROM (best classical) | 16.2 [13.9, 18.5] | 0.27 | 34 / 49 % | 17.5 [12.7, 22.7] | 24.7 | 0.34 | 27 / 51 % | −11.2 |
| Ours v1, raw | 12.9 [10.9, 14.9] | 0.41 | 41 / 57 % | 13.6 [9.8, 17.7] | 19.9 | 0.50 | 36 / 60 % | −7.2 |
| Ours v1, final | 11.6 [10.1, 13.2] | 0.31 | 39 / 56 % | 12.5 [7.9, 17.9] | 18.7 | 0.36 | 40 / 62 % | −7.0 |
| **Ours v2, raw** | **11.7** [10.1, 13.3] | **0.51** | **43 / 59 %** | 12.7 [9.1, 17.0] | **18.2** | **0.59** | 33 / 60 % | −6.0 |
| **Ours v2, final (submitted)** | **11.3** [9.9, 12.7] | 0.39 | 39 / 58 % | **12.4** [8.0, 17.6] | 18.4 | 0.38 | 33 / **64 %** | −6.9 |

How to read the table:
- **Textbook** means one projection on the face-skin mask, band 0.7–3 Hz, no artefact regression, no fusion, and the peak of the averaged spectrum (rPPG-Toolbox style). It uses the same front end.
- **Shuffled-label chance** (97.5th percentile of within 5 bpm), test:
  - v2 raw 25 %, final 31 %;
  - train: raw 22 %, final 26 %.
- **Above chance:** ours is above chance on train for both estimators. On test, v2 raw (33 %) is above chance, but v2 final (33 %) is only borderline.
- **Bland–Altman 95 % limits (test, v2 final):** −40.7 to +27.0 bpm.
  - The figure for baseline, C1, C4 and C5 is `outputs/figures/bland_altman_test_final.png` (`tools/plot_bland_altman.py --split test`).
  - The negative trend at high HR (> 100 bpm) is the high-HR underestimation.

## Table 2 — Paired MAE differences (negative = first one better)

| Comparison | Train Δ MAE [95 % CI] | Test Δ MAE [95 % CI] | Verdict |
|---|---|---|---|
| v2 final − mean predictor | −1.2 [−2.7, +0.2] | −1.1 [−3.1, +1.1] | Better, **not significant** |
| v2 raw − textbook CHROM | −4.5 [−6.2, −2.8] | −4.8 [−7.9, −1.7] | **Significantly better** |
| v2 final − textbook CHROM | −4.9 [−6.8, −2.9] | −5.1 [−8.5, −1.9] | **Significantly better** |
| v2 raw − v1 raw | −1.2 [−2.4, −0.1] | −0.9 [−2.8, +0.8] | Better (significant on train) |
| v2 final − v1 final | −0.3 [−1.1, +0.5] | −0.1 [−1.1, +0.9] | Equal within noise |

**Summary:**
- On held-out recordings v2 confirms the train result: raw r 0.50 → 0.59 and raw MAE 13.6 → 12.7. The final estimate is unchanged (12.5 → 12.4).
- Ours beats every textbook method by about 5 bpm.
- Ours is not significantly better than always answering the population mean.

## Table 3 — Ablation: remove one component from v2 (train out-of-fold, 238 recordings)
Each row changes one thing and re-runs the full validation. The Δ columns are the MAE change vs v2 (positive = worse). **Bold** = the 95 % CI excludes 0.

| Variant (one change vs v2) | Raw MAE / r / within 5 | Δ raw [95 % CI] | Final MAE / r / within 10 | Δ final [95 % CI] |
|---|---|---|---|---|
| **v2 frozen (reference)** | **11.68 / 0.51 / 43 %** | — | **11.31 / 0.39 / 58 %** | — |
| No artefact regression | 18.28 / 0.25 / 34 % | **+6.59 [+4.42, +8.66]** | 12.48 / 0.34 / 58 % | +1.17 [−0.43, +2.78] |
| POS only (no CHROM) | 14.86 / 0.36 / 37 % | **+3.18 [+1.84, +4.50]** | 11.36 / 0.39 / 59 % | +0.05 [−0.84, +0.95] |
| Skin floor 0.4 instead of 0.7 | 13.21 / 0.40 / 35 % | **+1.52 [+0.43, +2.73]** | 11.86 / 0.32 / 56 % | +0.55 [−0.22, +1.28] |
| v1 back end (mean fusion + mean over windows + γ_max 1) | 12.86 / 0.41 / 41 % | **+1.18 [+0.07, +2.39]** | 11.63 / 0.31 / 56 % | +0.32 [−0.46, +1.10] |
| Band 0.65–3.0 Hz instead of 0.5–3.3 | 12.73 / 0.43 / 40 % | +1.04 [−0.10, +2.19] | 11.32 / 0.36 / 56 % | +0.01 [−0.66, +0.82] |
| Full-skin ROI only (no forehead or cheeks) | 12.45 / 0.46 / 42 % | **+0.77 [+0.07, +1.56]** | 11.18 / 0.39 / 59 % | −0.13 [−0.69, +0.48] |
| CHROM only (no POS) | 12.45 / 0.40 / 38 % | +0.76 [−0.33, +1.93] | 11.72 / 0.34 / 57 % | +0.41 [−0.15, +1.01] |
| Mean spectrum over windows instead of track median | 12.39 / 0.40 / 42 % | +0.71 [−0.35, +1.90] | 11.43 / 0.36 / 59 % | +0.12 [−0.51, +0.69] |
| Weighted-mean instead of geometric fusion | 12.16 / 0.47 / 41 % | +0.48 [−0.15, +1.17] | 11.33 / 0.35 / 60 % | +0.02 [−0.32, +0.40] |
| 10 s windows instead of 8 s | 12.04 / 0.47 / 43 % | +0.35 [−0.38, +1.16] | 11.46 / 0.41 / 58 % | +0.15 [−0.76, +0.95] |
| OLS instead of ridge 0.05 | 11.79 / 0.49 / 43 % | +0.11 [−0.80, +1.00] | 11.25 / 0.37 / 59 % | −0.06 [−0.54, +0.43] |
| Codec frame-type pattern regressed | 11.63 / 0.51 / 42 % | −0.06 [−0.14, 0.00] | 11.27 / 0.40 / 58 % | −0.04 [−0.15, +0.07] |
| Prior γ_max 0.5 instead of 0.75 | (unchanged) | — | 11.05 / 0.44 / 58 % | −0.26 [−0.60, +0.07] |
| Prior γ_max 1.0 instead of 0.75 | (unchanged) | — | 11.27 / 0.36 / 59 % | −0.04 [−0.58, +0.51] |
| No prior (γ = 0) | = raw column | — | 11.68 / 0.51 / 59 % | +0.37 |

What the ablation shows:
- **Artefact regression is the core of the method.** Without it raw MAE rises by 6.6 bpm and r halves (0.51 → 0.25).
- **CHROM carries the signal.** POS alone is clearly worse; the 0.7/0.3 blend is at least as good as CHROM alone.
- **A strong full-skin weight (floor 0.7) and the extra forehead and cheek ROIs** each help significantly.
- **Peak selection (v2 vs v1) is significant as a package.** Its parts (geometric fusion, track median), taken one at a time, are within noise.
- **The final estimate is robust to every single change** (no CI excludes 0), because the gated prior absorbs failures. The raw columns show what each stage contributes.
- **Kept although neutral here, because of other evidence:**
  - Ridge instead of OLS: chosen on the SRMC_N sweep (13.95 → 13.43). On N + AB it is neutral, and it guards against over-regression when references are added.
  - Codec-pattern regression is off: neutral on the baseline, but on the C5 encodes it was worse (C5 with B-frames: off is 2.6 [0.1, 5.7] bpm better, docs/14 §6.2).
  - γ_max 0.75 rather than 0.5: chosen on the mean over the official conditions (11.55 vs 11.95). 0.5 is best on the baseline alone but hurts C5, where the prior does real work.

**Explored earlier and rejected** (other protocols, so not directly comparable with Table 3; raw estimator):

| Idea | Protocol | Result | Source |
|---|---|---|---|
| More regressors (motion derivatives, CHROM background) | SRMC_N train, 158 | MAE 18–20, r ≤ 0.13 (over-regression) | docs/14 §6.2 |
| In-phase coherence fusion (Architecture C) | SRMC_N train | 17.19 vs 13.43 | docs/14 §6.2 |
| Label-free spectral whitening | SRMC_N train | 18.3–34.0 | docs/14 §6.2 |
| 2nd-harmonic support (additive or multiplicative) | N + AB OOF | 15.9–38.2 | docs/14 §6.2 |
| Longer windows 12 / 16 / 20 s | N + AB OOF | 13.3 / 14.2 / 14.5 | docs/14 §6.2 |
| Richer confidence model (several quality features) | N + AB OOF, cross-group checks | unstable signs; trained on N, worse on AB | not adopted |

## Table 4 — Constraints (paired with the baseline on the same recordings, v2)
- **Δ raw** = raw MAE change vs the baseline, with 95 % CI. **Bold** = official Round 1 setting.
- **C1 lux levels are physical:** the reference is the organizers' Bright light, ≈ 2000 lux. The earlier "50 lux" runs were really 333 lux and are listed as such.

| Condition | Train subset (76) raw MAE / r | Train Δ raw [95 % CI] | Train final MAE / within 10 | **Test (55) raw MAE / r** | Test Δ raw [95 % CI] | **Test final MAE / r / within 10** |
|---|---|---|---|---|---|---|
| Baseline (original video) | 12.8 / 0.47 | — | 11.5 / 61 % | 12.7 / 0.59 | — | **12.4** / 0.38 / 64 % |
| **C4 640×480** | 14.0 / 0.37 | +1.6 [−0.7, +4.0] | 11.7 / 58 % ¹ | 13.1 / 0.57 | +0.4 [−0.7, +1.4] | **12.4** / 0.45 / 62 % |
| C4 320×240 (stress) | 16.6 / 0.22 | **+3.8 [+1.3, +6.6]** | 11.5 / 54 % | 14.3 / 0.45 | +1.6 [−1.4, +4.9] | 13.4 / 0.39 / 53 % |
| C1 333 lux, fixed exposure | 12.2 / 0.52 | −0.5 [−2.1, +1.0] | 10.0 / 62 % | 14.2 / 0.42 | +1.5 [−1.6, +4.8] | 12.2 / 0.39 / 60 % |
| C1 333 lux, auto exposure | 12.3 / 0.50 | −0.4 [−2.2, +1.2] | 11.4 / 59 % | 11.1 / 0.70 | −1.6 [−3.9, +0.1] | 11.3 / 0.52 / 62 % |
| C1 167 lux | 12.5 / 0.48 | −0.2 [−2.5, +2.2] | 11.6 / 55 % | — | — | — |
| C1 67 lux | 13.0 / 0.38 | +0.2 [−2.4, +3.0] | 10.9 / 58 % | — | — | — |
| **C1 50 lux, fixed exposure** | 14.0 / 0.35 | +1.2 [−1.6, +4.4] | 11.4 / 55 % | 14.8 / 0.42 | +2.1 [−1.2, +5.8] | **12.8** / 0.29 / 60 % |
| C1 50 lux, auto exposure (ISO ×8) | 14.9 / 0.33 | +2.1 [−0.3, +4.7] | 11.0 / 58 % | 12.7 / 0.54 | 0.0 [−2.6, +2.6] | 13.1 / 0.26 / 56 % |
| C1 33 lux | 16.7 / 0.24 | **+3.9 [+0.4, +7.7]** | 11.7 / 54 % | — | — | — |
| **C5 video, 500 kbps, 10 fps** | 18.6 / 0.07 | **+5.8 [+1.9, +10.3]** | 13.2 / 57 % | 16.6 / 0.26 | +3.9 [−0.5, +8.5] | **14.0** / 0.35 / 51 % |
| C5 video, 250 kbps | 18.8 / 0.14 | **+6.0 [+1.9, +10.4]** | 13.8 / 49 % | — | — | — |
| C5 video, 150 kbps | 16.9 / 0.19 | **+4.1 [+0.5, +8.0]** | 12.9 / 57 % | — | — | — |
| C5 video, frame dropping instead of averaging | 18.8 / 0.10 | **+6.0 [+2.0, +10.2]** | 13.3 / 50 % | — | — | — |
| C5 video with B-frames | 24.2 / −0.06 | **+11.4 [+6.4, +16.7]** | 13.6 / 51 % | 21.8 / 0.14 | **+9.0 [+4.2, +14.2]** | 14.7 / 0.14 / 44 % |
| **C5 on-device mode** (10 Hz traces, 13 kbps) | 14.2 / 0.32 | +1.4 [−0.8, +3.8] | 11.8 / 58 % | 13.1 / 0.56 | +0.3 [−0.7, +1.4] | **12.8** / 0.28 / 64 % |

¹ C4 640×480 on train has 79 recordings (3 extra were extracted); its baseline is paired on the same 79.

- **C4 640×480 and C5 on-device:** within ±0.4 bpm of the baseline on test.
- **C1:**
  - no measurable loss down to 67 lux;
  - at the official 50 lux the raw estimate loses 1–2 bpm (CI includes 0), and the final estimate stays within 0.4–0.7 bpm of the baseline;
  - significant loss only at 33 lux (fixed exposure).
- **C5 video stream:** compression removes most of the pulse (raw +4 to +6 bpm). The gated prior keeps the final estimate at 13–14 bpm. B-frames are clearly harmful. **On-device mode is the recommended C5 deployment.**

## Table 5 — Strata, test split, v2
Each cell: MAE / r / within 5 / within 10.

| Stratum (n) | Raw | Final |
|---|---|---|
| All (55) | 12.7 / 0.59 / 33 % / 60 % | 12.4 / 0.38 / 33 % / 64 % |
| SRMC_N (36) | 12.3 / 0.70 / 25 % / 56 % | 12.8 / 0.43 / 28 % / 64 % |
| SRMC_AB, ward patients (19) | 13.6 / 0.32 / 47 % / 68 % | 11.7 / 0.40 / 42 % / 63 % |
| HEVC ≥ 1080p (38) | 12.7 / 0.55 / 37 % / 63 % | 14.0 / 0.29 / 32 % / 61 % |
| H.264 ≥ 1080p (3) | 18.0 / 0.22 / 33 % / 33 % | 12.3 / 0.52 / 0 % / 67 % |
| H.264 848×480 (14) | 11.5 / 0.83 / 21 % / 57 % | 8.0 / 0.79 / 43 % / 71 % |
| Skin: Dark (14) | 12.3 / 0.31 / 36 % / 57 % | 9.8 / 0.59 / 29 % / 57 % |
| Skin: Medium Fair (29) | 10.1 / 0.41 / 38 % / 72 % | 9.7 / 0.33 / 34 % / 76 % |
| Skin: Fair (12) | 19.5 / 0.73 / 17 % / 33 % | 22.0 / 0.43 / 33 % / 42 % |

Notes on the strata:
- The test strata are small (3–38 recordings), so differences between them are not significant.
- **Fair skin (12):** the high MAE comes from two subjects (S_N59, S_N62), whose six task clips have a reference of 111–142 bpm. It is a high-HR effect, not a skin-tone one; the other 6 Fair clips have a final MAE of 4.9.
  - **The prior hurts these clips.** S_N59 Task 3 has raw 139 vs reference 142, but final 79: low confidence lets the prior pull it to the population mean.
  - This is the known weakness of the gated prior on high HR (docs/14 §6.8). Fair-skin raw r is 0.73.
- **Train OOF strata (238)** are in docs/14 §6.3. There, every skin tone is within 0.9 bpm of the overall final MAE.

## Table 6 — Latency and footprint (Criterion 4)
One laptop core (Intel 13th-gen mobile), measured 2 Dec 2026, docs/14 §6.6.

| Item | Value |
|---|---|
| Front end at ≤ 640×480 input (detection, landmarks at 10 Hz, ROI sampling) | **≈ 11.5 ms per frame (≈ 85 fps)** |
| Back end, per 1 s update (8 s window) | ≈ 30 ms |
| Back end, whole 30 s clip | 65–100 ms |
| Interactive app, real time (recorded video or camera) | 29.5 fps; front end 10–37 ms per frame; back end ≈ 50 ms per update |
| First HR / update rate | after 8 s, then every 1 s |
| Model | MediaPipe Face Landmarker 3.6 MB (float16); our fitted parameters: 4 numbers |
| C5 on-device uplink | ≈ 13 kbps (1/38 of the 500 kbps budget) |
| Raspberry Pi estimate (extrapolated, not measured) | Pi 4: 10 fps on ≈ 1.3 cores; Pi 5: 30 fps on ≈ 1.1 cores |

## Expected numbers on unseen recordings
These are the v2 test point estimates, for recordings like the organizer data.

| | Expected value |
|---|---|
| Final clip HR MAE | **≈ 12.4 bpm** (95 % CI 8–18) |
| Within 5 / 10 bpm | ≈ 33–40 % / ≈ 60–64 % |
| Correlation | r ≈ 0.4 (final), ≈ 0.6 (raw) |
| Bias | −4 (train) to −7 (test) bpm; high HR is underestimated |
| C4 640×480, C5 on-device | ≈ baseline |
| C1 50 lux | ≈ baseline + 0.5 bpm (final) |
| C5 video stream | ≈ 14 bpm (final) |
