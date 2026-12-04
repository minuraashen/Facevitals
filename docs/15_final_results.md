# 15 — Round 1 final results and ablation (one place)

Frozen pipeline **v3** (`config/round1_frozen.json`), organizer data SRMC_N + SRMC_AB, heart rate in bpm. 2 Dec 2026.

- **Train** = out-of-fold validation: 238 recordings, 161 subject groups, 5 grouped folds. The prior mean and the calibrator are refitted without the held-out fold.
- **Test** = held-out split: 55 recordings, 40 groups (36 N, 19 AB).
  - It was run three times: for **v1**, then **v2**, then **v3**. Each configuration was frozen on train before its run, and nothing was tuned on test.
  - v3 came from a train-only error analysis (Table 3b); the test split was not opened for it.
- **95 % CIs** resample subject groups, so repeated recordings of one person stay together.
- **Raw** = physics only. **Final** = the submitted `clip_hr_bpm`.
  - v3: final = c · raw + (1 − c) · 86.7, where c is the calibrated confidence (peak mass, window consistency, head motion per second).
  - v1/v2 applied the prior to every window spectrum instead. v2 and v3 share the same raw estimate.
- v2 is kept as `config/round1_v2.json`.

Regenerate:

| Table | Command | Output |
|---|---|---|
| 1, 2 | `tools/final_results.py` | `outputs/eval/final_results*.csv` |
| 3 | `tools/ablation_round1.py` | `outputs/eval/ablation_round1.csv` |
| 3b | `tools/freeze_round1.py --cv-only --cross-group --tag …`, then `tools/compare_candidates.py` | `outputs/eval/compare_v3_candidates.csv` |
| 4 | `tools/constraint_table.py --split train` / `--split test` | — |
| 5 | `tools/evaluate_frozen.py --report-test` | — |
| 6 | `tools/profile_latency.py` | — |
| 7 | `tools/deep_baselines/run_pretrained.py` (torch env + rPPG-Toolbox clone), then `tools/deep_baselines/summarize.py` | `outputs/eval/deep/deep_results.csv` |

## Table 1 — Main results: ours vs baselines

| Method | Train MAE [95 % CI] | Train r | Train within 5 / 10 | **Test MAE [95 % CI]** | Test RMSE | Test r | Test within 5 / 10 | Test bias |
|---|---|---|---|---|---|---|---|---|
| Mean predictor (train mean 86.7) | 12.5 [11.1, 14.1] | — | 23 / 49 % | 13.5 [9.1, 18.8] | 18.7 | — | 27 / 44 % | −4.1 |
| Textbook GREEN | 28.7 [25.3, 31.8] | 0.01 | 13 / 17 % | 35.5 [28.4, 42.6] | 41.1 | −0.07 | 9 / 9 % | −35.5 |
| Textbook POS | 19.0 [16.4, 21.6] | 0.23 | 32 / 44 % | 21.9 [17.3, 26.8] | 28.4 | 0.40 | 18 / 38 % | −18.8 |
| Textbook CHROM (best classical) | 16.2 [13.9, 18.5] | 0.27 | 34 / 49 % | 17.5 [12.7, 22.7] | 24.7 | 0.34 | 27 / 51 % | −11.2 |
| Ours v1, raw | 12.9 [10.9, 14.9] | 0.41 | 41 / 57 % | 13.6 [9.8, 17.7] | 19.9 | 0.50 | 36 / 60 % | −7.2 |
| Ours v1, final | 11.6 [10.1, 13.2] | 0.31 | 39 / 56 % | 12.5 [7.9, 17.9] | 18.7 | 0.36 | 40 / 62 % | −7.0 |
| Ours v2 / v3, raw | 11.7 [10.1, 13.3] | 0.51 | **43** / 59 % | 12.7 [9.1, 17.0] | 18.2 | **0.59** | 33 / 60 % | −6.0 |
| Ours v2, final | 11.3 [9.9, 12.7] | 0.39 | 39 / 58 % | 12.4 [8.0, 17.6] | 18.4 | 0.38 | 33 / 64 % | −6.9 |
| **Ours v3, final (submitted)** | **9.8** [8.5, 11.0] | **0.55** | 34 / **63 %** | **11.2** [7.3, 16.2] | **17.1** | 0.50 | **40 / 69 %** | −6.4 |

How to read the table:
- **Textbook** means one projection on the face-skin mask, band 0.7–3 Hz, no artefact regression, no fusion, and the peak of the averaged spectrum (rPPG-Toolbox style). It uses the same front end.
- **Shuffled-label chance** (97.5th percentile of within 5 bpm):
  - test: raw 25 %, v3 final 31 %;
  - train: raw 22 %, v3 final 28 %.
- **Above chance:** both estimators are above chance on train and on test. v3 final (40 %) is clearly above chance on test, where v2 final (33 %) was only borderline.
- **Bland–Altman 95 % limits (test, v3 final):** −37.7 to +24.9 bpm (v2: −40.7 to +27.0).
  - The figure for baseline, C1, C4 and C5 is `outputs/figures/bland_altman_test_final.png` (`tools/plot_bland_altman.py --split test`).
  - The negative trend at high HR (> 100 bpm) is the high-HR underestimation.

## Table 2 — Paired MAE differences (negative = first one better)

| Comparison | Train Δ MAE [95 % CI] | Test Δ MAE [95 % CI] | Verdict |
|---|---|---|---|
| v3 final − mean predictor | −2.8 [−4.0, −1.5] | −2.2 [−5.0, +0.4] | Significant on train; on test better, **not significant** |
| v3 final − textbook CHROM | −6.5 [−8.3, −4.6] | −6.3 [−9.3, −3.3] | **Significantly better** |
| v2/v3 raw − textbook CHROM | −4.5 [−6.2, −2.8] | −4.8 [−7.9, −1.7] | **Significantly better** |
| v3 final − v2 final | −1.5 [−2.4, −0.7] | −1.2 [−3.3, +1.0] | Significant on train; same direction on test |
| v3 final − v3 raw | −1.9 [−3.0, −0.9] | −1.5 [−3.9, +0.7] | The final estimate now improves on raw |
| v2 raw − v1 raw | −1.2 [−2.4, −0.1] | −0.9 [−2.8, +0.8] | Better (significant on train) |
| v2 final − v1 final | −0.3 [−1.1, +0.5] | −0.1 [−1.1, +0.9] | Equal within noise |
| v3 final − best pretrained deep model (FactorizePhys, UBFC; Table 7) | −2.7 [−4.4, −1.1] | −2.0 [−5.9, +1.6] | Significant on train; on test better, not significant |

**Summary:**
- On held-out recordings v3 confirms the train result: final MAE 12.4 → 11.2, r 0.38 → 0.50, within 5 33 → 40 %, within 10 64 → 69 %.
- With v3 the final estimate is better than raw. Under v2 it gained MAE but lost correlation (0.59 → 0.38).
- Ours beats every textbook method by about 5–6 bpm, and every pretrained deep model (Table 7).
- Against always answering the population mean: significantly better on train (−2.8), better but not significant on the 55 test recordings (−2.2, CI up to +0.4).

## Table 3 — Ablation: remove one component from v3 (train out-of-fold, 238 recordings)
Each row changes one thing and re-runs the full validation. The Δ columns are the MAE change vs v3 (positive = worse). **Bold** = the 95 % CI excludes 0.

| Variant (one change vs v3) | Raw MAE / r / within 5 | Δ raw [95 % CI] | Final MAE / r / within 10 | Δ final [95 % CI] |
|---|---|---|---|---|
| **v3 frozen (reference)** | **11.68 / 0.51 / 43 %** | — | **9.78 / 0.55 / 63 %** | — |
| No artefact regression | 18.28 / 0.25 / 34 % | **+6.59 [+4.42, +8.66]** | 12.46 / 0.32 / 50 % | **+2.69 [+1.49, +3.81]** |
| POS only (no CHROM) | 14.86 / 0.36 / 37 % | **+3.18 [+1.84, +4.50]** | 11.23 / 0.41 / 57 % | **+1.45 [+0.63, +2.30]** |
| Skin floor 0.4 instead of 0.7 | 13.21 / 0.40 / 35 % | **+1.52 [+0.43, +2.73]** | 10.66 / 0.45 / 59 % | **+0.88 [+0.21, +1.58]** |
| v1 back end and prior (mean fusion, mean over windows, window prior γ_max 1, 1-feature confidence) | 12.86 / 0.41 / 41 % | **+1.18 [+0.07, +2.39]** | 11.63 / 0.31 / 56 % | **+1.86 [+0.91, +2.88]** |
| Band 0.65–3.0 Hz instead of 0.5–3.3 | 12.73 / 0.43 / 40 % | +1.04 [−0.10, +2.19] | 10.38 / 0.46 / 60 % | +0.61 [−0.07, +1.36] |
| Full-skin ROI only (no forehead or cheeks) | 12.45 / 0.46 / 42 % | **+0.77 [+0.07, +1.56]** | 10.08 / 0.50 / 63 % | +0.30 [−0.18, +0.83] |
| CHROM only (no POS) | 12.45 / 0.40 / 38 % | +0.76 [−0.33, +1.93] | 10.39 / 0.45 / 62 % | +0.61 [−0.07, +1.32] |
| Mean spectrum over windows instead of track median | 12.39 / 0.40 / 42 % | +0.71 [−0.35, +1.90] | 10.36 / 0.45 / 63 % | **+0.59 [+0.01, +1.23]** |
| Weighted-mean instead of geometric fusion | 12.16 / 0.47 / 41 % | +0.48 [−0.15, +1.17] | 9.98 / 0.52 / 62 % | +0.20 [−0.09, +0.53] |
| 10 s windows instead of 8 s | 12.04 / 0.47 / 43 % | +0.35 [−0.38, +1.16] | 10.16 / 0.52 / 63 % | +0.38 [−0.14, +0.99] |
| OLS instead of ridge 0.05 | 11.79 / 0.49 / 43 % | +0.11 [−0.80, +1.00] | 9.90 / 0.52 / 63 % | +0.12 [−0.44, +0.72] |
| Codec frame-type pattern regressed | 11.63 / 0.51 / 42 % | −0.06 [−0.14, 0.00] | 9.78 / 0.56 / 63 % | 0.00 [−0.05, +0.05] |
| **v2 prior and confidence** (window prior γ_max 0.75, 1 feature) | (unchanged) | — | 11.31 / 0.39 / 58 % | **+1.53 [+0.74, +2.39]** |
| Prior on every window (γ_max 0.75) instead of clip-level shrinkage | (unchanged) | — | 11.13 / 0.39 / 60 % | **+1.35 [+0.54, +2.22]** |
| Confidence from peak mass only (no window consistency, no motion) | (unchanged) | — | 10.27 / 0.52 / 60 % | **+0.49 [+0.14, +0.90]** |
| Shrinkage weight c^0.5 instead of c | (unchanged) | — | 10.13 / 0.54 / 62 % | +0.35 [−0.10, +0.81] (within 5: 39 vs 34 %) |
| No prior (final = raw) | = raw column | — | 11.68 / 0.51 / 59 % | +1.91 [+0.86, +3.00] |

What the ablation shows:
- **Artefact regression is the core of the method.** Without it raw MAE rises by 6.6 bpm and r halves (0.51 → 0.25); the final estimate loses 2.7 bpm.
- **CHROM carries the signal.** POS alone is clearly worse; the 0.7/0.3 blend is at least as good as CHROM alone.
- **A strong full-skin weight (floor 0.7) and the extra forehead and cheek ROIs** each help the raw estimate significantly.
- **The v3 final estimate shows what the front end contributes.** Under v2 the window prior absorbed every front-end change (no final CI excluded 0). With clip-level shrinkage a better raw estimate carries through, so regression, CHROM, the skin floor and the track median are now significant on the final estimate too.
- **Both v3 changes count:** the clip-level prior is worth 1.35 bpm, the 3-feature confidence 0.49 bpm (both significant).
- **Kept although neutral here, because of other evidence:**
  - Ridge instead of OLS: chosen on the SRMC_N sweep (13.95 → 13.43). On N + AB it is neutral, and it guards against over-regression when references are added.
  - Codec-pattern regression is off: neutral on the baseline, but on the C5 encodes it was worse (C5 with B-frames: off is 2.6 [0.1, 5.7] bpm better, docs/14 §6.2).
  - Shrinkage weight c rather than c^0.5: c^0.5 keeps more within 5 bpm (39 vs 34 %), but has higher MAE; the c^0.5 variant that went through the constraint check was clearly worse under C5 (Table 3b).

The v2 ablation (reference v2, final 11.31) is kept in `outputs/eval/v2_ablation/`; its raw columns are identical to the ones above.

### Table 3b — How v3 was chosen (train only, out-of-fold, 238 recordings)
**Error analysis on train:**
- The final estimate compressed toward the middle: slope of estimate vs reference 0.55 raw, 0.28 final (v2).
- Below 70 bpm the raw MAE was 5.6–6.1 but the final 16.9. The loss came entirely from the prior.
- The window prior bent the Viterbi track toward 87 bpm, even in clips whose raw estimate was right.
- Above 100 bpm (38 clips) the reference was not among the top 3 spectral peaks in 66 % of clips. This is a data limit, worst in the exercise Tasks 1 and 3; no prior placement fixes it.

**The fixes:**
- **Fix 1:** apply the prior once, at clip level, as a shrinkage weighted by the confidence.
- **Fix 2:** give the confidence two more features: window consistency (agreement of the per-window peaks) and head motion per second (independent of resolution and frame rate).

**The selection rule, written down before the results:**
1. A candidate must be no worse than v2 on the cross-group check: prior and calibrator fitted on N and applied to AB, and vice versa.
2. Among those, the lowest OOF MAE wins.
3. The winner must then pass the constraint check on the train subset.

| Candidate | Final MAE | Δ vs v2 [95 % CI] | r | Within 5 / 10 | MAE PR < 70 / 70–100 / > 100 | Cross-group N→AB / AB→N |
|---|---|---|---|---|---|---|
| v2 (window prior, 1 feature) | 11.31 | — | 0.39 | 39 / 58 % | 16.9 / 8.3 / 21.0 | 11.2 / 11.5 |
| v2 + 3-feature confidence (fix 2 alone) | 11.13 | −0.18 [−0.47, +0.05] | 0.39 | 42 / 60 % | 16.9 / 8.1 / 21.0 | 11.4 / 11.2 |
| Clip shrinkage, 1 feature (fix 1 alone) | 10.27 | **−1.04 [−1.89, −0.24]** | 0.52 | 34 / 60 % | 13.6 / 7.7 / 19.8 | 10.4 / 10.7 |
| Clip shrinkage c^0.5, keep raw if c ≥ 0.6, 3 features | 10.31 | **−1.00 [−1.96, −0.09]** | 0.54 | 40 / 62 % | 7.6 / 8.8 / 19.3 | 10.0 / 10.7 |
| Clip shrinkage c^0.5, 3 features | 10.13 | **−1.18 [−2.15, −0.28]** | 0.54 | 39 / 62 % | 8.6 / 8.4 / 19.1 | 9.7 / 10.6 |
| **Clip shrinkage c, 3 features (v3)** | **9.78** | **−1.53 [−2.39, −0.74]** | **0.55** | 34 / **63 %** | 12.1 / 7.2 / 19.7 | **9.8 / 10.3** |

(8 candidates were run; the table shows the informative ones, the rest are in `outputs/eval/compare_v3_candidates.csv`.)

- **Cross-group check:** all three calibrator weights keep their sign whichever group they are fitted on: peak mass +, window consistency +, motion −. The earlier richer-confidence attempt (see "Explored earlier") failed this check.
- **Constraint check** (train subset, mean final MAE over baseline + official C1/C4/C5 + on-device):
  - v2 11.9, v3 11.1, and the c^0.5 / keep-0.6 variant 12.3.
  - That variant was clearly worse under C5 with B-frames (19.2 vs v2 13.6) and was rejected.
- **Not fixed by v3:** high HR (> 100 bpm). Its error is unchanged at about 20 bpm (train) and 31 bpm (test), because the pulse there is mostly not visible.

**Explored earlier and rejected** (other protocols, so not directly comparable with Table 3; raw estimator unless stated):

| Idea | Protocol | Result | Source |
|---|---|---|---|
| More regressors (motion derivatives, CHROM background) | SRMC_N train, 158 | MAE 18–20, r ≤ 0.13 (over-regression) | docs/14 §6.2 |
| In-phase coherence fusion (Architecture C) | SRMC_N train | 17.19 vs 13.43 | docs/14 §6.2 |
| Label-free spectral whitening | SRMC_N train | 18.3–34.0 | docs/14 §6.2 |
| 2nd-harmonic support (additive or multiplicative) | N + AB OOF | 15.9–38.2 | docs/14 §6.2 |
| Longer windows 12 / 16 / 20 s | N + AB OOF | 13.3 / 14.2 / 14.5 | docs/14 §6.2 |
| Richer confidence model (several quality features, incl. resolution-dependent motion) | N + AB OOF, cross-group checks | unstable signs; trained on N, worse on AB | not adopted (v3 uses 3 stable features) |
| Noise-floor equalisation of the spectrum (against the 60–90 bpm hump) | N + AB OOF | raw 14.9–35.4 | v3 analysis |
| Re-ranking the top spectral peaks; quality-weighted track median; wider prior | N + AB OOF, final | no gain over v2 | v3 analysis |

## Table 4 — Constraints (paired with the baseline on the same recordings, v3)
- **Δ raw** = raw MAE change vs the baseline, with 95 % CI. Raw is the same in v2 and v3. **Bold** = official Round 1 setting.
- **Δ v3 − v2** = final MAE change from v2 to v3 on the same test recordings (group bootstrap).
- **C1 lux levels are physical:** the reference is the organizers' Bright light, ≈ 2000 lux. The earlier "50 lux" runs were really 333 lux and are listed as such.
- On train the calibrator was fitted on all train recordings, so the train final columns are slightly optimistic, as for v2.

| Condition | Train subset (76) raw MAE / r | Train Δ raw [95 % CI] | Train final MAE / within 10 | **Test (55) raw MAE / r** | Test Δ raw [95 % CI] | **Test final MAE / r / within 10** | Test Δ v3 − v2 final |
|---|---|---|---|---|---|---|---|
| Baseline (original video) | 12.8 / 0.47 | — | 9.6 / 62 % | 12.7 / 0.59 | — | **11.2** / 0.50 / 69 % | −1.2 [−3.3, +1.0] |
| **C4 640×480** | 14.0 / 0.37 | +1.6 [−0.7, +4.0] | 10.8 / 61 % ¹ | 13.1 / 0.57 | +0.4 [−0.7, +1.4] | **11.7** / 0.51 / 60 % | −0.7 [−2.0, +0.7] |
| C4 320×240 (stress) | 16.6 / 0.22 | **+3.8 [+1.3, +6.6]** | 12.1 / 53 % | 14.3 / 0.45 | +1.6 [−1.4, +4.9] | 12.2 / 0.45 / 55 % | −1.1 [−2.6, +0.2] |
| C1 333 lux, fixed exposure | 12.2 / 0.52 | −0.5 [−2.1, +1.0] | 10.0 / 61 % | 14.2 / 0.42 | +1.5 [−1.6, +4.8] | 12.7 / 0.30 / 58 % | +0.4 [−1.1, +2.2] |
| C1 333 lux, auto exposure | 12.3 / 0.50 | −0.4 [−2.2, +1.2] | 9.3 / 66 % | 11.1 / 0.70 | −1.6 [−3.9, +0.1] | 10.3 / 0.62 / 65 % | −1.0 [−2.8, +0.6] |
| C1 167 lux | 12.5 / 0.48 | −0.2 [−2.5, +2.2] | 10.2 / 66 % | — | — | — | — |
| C1 67 lux | 13.0 / 0.38 | +0.2 [−2.4, +3.0] | 10.4 / 64 % | — | — | — | — |
| **C1 50 lux, fixed exposure** | 14.0 / 0.35 | +1.2 [−1.6, +4.4] | 10.9 / 61 % | 14.8 / 0.42 | +2.1 [−1.2, +5.8] | **12.9** / 0.32 / 60 % | +0.1 [−2.8, +3.5] |
| C1 50 lux, auto exposure (ISO ×8) | 14.9 / 0.33 | +2.1 [−0.3, +4.7] | 11.5 / 55 % | 12.7 / 0.54 | 0.0 [−2.6, +2.6] | 12.0 / 0.42 / 58 % | −1.1 [−3.4, +1.2] |
| C1 33 lux | 16.7 / 0.24 | **+3.9 [+0.4, +7.7]** | 11.6 / 62 % | — | — | — | — |
| **C5 video, 500 kbps, 10 fps** | 18.6 / 0.07 | **+5.8 [+1.9, +10.3]** | 13.4 / 49 % | 16.6 / 0.26 | +3.9 [−0.5, +8.5] | **14.1** / 0.19 / 56 % | +0.1 [−1.8, +2.1] |
| C5 video, 250 kbps | 18.8 / 0.14 | **+6.0 [+1.9, +10.4]** | 13.5 / 47 % | — | — | — | — |
| C5 video, 150 kbps | 16.9 / 0.19 | **+4.1 [+0.5, +8.0]** | 12.2 / 54 % | — | — | — | — |
| C5 video, frame dropping instead of averaging | 18.8 / 0.10 | **+6.0 [+2.0, +10.2]** | 13.3 / 50 % | — | — | — | — |
| C5 video with B-frames | 24.2 / −0.06 | **+11.4 [+6.4, +16.7]** | 16.0 / 46 % | 21.8 / 0.14 | **+9.0 [+4.2, +14.2]** | 16.7 / 0.07 / 42 % | +2.0 [−0.7, +5.0] |
| **C5 on-device mode** (10 Hz traces, 13 kbps) | 14.2 / 0.32 | +1.4 [−0.8, +3.8] | 10.6 / 61 % | 13.1 / 0.56 | +0.3 [−0.7, +1.4] | **11.5** / 0.49 / 64 % | −1.4 [−4.1, +0.9] |

¹ C4 640×480 on train has 79 recordings (3 extra were extracted); its baseline is paired on the same 79.

- **v3 vs v2 under constraints (test):**
  - better or equal in every official setting except the C5 video stream, which is unchanged (+0.1);
  - only the B-frame stress case is worse (+2.0, CI includes 0);
  - the final r improves in most conditions (e.g. on-device 0.28 → 0.49), except C1 333 lux fixed (0.39 → 0.30) and the C5 video stream (0.35 → 0.19; with B-frames 0.14 → 0.07).
- **C4 640×480 and C5 on-device:** within +0.5 bpm of the baseline on test.
- **C1:**
  - no measurable raw loss down to 67 lux;
  - at the official 50 lux the raw estimate loses 1–2 bpm (CI includes 0), and the final 1.6 bpm on test (CI includes 0);
  - significant raw loss only at 33 lux (fixed exposure).
- **C5 video stream:**
  - compression removes most of the pulse (raw +4 to +6 bpm);
  - v3 follows the raw estimate more than v2 did, so its final loses about 3 bpm vs the baseline (v2: about 1.6), but it ends at the same MAE (14.1 vs 14.0);
  - B-frames are clearly harmful;
  - **On-device mode is the recommended C5 deployment.**

## Table 5 — Strata, test split, v3
Each cell: MAE / r / within 5 / within 10. Raw is the same as for v2.

| Stratum (n) | Raw | Final (v3) | Final (v2) MAE |
|---|---|---|---|
| All (55) | 12.7 / 0.59 / 33 % / 60 % | 11.2 / 0.50 / 40 % / 69 % | 12.4 |
| SRMC_N (36) | 12.3 / 0.70 / 25 % / 56 % | 10.6 / 0.60 / 39 % / 75 % | 12.8 |
| SRMC_AB, ward patients (19) | 13.6 / 0.32 / 47 % / 68 % | 12.4 / 0.34 / 42 % / 58 % | 11.7 |
| HEVC ≥ 1080p (38) | 12.7 / 0.55 / 37 % / 63 % | 12.9 / 0.42 / 37 % / 66 % | 14.0 |
| H.264 ≥ 1080p (3) | 18.0 / 0.22 / 33 % / 33 % | 16.0 / 0.13 / 0 % / 33 % | 12.3 |
| H.264 848×480 (14) | 11.5 / 0.83 / 21 % / 57 % | 5.6 / 0.88 / 57 % / 86 % | 8.0 |
| Skin: Dark (14) | 12.3 / 0.31 / 36 % / 57 % | 8.1 / 0.47 / 43 % / 71 % | 9.8 |
| Skin: Medium Fair (29) | 10.1 / 0.41 / 38 % / 72 % | 9.5 / 0.37 / 41 % / 69 % | 9.7 |
| Skin: Fair (12) | 19.5 / 0.73 / 17 % / 33 % | 19.1 / 0.61 / 33 % / 67 % | 22.0 |

HR bands (test, final MAE v2 → v3; raw in brackets):
- PR < 70 (4 clips): 15.2 → 12.5 (4.9);
- PR 70–100 (40 clips): 6.9 → 5.7 (9.5);
- PR > 100 (11 clips): 31.4 → 31.0 (27.3).

The bands are the same pattern as on train: v3 removes most of the low-HR penalty, and high HR remains the main error.

Notes on the strata:
- The test strata are small (3–40 recordings), so differences between them are not significant. SRMC_AB is slightly worse with v3 (11.7 → 12.4, 19 clips); on train AB improved (11.6 → 9.7, 80 clips).
- **Fair skin (12):** the high MAE comes from two subjects (S_N59, S_N62), whose six task clips have a reference of 111–142 bpm. It is a high-HR effect, not a skin-tone one.
  - Those six clips: final MAE 32.7 (v2 39.2). The other 6 Fair clips: 5.6.
  - S_N59 Task 3 shows the remaining limit: raw 139 vs reference 142, but low confidence (0.21) pulls the final to 98 (v2: 79).
- **Train OOF strata (238)** are in docs/14 §6.3. There, every skin tone is within 0.3 bpm of the overall final MAE (9.6–10.0).

## Table 6 — Latency and footprint (Criterion 4)
One laptop core (Intel 13th-gen mobile), measured 2 Dec 2026, docs/14 §6.6.

| Item | Value |
|---|---|
| Front end at ≤ 640×480 input (detection, landmarks at 10 Hz, ROI sampling) | **≈ 11.5 ms per frame (≈ 85 fps)** |
| Back end, per 1 s update (8 s window) | ≈ 30 ms |
| Back end, whole 30 s clip | 65–100 ms |
| Interactive app, real time (recorded video or camera) | 29.5 fps; front end 10–37 ms per frame; back end ≈ 50 ms per update |
| First HR / update rate | after 8 s, then every 1 s |
| Model | MediaPipe Face Landmarker 3.6 MB (float16); our fitted parameters: 5 numbers (calibrator: 3 weights + intercept; population mean μ) |
| C5 on-device uplink | ≈ 13 kbps (1/38 of the 500 kbps budget) |
| Raspberry Pi estimate (extrapolated, not measured) | Pi 4: 10 fps on ≈ 1.3 cores; Pi 5: 30 fps on ≈ 1.1 cores |

v3 changes only the final shrinkage step, a few arithmetic operations per clip, so the latency is the same as v2.

## Table 7 — Pretrained deep models, zero-shot (same recordings)
Seven published deep rPPG models from rPPG-Toolbox [ubicomplab/rPPG-Toolbox], with the released checkpoints trained on **PURE** and on **UBFC-rPPG**. They were used unchanged: nothing was trained, fine-tuned or tuned on the organizer data. The protocol was fixed before the run (`tools/deep_baselines/run_pretrained.py`, 4 Dec 2026).

**Protocol:**
- **Input:** our own front end's tracked face box (the same face detection as ours and the textbook rows), made square and enlarged 1.5×, with frames resampled to 30 fps.
  - The toolbox default instead takes a Haar box from the first frame only. Our clips include exercise and head motion, so the tracked box gives the models their best chance.
- **Model settings:** each model's own toolbox inference configuration (input size, normalisation, chunk length).
- **HR:** the toolbox post-processing, a periodogram peak over the whole clip in 0.6–3.3 Hz.
- **Recordings:** 237 train and 55 test.
  - One train clip, S_N41_Resting, has about 2.5 s of usable face, which is shorter than one model chunk (4–6 s), so the models give no output for it.
  - All rows below, ours included, use the same 292 recordings.
- **Hardware:** NVIDIA RTX 4050 Laptop GPU, about 1 h for all 292 recordings × 14 models.

| Model (checkpoint) | Params | Train MAE [95 % CI] | Train r | **Test MAE [95 % CI]** | Test r | Test within 5 / 10 | Test bias | Test Δ vs v3 final [95 % CI] |
|---|---|---|---|---|---|---|---|---|
| Mean predictor | — | 12.5 [11.1, 14.0] | — | 13.5 [9.1, 18.8] | — | 27 / 44 % | −4.1 | +2.2 [−0.4, +5.0] |
| Textbook CHROM | — | 16.3 [14.0, 18.6] | 0.27 | 17.5 [12.7, 22.7] | 0.34 | 27 / 51 % | −11.2 | **+6.3** [+3.3, +9.3] |
| DeepPhys (PURE) | 2.2 M | 27.9 [24.7, 31.0] | 0.02 | 34.5 [26.7, 42.5] | −0.11 | 7 / 15 % | −33.6 | **+23.2** [+17.5, +28.8] |
| DeepPhys (UBFC) | 2.2 M | 26.8 [23.4, 30.1] | −0.04 | 29.4 [22.1, 37.0] | −0.02 | 22 / 27 % | −28.0 | **+18.2** [+11.8, +24.4] |
| TS-CAN (PURE) | 2.2 M | 26.4 [23.5, 29.3] | −0.09 | 27.0 [21.1, 32.6] | 0.06 | 15 / 18 % | −22.4 | **+15.7** [+10.9, +20.2] |
| TS-CAN (UBFC) | 2.2 M | 24.3 [21.0, 27.5] | −0.09 | 26.5 [19.5, 33.9] | 0.07 | 20 / 24 % | −25.0 | **+15.3** [+10.0, +20.6] |
| EfficientPhys (PURE) | 2.2 M | 25.1 [21.7, 28.5] | −0.09 | 26.4 [18.7, 34.8] | 0.08 | 20 / 25 % | −24.4 | **+15.2** [+9.5, +20.4] |
| EfficientPhys (UBFC) | 2.2 M | 22.8 [20.2, 25.3] | 0.03 | 27.2 [20.2, 34.9] | −0.03 | 16 / 29 % | −23.0 | **+16.0** [+11.0, +21.3] |
| PhysNet (PURE) | 0.8 M | 21.6 [19.2, 24.0] | 0.06 | 25.1 [19.4, 30.9] | −0.05 | 16 / 24 % | −18.5 | **+13.8** [+9.9, +17.8] |
| PhysNet (UBFC) | 0.8 M | 18.6 [16.6, 20.6] | 0.07 | 20.5 [14.3, 27.1] | −0.17 | 27 / 42 % | +0.6 | **+9.2** [+4.4, +14.1] |
| PhysFormer (PURE) | 7.4 M | 26.9 [24.0, 30.0] | −0.06 | 30.8 [24.0, 37.8] | −0.09 | 16 / 25 % | −5.1 | **+19.6** [+12.0, +26.7] |
| PhysFormer (UBFC) | 7.4 M | 16.4 [14.8, 18.1] | 0.09 | 15.2 [11.6, 19.4] | 0.22 | 25 / 45 % | −1.5 | **+4.0** [+0.4, +7.8] |
| RhythmFormer (PURE) | 3.3 M | 23.7 [20.7, 26.5] | 0.10 | 27.1 [21.3, 33.2] | −0.08 | 15 / 20 % | −17.5 | **+15.8** [+10.9, +20.5] |
| RhythmFormer (UBFC) | 3.3 M | 17.9 [15.6, 20.3] | 0.15 | 17.5 [13.4, 22.1] | 0.36 | 18 / 36 % | +3.7 | **+6.3** [+0.4, +12.4] |
| FactorizePhys (PURE) | 0.05 M | 13.5 [11.6, 15.5] | 0.30 | 13.1 [9.7, 17.3] | 0.47 | 38 / 56 % | −2.4 | +1.9 [−2.0, +6.2] |
| FactorizePhys (UBFC) — best deep | 0.05 M | 12.5 [10.9, 14.0] | 0.43 | 13.3 [9.8, 17.6] | 0.44 | **42** / 56 % | −3.3 | +2.0 [−1.6, +5.9] |
| Ours v3, raw | — | 11.7 [10.1, 13.4] | 0.50 | 12.7 [9.1, 17.0] | **0.59** | 33 / 60 % | −6.0 | +1.5 [−0.7, +3.9] |
| **Ours v3, final** | 5 numbers | **9.8** [8.6, 11.0] | **0.55** | **11.2** [7.3, 16.2] | 0.50 | 40 / **69 %** | −6.4 | 0 |

The train columns use the 237 recordings and v3's out-of-fold values. The paired Δ (positive = deep model worse) resamples subject groups; **bold** = the CI excludes 0. On train, every deep model is significantly worse than v3 final (smallest gap: FactorizePhys UBFC, +2.7 [+1.1, +4.4]).

**Findings:**
- **No pretrained model beats ours.** Twelve of 14 are significantly worse than v3 final on test, and 11 of 14 are no better than the textbook CHROM baseline. The best, FactorizePhys, is on par with ours on test (+1.9 / +2.0, CIs include 0) but significantly worse on train, and it is no better than the mean predictor.
- **Most models lock onto low frequencies.** DeepPhys, TS-CAN and EfficientPhys put 14–31 % of their estimates below 50 bpm (reference: 0.7 %), which gives biases of −17 to −34 bpm. The likely cause is head and body motion, plus the ward lighting and phone compression, none of which appear in PURE or UBFC-rPPG.
- **Training data matters more than architecture.** The UBFC checkpoints beat the PURE ones for all 7 models on train and 5 of 7 on test (PhysFormer: 30.8 → 15.2 on test). UBFC-rPPG has more natural lighting and pulse-rate variation.
- **Small and constrained wins.** FactorizePhys (52 k parameters, a matrix-factorisation attention) generalises best. This agrees with our design choice: on 100 subjects with spot labels, a strong physics prior beats a large learned model.
- **Criterion 4:** the deep models need 0.05–7.4 M parameters and a GPU (0.1–0.4 s per 30 s clip on an RTX 4050, after cropping). Ours fits 5 numbers and runs on one CPU core in real time.

**Caveats:**
- **Zero-shot by design.** Fine-tuning on the organizer data is not possible within the rules: there is no PPG waveform, only one spot reading per clip.
- **Whole chunks only.** The models see whole chunks only: the last 0–6 s of each clip are dropped, as in the toolbox.

## Expected numbers on unseen recordings
These are the v3 test point estimates, for recordings like the organizer data. The test split has now been seen three times, so treat them as slightly optimistic. The train OOF value (9.8) and the test value (11.2) bracket the expectation.

| | Expected value |
|---|---|
| Final clip HR MAE | **≈ 11–12 bpm** (test 11.2, 95 % CI 7–16) |
| Within 5 / 10 bpm | ≈ 35–40 % / ≈ 63–69 % |
| Correlation | r ≈ 0.5 (final), ≈ 0.6 (raw) |
| Bias | −3 (train) to −6 (test) bpm; high HR is underestimated |
| C4 640×480, C5 on-device | ≈ baseline (+0.5 / +0.2 bpm final on test) |
| C1 50 lux | ≈ baseline + 1–2 bpm (final) |
| C5 video stream | ≈ 14 bpm (final) |
