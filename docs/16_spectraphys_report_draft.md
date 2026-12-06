# Heart-Rate Estimation from RGB Face Video: Verified Computational Optimisation and Negative Results (IEEE SP Cup 2027, Round 1) — DRAFT 2

> Draft. Cells marked **PENDING** have not been measured. IEEE two-column LaTeX conversion has not been done. All accuracy figures are development evidence on the 238 development recordings unless stated; the 55-recording split has been inspected repeatedly and is not independent.

## 1. Attribution and contributions
The estimator evaluated here is the team's physics-based pipeline (Team Voxel, main.pdf): MediaPipe landmarks, five skin ROIs, CHROM 0.7 / POS 0.3, per-window ridge regression of illumination and head-motion references, geometric spectral fusion, Viterbi tracking and clip-level confidence-weighted prior shrinkage. **The physiological architecture is not claimed as new here.** The contributions of this report are:
1. A shared-computational-graph re-implementation of that estimator, numerically equivalent to the original (max spectrum difference 3.7e-9 over 293 recordings x 10 variants; clip HR identical; final HR max difference 2.6e-8 bpm), with measured speed-ups on identical hardware.
2. A leakage audit and an out-of-fold re-evaluation of the shrinkage step (a calibrator and prior fitted on all training recordings made the in-sample "frozen" figure about 0.2 bpm optimistic).
3. A systematic set of physiological modifications that were tested and **did not improve** the estimator (Section 6).
4. A full Round 1 constraint evaluation with raw and calibrated accuracy reported separately (Section 7).

## 2. Data and protocol
SRMC_N (103 subjects) and SRMC_AB (99 subjects); one pulse-oximeter reading per recording, taken during the recording at no stated moment (organiser training session). No BVP waveform exists; none is used or fabricated. Patient-grouped 5-fold CV (frozen folds) on 238 development recordings; every fitted quantity (prior mean, confidence calibrator) is refitted without the held-out fold. 55 recordings form a historical test split, inspected earlier in development.

## 3. Accuracy (238 development recordings, out-of-fold)
| Estimator | MAE [95% CI] | RMSE | r | within 5 / 10 bpm |
|---|---|---|---|---|
| Constant (training-fold mean) | 12.53 | 15.93 | -0.30 | 23 / 49 % |
| Raw physics | 11.93 [10.40, 13.48] | 17.06 | 0.48 | 43 / 58 % |
| **Final (prior-shrunk)** | **9.98 [8.71, 11.28]** | 13.58 | 0.52 | 35 / 63 % |
Coverage 100 %, no prior-only fallbacks. The target MAE < 9 bpm was **not reached**. Historical test split (55 recordings, one evaluation of the frozen final estimator): MAE 11.36 [7.39, 16.29], RMSE 17.19, r 0.49, raw 12.77, mean predictor 13.46.
By heart-rate range (final vs raw MAE): <60 bpm 15.5 vs 6.1 (n=12); 60-80 7.7 vs 7.4 (64); 80-100 7.6 vs 12.3 (117); 100-120 16.4 vs 18.0 (40); >=120 30.7 vs 26.2 (5).
Subgroups (final MAE, n): skin tone Dark 10.01 (84), MediumFair 9.92 (105), Fair 10.06 (49); age 60+ 8.56 (52), <60 10.38 (186); N 9.86 (158), AB 10.22 (80); Resting 9.44 (144), exercise 10.81 (94). Only three organiser skin-tone classes; no Fitzpatrick I-VI or vitiligo validation.
Where the error is: HEVC >=1080p 61.8 % of total absolute error (final MAE 10.33, n=142); H.264 848x480 25.3 % (raw 16.25, final 10.38); H.264 >=1080p 12.9 % (8.06).

## 4. Is the pulse recoverable? (diagnostic, labels used for diagnosis only)
The reference frequency stands out from random frequencies of the same cleaned spectrum (above the 95th percentile of a permutation null) in 13.5 % of recordings (about 5 % expected by chance): 5.2 % for H.264 848x480, 23.7 % for H.264 >=1080p, 14.1 % for HEVC >=1080p; 7.5 % at 100-120 bpm and 0 % (n=5) at >=120 bpm. In most recordings the reference frequency is absent or too weak to detect with these spectra; this does not prove the absence of physiological information.

## 5. Computational optimisation and latency (Intel i7-10700, one thread, batch 1)
| Measurement | Result |
|---|---|
| Original estimator, one variant | about 126 ms |
| Shared-graph estimator, category B (traces in RAM -> final HR) | **31.6 ms median**, mean 29.5, p95 34.1, std 6.0 (300 timings, 100 recordings); 28.1 ms median on the four category A/C recordings |
| Ten estimator variants | 876 ms -> 80 ms (11x) |
| **Category A** raw video -> HR (decode + front end + estimator, pinned core, 4 recordings) | 848x480 H.264: 9.0-9.5 s (decode ~1 s, front end 8.0-8.5 s); 1080p HEVC: 27.8-28.7 s (decode 14.8-15.6 s, front end ~13 s) |
| **Category C** delay after the last frame | median 176-215 ms (worst case 218-334 ms): last-frame front end median 2.1-2.6 ms (p95 23-37 ms, max 30-66 ms), buffer flush 148-176 ms (not yet investigated how much is MediaPipe teardown), estimator 24-33 ms |
The estimator is a whole-clip method (zero-phase band-pass, whole-clip Viterbi): nothing is precomputed during capture, so it is not a fully causal streaming estimator; accumulated streaming computation is the full decode + front end (9-28 s). Only category B meets the 60 ms target.

## 6. Modifications tested without improvement (238 development recordings, nested CV, final MAE vs 9.96 baseline)
Learned: RepPhys-SSM (image network; overfitted), tiny MLP / logistic / pairwise / GBT candidate rankers (best 10.95 at 915 ms), expected-error selection (11.65 raw, 10.46 shrunk), six shrinkage corrections (none better than 9.98; confidence-threshold 10.09, evidence-gated hard 10.06). Signal processing: harmonic-aware scoring (selected "none" in all folds), conditional spectrum (raw 18.5), cross-spectral eigenmode (15.96), GEVD (52.2; as spatial filter 15.96), phase-consistent integration (30.2), coherence-conditioned fusion (12.28), forward-backward posterior (11.87), temporal aggregation strategies (best = whole-clip median), window durations 6/8/10/12/16 s (8 s best), adaptive CHROM/POS weights, power-mean fusion p=0.25/0.5/1 (geometric best), Huber / quality-dependent / protected regression (ridge best), stable skin masks and robust pixel aggregation on 36x36 crops (none better than the ordinary mean; mask overlap already 0.98). Pretrained deep models: not pursued (rules/licence question for the team; image-based inference cannot meet the category B budget; predictions not available locally).

## 7. Round 1 constraints (238 development recordings, frozen estimator, calibrator fitted on baseline training folds only; paired change vs undegraded baseline)
| Condition | Raw MAE | Final MAE | Final r | dMAE final [95% CI] | dMAE raw [95% CI] | Coverage |
|---|---|---|---|---|---|---|
| Baseline | 11.93 | 9.98 | 0.52 | - | - | 100 % |
| C1 simulated <=50 lux (brightness attenuation + Poisson-Gaussian noise; not measured lux) | 13.15 | 10.48 | 0.46 | +0.50 [-0.39, +1.46] | +1.22 [-0.27, +2.85] | 100 % |
| C4 VGA 640x480 | 13.24 | 10.62 | 0.45 | +0.64 [-0.02, +1.24] | +1.31 [+0.11, +2.51] | 100 % |
| C4 QVGA 320x240 | 14.23 | 11.06 | 0.40 | +1.08 [+0.29, +1.89] | +2.30 [+0.91, +3.73] | 100 % |
| C5 video, 500 kbps / 10 fps (median 447 kbps, max 456; exactly 10 fps; frame averaging, no B-frames) | 16.96 | 13.08 | 0.09 | +3.10 [+1.81, +4.43] | +5.03 [+2.87, +7.35] | 100 % |
| C5 on-device traces (10 Hz; 13.4 kbps payload, 16.6 kbps with TCP/IPv4 headers per sample) | 12.83 | 10.34 | 0.47 | +0.35 [-0.11, +0.87] | +0.90 [0.00, +1.83] | 100 % |
Shrinkage hides about half of the signal degradation (raw changes are about twice the final changes). The on-device mode is derived from baseline traces: it tests the 10 Hz averaging, not video compression. C2 and C6 are reported as subgroups on the undegraded recordings (Section 3).

## 8. Limitations
Accuracy target not met; development evidence only; the 9.78 (paper) vs 9.98 (this environment) out-of-fold discrepancy is unexplained (front-end output is bit-identical between repeated runs here; library versions differ from the pinned ones but no causal link was established); no calibrated illuminance; no fundamental-vs-harmonic discrimination (a strong synthetic 2nd harmonic is selected); prior shrinkage degrades extreme heart rates; label timing within the clip is unknown; categories A and C do not meet 60 ms.

## 9. Submission artifacts
Round 1 files (per-subject target_video.mp4, reference_signal.csv, processed_output.csv, Round1_*.mat) for the 55-recording split are being generated by the repository entry point `process_round1.py` (unchanged) into results/SpectraPhys_Final/Round1_Baseline/ — **PENDING**. These contain clinical videos and must not be committed or shared.
