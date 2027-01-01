# HR results so far (TEMPORARY)

Made 2026-12-30 with `python -m facevitals.benchmarks.hr_table`. To be replaced by final results after the larger MCD-rPPG download.

All methods here are fixed formulas with **no model training**, except the small MLP and the larger patch network (own tables, marked). MAE and RMSE are in bpm (lower is better). r is Pearson correlation. "Within" is the share of results at most 5 or 10 bpm from the reference.

## Patch network (step 7b, D113 to D115): best method so far, in the app

A trained network (76,911 numbers) that looks at 6 x 6 face patches, in place of CHROM, POS and their fixed mix ([diagram](architecture/hr-patch-network.svg)). Rebuilt from the description in [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>); its code is not public. F1+ v1.0 is shown without its checker.

**Step 2, the one-time test on new people (2027-01-02, D114): passed.** Trained on 245 people, then tested once on 50 people used for nothing before, and on UBFC. F1+ v1.0 without its checker.

| Test | Number (people) | Average error, F1+ v1.0 (bpm) | Average error, network (bpm) | Wrong by more than 10 bpm, F1+ | Wrong by more than 10 bpm, network |
|---|---|---|---|---|---|
| 30 s pieces, all | 550 (50) | 2.47 | **0.56** | 6.7 % | 0.2 % |
| below 90 bpm | 374 (46) | 1.35 | **0.47** | 2.1 % | 0.0 % |
| 90 bpm or more | 176 (31) | 4.87 | **0.76** | 16.5 % | 0.6 % |
| 105 bpm or more | 26 (6) | 13.71 | **0.47** | 46.2 % | 0.0 % |
| Pieces played 1.5 times as fast | 242 (49) | 14.70 | **0.63** | 24.4 % | 0.4 % |
| Full videos (about 3 min) | 100 (50) | 1.41 | **0.37** | 4.0 % | 0.0 % |
| UBFC, full videos | 19 | 1.97 | 2.03 | 0.0 % | 0.0 % |

**All metrics of the same test.** MAE is the average error.

| Test | Method | Number | MAE (bpm) | RMSE (bpm) | Pearson r | Within 5 bpm | Within 10 bpm |
|---|---|---|---|---|---|---|---|
| 30 s pieces, all results | **Patch network** | 550 | **0.56** | **1.83** | **0.990** | **99.5 %** | **99.8 %** |
|  | F1+ v1.0 | 550 | 2.47 | 6.23 | 0.884 | 88.5 % | 93.3 % |
| 30 s pieces, only the results each method shows | **Patch network** | 543 | **0.47** | **0.73** | **0.998** | **99.8 %** | **100.0 %** |
|  | F1+ v1.0 with its checker | 483 | 1.05 | 2.30 | 0.983 | 97.3 % | 99.2 % |
| Full videos (about 3 min) | **Patch network** | 100 | **0.37** | **0.53** | **0.999** | **100.0 %** | **100.0 %** |
|  | F1+ v1.0 | 100 | 1.41 | 3.17 | 0.973 | 92.0 % | 96.0 % |
| UBFC, full videos | **Patch network** | 19 | **2.03** | **3.15** | **0.993** | **89.5 %** | **100.0 %** |
|  | F1+ v1.0 | 19 | 1.97 | 3.10 | 0.992 | 89.5 % | 100.0 % |

The same 550 pieces when each method may say "not sure":

| Method with its own check | Not shown | Wrong by more than 10 bpm among the shown | Average error of the shown (bpm) | Good results not shown |
|---|---|---|---|---|
| F1+ v1.0 with its checker | 12.2 % | 0.8 % | 1.05 | 3.5 % |
| **Patch network** | **1.3 %** | **0.0 %** | **0.47** | **0.9 %** |

- The gain over all pieces is 1.91 bpm (95 % interval by person 1.07 to 2.95). Three trainings give 0.56, 0.59, 0.55 bpm, so it is not luck.
- On UBFC it is as good as F1+, not better. The two agree within 0.6 bpm on average there, so the remaining 2 bpm probably come from the dataset's own answer.
- Recordings without a pulse (made on the computer) still get a number in 0.5 % of the cases (destroyed beat) and 0.0 % (camera noise only).
- **Weakness: light that gets brighter and darker in a rhythm.** With such light simulated on 110 of the pieces (0.2, 0.5, 1 % change), 6.4, 17.3 and 16.4 % get a shown number that is wrong by more than 10 bpm; F1+ with its checker stays at 0.9 %. At 0.1 % nothing changes. The network never saw such light in training.
- **Slow cameras are refused:** below 20 pictures per second, lost pictures can turn lamp flicker into a false pulse (pilot people: 8.9 % shown and badly wrong at 15 per second, at most 1.0 % at 20 or more).
- Face missing for 1, 2, 3 or 5 s: average error 0.59, 0.71, 0.80, 1.13 instead of 0.56.
- A still picture of a person (simulated, 8 people) gets no number, also with small hand movement; in light that changes in a rhythm it got one in 6 of 8.
- The app gives the same results as this test: 550 recordings of 30 s, average error 0.56, 99.1 % within 0.5 bpm of the test.
- Not tested yet: a real webcam session, other webcams, strong movement, poor light. Only 6 of the 50 people have pieces at 105 bpm or more.

**Step 1: the 150 training people, each scored by networks that never saw them** (five groups, mean of 3 runs). One dataset and one camera.

| Test | Number (people) | Average error, F1+ v1.0 (bpm) | Average error, network (bpm) | Wrong by more than 10 bpm, F1+ | Wrong by more than 10 bpm, network |
|---|---|---|---|---|---|
| 30 s pieces, all | 1659 (150) | 4.03 | **0.81** | 10.4 % | 1.0 % |
| below 90 bpm | 1093 (130) | 2.48 | **0.81** | 5.2 % | 1.1 % |
| 90 bpm or more | 566 (96) | 7.03 | **0.81** | 20.5 % | 1.0 % |
| 105 bpm or more | 108 (23) | 16.06 | **1.69** | 43.5 % | 3.1 % |
| Pieces played 1.5 times as fast | 744 (146) | 19.13 | **0.82** | 29.8 % | 0.4 % |
| Full videos (about 3 min) | 300 (150) | 2.17 | **0.54** | 5.3 % | 0.7 % |

- The gain over all pieces is 3.23 bpm (95 % interval by person 2.31 to 4.23).
- Of the readings F1+ has right, the network loses at most 2.5 % in any heart-rate range (limit 5 %).
- Trained on other people's finger pulse, its error is 14.1 bpm, so it does not just guess the usual heart rate.
- Trained on only half of the people: 0.94 instead of 0.81; at 105 bpm or more 3.11 instead of 1.69. More people help.

## New people: 50 validation people of MCD-rPPG (2027-01-01, D106)

None of these people were used to design the methods. This is the fairest comparison so far.

| Method, 30 s pieces (539) | MAE (bpm) | RMSE | r | Within 5 bpm | Within 10 bpm | Wrong by more than 10 bpm |
|---|---|---|---|---|---|---|
| **F1+ v1.0** | **2.72** | **6.85** | **0.89** | **87.4 %** | **92.4 %** | **7.6 %** |
| F1+ with step 1 | 3.15 | 7.91 | 0.87 | 86.3 % | 91.1 % | 8.9 % |
| CHROM, full face (F1) | 3.88 | 8.92 | 0.81 | 83.1 % | 90.2 % | 9.8 % |

Full videos (99 of 100 gave a result), MAE: F1+ v1.0 1.21, with step 1 1.25, F1 2.15. No result: 6 of 545 pieces.

**F1+ v1.0 on all 200 new people so far** (150 training + 50 validation, front camera), with the corrected face tracker (D109). Its settings come from before these people were used. The 50 validation people alone were easier than average.

| F1+ v1.0 | With a result | MAE (bpm) | RMSE | r | Within 5 bpm | Wrong by more than 10 bpm |
|---|---|---|---|---|---|---|
| 30 s pieces, all | 2203 of 2206 | 3.71 | 9.97 | 0.75 | 85.9 % | 9.7 % |
| 30 s pieces, below 90 bpm | 1490 of 1491 | 2.42 | 7.42 | 0.73 | 90.7 % | 5.4 % |
| 30 s pieces, 90 bpm or more | 713 of 715 | 6.39 | 13.86 | 0.35 | 76.0 % | 18.8 % |
| Full videos (about 3 min) | 400 of 400 | 1.93 | 5.23 | 0.92 | 91.5 % | 4.5 % |

Before the tracker fix, 2148 of the 2206 pieces and 390 of the 400 videos had a result (MAE 3.69 and 1.92). The table of the 50 validation people above is from before the fix.

**F1+ with a small trained MLP** in place of the fixed CHROM / POS mix: **tested twice, not kept** (D110, D111). Average error (MAE, bpm) on people the MLP never saw, with the corrected face tracker.

| Videos | Number | F1+ v1.0 | MLP, first try | MLP, second try |
|---|---|---|---|---|
| Validation, 30 s pieces, all | 544 | 2.71 | 2.53 | 2.79 |
| Validation, below 90 bpm | 397 | 2.26 | 2.12 | 2.75 |
| Validation, 90 bpm or more | 147 | 3.92 | 3.65 | 2.91 |
| Validation, 105 bpm or more | 44 | 4.83 | 8.78 | 2.54 |
| Validation, full videos | 100 | 1.21 | 1.70 | 1.18 |
| UBFC, full videos | 19 | 1.97 | 1.93 | 1.92 |
| Validation pieces wrong by more than 10 bpm | 544 | 7.5 % | 6.2 % | 7.4 % |

Neither try is clearly better over all pieces (95 % intervals: -1.15 to +0.86 and -0.51 to +0.72).

**The second MLP only as a checker of F1+** (in the app from 2027-01-01 until the patch network took the place of F1+, D112, D115; its fair test on the final test people was not done): the F1+ result is shown if the MLP agrees within 5 bpm and is sure enough, otherwise the app says "Not sure, please record again".

| 30 s pieces | Number | Wrong by more than 10 bpm, now | With the checker | Not shown | Average error, now | With the checker |
|---|---|---|---|---|---|---|
| Validation (50 people) | 544 | 7.5 % | 2.1 % | 11.0 % | 2.71 | 1.30 |
| Pilot (20 people) | 215 | 11.2 % | 1.7 % | 16.3 % | 4.27 | 1.15 |
| Training people, never seen by that model | 1659 | 10.4 % | 1.6 % | 16.3 % | 4.03 | 1.55 |

## Both datasets together: 59 full videos

The single value is the average of the two datasets' MAEs, so each dataset counts equally. The other columns treat all 59 videos as one group. Every method here gives a result for all 59.

| Method | Single value | MAE | RMSE | Pearson r | Within 5 bpm | Within 10 bpm |
|---|---|---|---|---|---|---|
| F1+ with step 1 (not confirmed on new people, D106) | **2.05** | 2.07 | 4.55 | 0.96 | 89.8 % | 94.9 % |
| F1+ v1.0 | 2.44 | 2.60 | 6.16 | 0.92 | 88.1 % | 93.2 % |
| POS, full face | 2.66 | 2.90 | 6.60 | 0.91 | 86.4 % | 93.2 % |
| HR v3 | 2.79 | 3.22 | 7.40 | 0.90 | 84.7 % | 94.9 % |
| CHROM, full face (F1) | 2.97 | 3.33 | 6.61 | 0.91 | 81.4 % | 91.5 % |
| CHROM, forehead + cheeks (R0) | 4.49 | 5.43 | 9.60 | 0.79 | 76.3 % | 81.4 % |

## MCD-rPPG: 40 full videos (about 3 min, front camera, 20 people)

| Method | MAE | RMSE | Pearson r | Within 5 bpm | Within 10 bpm | Results shown |
|---|---|---|---|---|---|---|
| F1+ with steps 1 + 3 (used HR v3 as a checker; not used any more) | 1.01 | 2.06 | 0.98 | 97.2 % | 97.2 % | 36 of 40 |
| F1+ with step 1 | 2.12 | 5.09 | 0.92 | 90.0 % | 92.5 % | 40 of 40 |
| F1+ with steps 1 + 2 | 2.21 | 5.21 | 0.92 | 90.0 % | 90.0 % | 40 of 40 |
| F1+ v1.1 (movement check) | 2.88 | 7.17 | 0.84 | 87.5 % | 90.0 % | 40 of 40 |
| F1+ v1.0 | 2.90 | 7.17 | 0.84 | 87.5 % | 90.0 % | 40 of 40 |
| POS, full face | 3.33 | 7.74 | 0.82 | 85.0 % | 90.0 % | 40 of 40 |
| OMIT, full face | 3.76 | 8.63 | 0.77 | 82.5 % | 90.0 % | 40 of 40 |
| ASF + CHROM, full face | 3.89 | 7.78 | 0.83 | 77.5 % | 87.5 % | 40 of 40 |
| CHROM, full face | 3.99 | 7.77 | 0.85 | 77.5 % | 87.5 % | 40 of 40 |
| HR v3 | 4.01 | 8.80 | 0.76 | 80.0 % | 92.5 % | 40 of 40 |
| GREEN, full face | 6.46 | 14.60 | 0.44 | 75.0 % | 87.5 % | 40 of 40 |
| POS, forehead + cheeks | 7.08 | 12.00 | 0.42 | 65.0 % | 72.5 % | 40 of 40 |
| CHROM, forehead + cheeks | 7.13 | 11.49 | 0.42 | 67.5 % | 72.5 % | 40 of 40 |
| ASF + CHROM, forehead + cheeks | 7.44 | 11.35 | 0.41 | 65.0 % | 72.5 % | 40 of 40 |
| GREEN, forehead + cheeks | 7.90 | 13.68 | 0.40 | 65.0 % | 77.5 % | 40 of 40 |
| OMIT, forehead + cheeks | 8.38 | 13.62 | 0.40 | 60.0 % | 67.5 % | 40 of 40 |
| Always guess the average | 8.68 | 12.67 | -0.67 | 50.0 % | 72.5 % | 40 of 40 |
| GREEN + SSA, full face | 14.60 | 27.94 | 0.24 | 70.0 % | 72.5 % | 40 of 40 |
| GREEN + SSA, forehead + cheeks | 16.84 | 29.17 | 0.22 | 60.0 % | 70.0 % | 40 of 40 |

## UBFC-rPPG: 19 full videos

| Method | MAE | RMSE | Pearson r | Within 5 bpm | Within 10 bpm | Results shown |
|---|---|---|---|---|---|---|
| HR v3 | 1.57 | 2.67 | 0.99 | 94.7 % | 100.0 % | 19 of 19 |
| GREEN, forehead + cheeks | 1.71 | 2.36 | 0.99 | 94.7 % | 100.0 % | 19 of 19 |
| GREEN + SSA, full face | 1.85 | 2.78 | 0.99 | 94.7 % | 100.0 % | 19 of 19 |
| CHROM, forehead + cheeks | 1.86 | 2.85 | 0.99 | 94.7 % | 100.0 % | 19 of 19 |
| ASF + CHROM, forehead + cheeks | 1.86 | 2.85 | 0.99 | 94.7 % | 100.0 % | 19 of 19 |
| CHROM, 21 face patches (V4) | 1.86 | 2.83 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| GREEN + SSA, forehead + cheeks | 1.89 | 2.55 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| CHROM + noise removal, full face | 1.91 | 2.99 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| F1+ v1.1 (movement check) | 1.92 | 3.07 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| CHROM, full face | 1.95 | 2.95 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| ASF + CHROM, full face | 1.97 | 2.97 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| F1+ v1.0 | 1.97 | 3.10 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| F1+ with step 1 | 1.97 | 3.10 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| F1+ with steps 1 + 3 (used HR v3 as a checker; not used any more) | 1.97 | 3.10 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| POS, full face | 1.98 | 3.01 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| POS, forehead + cheeks | 1.98 | 3.00 | 0.99 | 94.7 % | 100.0 % | 19 of 19 |
| F1+ with steps 1 + 2 | 2.03 | 3.12 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| OMIT, full face | 2.05 | 2.98 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| 2SR, forehead + cheeks | 2.06 | 2.98 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| OMIT, forehead + cheeks | 2.06 | 3.00 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| 2SR, full face | 2.07 | 2.92 | 0.99 | 89.5 % | 100.0 % | 19 of 19 |
| GREEN, full face | 4.53 | 11.91 | 0.82 | 84.2 % | 94.7 % | 19 of 19 |
| Always guess the average | 21.42 | 23.99 | -0.54 | 10.5 % | 15.8 % | 19 of 19 |

## MCD-rPPG: the same 40 videos cut into 215 pieces of 30 s

| Method | MAE | RMSE | Pearson r | Within 5 bpm | Within 10 bpm | Results shown |
|---|---|---|---|---|---|---|
| F1+ with steps 1 + 3 (used HR v3 as a checker; not used any more) | 2.28 | 5.82 | 0.88 | 90.3 % | 94.1 % | 185 of 215 |
| F1+ with step 1 | 3.53 | 9.60 | 0.73 | 87.0 % | 90.7 % | 215 of 215 |
| F1+ with steps 1 + 2 | 3.67 | 9.91 | 0.72 | 87.4 % | 90.2 % | 215 of 215 |
| F1+ v1.1 (movement check) | 4.11 | 10.46 | 0.65 | 85.6 % | 89.3 % | 215 of 215 |
| POS, full face | 4.26 | 10.14 | 0.68 | 83.3 % | 87.4 % | 215 of 215 |
| F1+ v1.0 | 4.27 | 10.62 | 0.65 | 84.7 % | 88.8 % | 215 of 215 |
| OMIT, full face | 4.28 | 10.74 | 0.66 | 85.1 % | 89.3 % | 215 of 215 |
| ASF + CHROM, full face | 4.73 | 10.13 | 0.66 | 80.0 % | 86.0 % | 215 of 215 |
| HR v3 | 5.11 | 9.44 | 0.74 | 69.8 % | 83.3 % | 215 of 215 |
| CHROM, full face | 5.33 | 10.86 | 0.63 | 77.7 % | 84.2 % | 215 of 215 |
| POS, forehead + cheeks | 7.12 | 12.27 | 0.46 | 63.3 % | 75.8 % | 215 of 215 |
| CHROM, forehead + cheeks | 7.58 | 11.98 | 0.40 | 55.8 % | 74.4 % | 215 of 215 |
| ASF + CHROM, forehead + cheeks | 7.82 | 12.09 | 0.38 | 53.5 % | 72.6 % | 215 of 215 |
| GREEN, full face | 8.00 | 17.92 | 0.35 | 74.9 % | 82.3 % | 215 of 215 |
| OMIT, forehead + cheeks | 8.19 | 13.97 | 0.41 | 60.0 % | 73.0 % | 215 of 215 |
| Always guess the average | 9.17 | 13.05 | -0.65 | 43.7 % | 70.7 % | 215 of 215 |
| GREEN, forehead + cheeks | 11.62 | 21.24 | 0.22 | 60.5 % | 69.8 % | 215 of 215 |
| GREEN + SSA, full face | 15.14 | 27.76 | 0.28 | 62.3 % | 68.8 % | 215 of 215 |
| GREEN + SSA, forehead + cheeks | 17.91 | 30.36 | 0.23 | 55.3 % | 62.8 % | 215 of 215 |

## Read before using these numbers

- **Not final evidence.** F1+ and steps 1 to 3 were designed on these MCD people, and HR v3 was chosen using these UBFC videos. Each looks best on the data it was picked on.
- **Steps 1 + 3 refuses some results** ("No clear result"), so its errors cover only the easier results it shows. Compare it with the others only together with the last column.
- Step 2 failed its rule (D99). Step 3 narrowly missed its rule (D100) and was taken out because it needs HR v3 (D101). **Step 1 looked best here, but on 50 new people it was not confirmed (D106). The current best is F1+ v1.0 (D107).**
- Steps 1 to 3 are scored with the person left out when their settings are calculated. On UBFC the settings come from the MCD people.
- References differ: finger PPG for MCD-rPPG, the device's heart rate for UBFC.
- "Always guess the average" uses the other people's average heart rate. A useful method must beat it. Its r is negative because leaving a person out pushes the guess the other way.
- 2SR, the 21 patches and CHROM with noise removal were run on UBFC only.
- Left out: EfficientPhys and our small network (trained), adjusted HR v3 (one setting fitted on SRMC), ICA (never built).
