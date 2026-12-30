# HR results so far (TEMPORARY)

Made 2026-12-30 with `python -m facevitals.benchmarks.hr_table`. To be replaced by final results after the larger MCD-rPPG download.

All methods here are fixed formulas with **no model training**. MAE and RMSE are in bpm (lower is better). r is Pearson correlation. "Within" is the share of results at most 5 or 10 bpm from the reference.

## Both datasets together: 59 full videos

The single value is the average of the two datasets' MAEs, so each dataset counts equally. The other columns treat all 59 videos as one group. Every method here gives a result for all 59.

| Method | Single value | MAE | RMSE | Pearson r | Within 5 bpm | Within 10 bpm |
|---|---|---|---|---|---|---|
| **F1+ with step 1 (current best, in the app since 2026-12-30)** | **2.05** | 2.07 | 4.55 | 0.96 | 89.8 % | 94.9 % |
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
- Step 2 failed its rule (D99). Step 3 narrowly missed its rule (D100) and was taken out because it needs HR v3 (D101). **The current best is F1+ with step 1.**
- Steps 1 to 3 are scored with the person left out when their settings are calculated. On UBFC the settings come from the MCD people.
- References differ: finger PPG for MCD-rPPG, the device's heart rate for UBFC.
- "Always guess the average" uses the other people's average heart rate. A useful method must beat it. Its r is negative because leaving a person out pushes the guess the other way.
- 2SR, the 21 patches and CHROM with noise removal were run on UBFC only.
- Left out: EfficientPhys and our small network (trained), adjusted HR v3 (one setting fitted on SRMC), ICA (never built).
