# 09 — Technical Background (rPPG, HR, SpO₂, BP)

*This file is background knowledge for implementation, not taken from the competition PDFs (except where noted). For the verified, cited evidence behind it (parameters, benchmark numbers, constraint effects), see [13_literature_review.md](13_literature_review.md).*

## rPPG in one paragraph
Each cardiac cycle changes blood volume in the skin's microvasculature. Haemoglobin absorbs light (strongly in green ~540 nm, less in red), so reflected skin colour fluctuates by ~0.1–1 % at the heart rate. Averaging many skin pixels per frame gives an RGB time series; separating the tiny pulsatile part from illumination changes, motion and noise yields a **blood volume pulse (BVP)** whose dominant frequency is HR.

## Generic HR pipeline
1. **Face detection** (MediaPipe FaceMesh/BlazeFace, YuNet, RetinaFace; MATLAB `faceDetector`)
2. **Tracking / landmarks** (468-pt mesh; KLT `vision.PointTracker`) → stable ROI
3. **ROI / skin selection**: forehead + both cheeks (rule book), skin segmentation (YCbCr/HSV thresholds or a segmenter), exclude eyes/mouth/hair/mask
4. **Spatial averaging** per ROI per frame → R(t), G(t), B(t)
5. **Signal extraction** (see methods) → BVP
6. **Detrend + band-pass 0.7–3 Hz** (rule book band; some use 0.7–4 Hz for exercise)
7. **HR**: spectral peak (Welch/FFT, ×60) on a sliding window (typ. 10–30 s, step 1 s), or peak detection → IBI → HR
8. **Quality index**: SNR = power around HR peak & harmonic / rest of band; use for ROI weighting and to flag unreliable output (C7: "not fail silently")

## Classical rPPG methods
| Method | Idea | Formula sketch |
|---|---|---|
| **GREEN** (Verkruysse 2008) | Green channel has the strongest pulsatile signal | BVP = G |
| **ICA** (Poh 2010) | Blind source separation of normalized RGB; pick component with strongest periodicity | FastICA on [R,G,B] |
| **PCA** | Principal components of RGB traces | |
| **CHROM** (de Haan & Jeanne 2013) | Chrominance signals cancel specular reflection | Rn,Gn,Bn = channel/mean; X = 3Rn − 2Gn; Y = 1.5Rn + Gn − 1.5Bn; S = X − (σX/σY)·Y |
| **POS** (Wang 2017) | Project onto plane orthogonal to skin tone | window ~1.6 s: Cn = C/mean(C); S1 = Gn − Bn; S2 = −2Rn + Gn + Bn; h = S1 + (σ1/σ2)S2; overlap-add |
| **PBV**, **LGI**, **OMIT** | Other projections; available in pyVHR / rPPG-Toolbox | |

POS/CHROM are cheap (Raspberry-Pi-friendly), illumination-robust, and good on darker skin relative to GREEN → strong default.

## Deep-learning rPPG (for comparison / Jetson)
DeepPhys, TS-CAN/MTTS-CAN (efficient, edge-oriented), PhysNet, PhysFormer, EfficientPhys, RhythmFormer, FactorizePhys. Toolboxes: **rPPG-Toolbox** (ubicomp-lab, PyTorch; supports UBFC, PURE, SCAMPS, MMPD…), **pyVHR**. Criterion 4 (model & time complexity) rewards lightweight models — report params/FLOPs/latency.

## SpO₂ from RGB
Pulse oximetry principle: oxy- vs deoxy-haemoglobin absorb red/IR differently. **Ratio of ratios:**
`R = (AC_red / DC_red) / (AC_blue_or_IR / DC_blue_or_IR)`, `SpO₂ ≈ A − B·R` (A, B calibrated).
RGB cameras have no IR → use **red & blue** (or red & green). AC = pulsatile amplitude of the **temporal** filtered signal (e.g. std or peak-to-peak of band-passed channel over a window); DC = temporal mean. Calibration (A, B) is fitted to reference oximeter data; ML regressors on these and related features are common. Caveat: healthy subjects sit at 95–100 %, so data rarely covers hypoxia; report that range limitation honestly. Ground truth available: UBFC Set 1, organizer dataset (+ PURE externally).

## BP from RGB (hardest; Round 3)
No direct optical measurement — estimated indirectly:
- **Pulse transit time (PTT) / pulse arrival delay** between two face regions (e.g. forehead vs cheek/chin) or face vs hand; BP ∝ 1/PTT-ish (requires calibration; single-face PTT is tiny → high fps needed).
- **Pulse waveform morphology features** of the rPPG BVP (rise time, systolic/diastolic peak ratio, dicrotic notch, pulse width, area, derivatives) + HR + demographics → ML regression (SBP, DBP).
- **Deep models** directly from video/BVP.
- **Calibration-based**: per-subject initial cuff reading then track changes — check if allowed; report both calibrated and calibration-free if possible.
Report MAE / SD vs cuff; compare with AAMI (ME ≤ 5, SD ≤ 8 mmHg). Organizer pilot data with exercise tasks (brisk walk, stairs, sit-ups) creates BP variation useful for training.

## Sampling & Nyquist (rule book)
HR band 0.7–3 Hz (42–180 bpm) → minimum frame rate 2 × 3 = **6 fps**; baseline ≥ 30 fps; C5 stress at ≤ 10 fps. Frequency resolution of an FFT = fps / N_window; for a 10 s window, 0.1 Hz = 6 bpm → use zero-padding / interpolation or longer windows. Low fps also worsens BP morphology/PTT — relevant if C5 is chosen.

## Metrics
See [03](03_rounds_tasks_evaluation.md#metric-formulas). Compute per subject / per window; state which.

## Skin tone (ITA)
`ITA° = arctan((L* − 50)/b*) · 180/π`, from L\*a\*b\* of ROI pixels (`rgb2lab` / `skimage.color.rgb2lab`). Map ITA bands to approximate Fitzpatrick I–VI and report per-stratum metrics (C2).
