# 03 — Rounds, Tasks & Evaluation

Structured across **three rounds, progressively increasing in scope** — from single-parameter proof of concept to full three-parameter, clinically validated, real-time deployment.

---

## Task 1 — Controlled-Environment HR Extraction (Ideal Baseline Case)
**Objective:** establish baseline feasibility of extracting HR from RGB facial video under controlled, near-ideal conditions using **MATLAB- or Python-based rPPG pipelines**, before constraint-driven degradation.

> **Note:** the training slides say Task 1 must already handle the constraints, so Task 1 is part of the Round 1 submission rather than a separate deliverable. The ideal spec below is the **reference baseline**; the same submission also reports results under our chosen constraints C1, C4 and C5. See [10 #1](10_ambiguities_open_questions.md).

### 1. Recording environment
- Indoor, controlled lighting (unconstrained baseline case)
- Illuminance **≥ 300 lux** (standard indoor ambient)
- Background: static, non-reflective, minimal subject motion
- Purpose: the baseline signal-quality reference against which all constrained rounds (C1–C7) are compared

### 2. Camera / recording setup
- Smartphone-grade RGB camera or equivalent USB webcam
- Resolution **1280×720 (HD) minimum**
- Frame rate **≥ 30 fps** (Nyquist: ≥ 2 × F_max, F_max ≈ 3 Hz = 180 bpm → 6 fps theoretical minimum; 30 fps for SNR margin)
- Subject-to-camera distance **40–60 cm**
- Subject pose: frontal face, within **± 10° yaw/pitch/roll**
- Encoding: **uncompressed or high-bitrate H.264 (≥ 5 Mbps)** to avoid compression artifacts

### 3. Subject and facial ROI
- **1 subject** (multi-person deferred to C3)
- ROI selection: **facial-landmark-based** (e.g. **68-point or 468-point dense mesh**), targeting **forehead and bilateral cheek** regions
- Skin exposure: unobstructed — no mask, minimal glare/reflection, no facial hair covering ROI

### 4. Ground-truth reference
- Clinical-grade **pulse oximeter or ECG**, time-synchronized with video
- Sampling rate **≥ 100 Hz (ECG)** or per manufacturer spec (pulse oximeter)
- **Timestamp-aligned** recording between video and reference

### 5. Dataset
Any one of the dataset procedures in §3/§4 (see [05](05_datasets_and_ethics.md)).

### 6. Evaluation metrics (HR)
- **MAE** (bpm)
- **RMSE** (bpm)
- **Pearson correlation r** between estimated and reference HR
- **Bland–Altman limits of agreement**

Resources: `vision.CascadeObjectDetector`; MATLAB "Face Detection and Tracking Using CAMShift" example; `designfilt` for band-pass to the HR band.

### 7. Submission requirement
A **technical report** describing the pipeline (face detection/ROI selection, signal extraction, filtering, HR estimation), evaluated against the metrics; **at least two constraints (C1–C7) additionally addressed and justified**, even at this baseline stage.
**Evaluated on: innovation, technical feasibility, clarity of documentation.**

---

## Round 1 — One-Parameter Extraction (HR)
- Extract HR from participants' videos **with various constraints**.
- Must demonstrate HR extraction from RGB videos acquired under **both controlled and uncontrolled** environmental conditions.
- **Solutions with the least deviation from standard medical-equipment measurements get higher consideration** during selection.
- Training slide additions: handle more constraints for a better chance of winning; **explain the techniques used for each constraint**; **submit a report, code files, a PPT and a demo video**.

## Round 2 — Two-Parameter Extraction (HR + SpO₂)
- Extend the pipeline to **jointly estimate HR and SpO₂** from RGB video, **no thermal or contact sensors**.
- **Quantitative comparison against ground-truth pulse oximeter readings required.**
- Keep the same constraints or add more — **don't drop any**.
- Submit **code, report, PPT and demo video**.

## Round 3 — Full Three-Parameter System with Clinical Validation
- Final integrated system estimating **HR, SpO₂, BP simultaneously** from RGB facial video.
- **Clinical validation is mandatory:** benchmark against a recognized standard dataset (established rPPG/vitals benchmarks) **and/or** clinical-grade reference device measurements.
- **Live/real-time demonstration required, under at least two constraints** from Section 2 (same constraints or more).
- Build a **hardware setup with good efficiency**.
- **Judged on:** accuracy (per-parameter error vs ground truth), robustness across constraint conditions, and **real-time performance where a Raspberry Pi is used**.

---

## Judging

### Jury (rule book "Evaluation Protocols")
Members & professionals holding a **PhD/Doctorate** with research expertise in physiological signal processing, biomedical imaging or related fields, plus **representatives of the IEEE Technical Committee**.

### Phase / final scoring — six equally weighted criteria (§5.2)
| # | Criterion |
|---|---|
| 1 | Innovation of the proposed approach and thoroughness of experiments |
| 2 | Performance on the validation set |
| 3 | Performance on the test set |
| 4 | **Model and time complexity** |
| 5 | Quality and clarity of the final report |
| 6 | Quality and clarity of the presentation |

Final rankings = highest points across the six criteria during judge deliberations at the end; ultimately decided by the Society at its discretion; all ranking decisions final. The training deck titles this slide "How Each Phase Is Scored", i.e. the same criteria are applied per phase.

**Scores and rankings for each round are NOT shared publicly; only the final ranking is released.**

### What this means for us
- Report **validation and test** performance separately (subject-independent split!).
- Report **complexity**: parameters, FLOPs, latency per frame, fps on target hardware.
- Report **per-stratum** metrics (skin type, age group, condition) — not just pooled.
- The PPT/presentation quality is 1/6 of the score.

### Metric formulas
Let `e_i = HR_est,i − HR_ref,i`, N subjects/windows.
- `MAE = (1/N) Σ |e_i|`
- `RMSE = sqrt((1/N) Σ e_i²)`
- `r = cov(est, ref) / (σ_est σ_ref)`
- Bland–Altman: bias `d̄ = mean(e)`, `LoA = d̄ ± 1.96·SD(e)`; plot `e` vs `(est+ref)/2`.
Same metrics are natural for SpO₂ (%) and SBP/DBP (mmHg). For BP, consider also reporting against AAMI (mean error ≤ 5 mmHg, SD ≤ 8 mmHg) and BHS grading — our own addition, not required by the rules.
