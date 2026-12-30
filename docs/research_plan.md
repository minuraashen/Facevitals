# Research plan: deployment-robust, training-free rPPG (branch `research/robust-rppg`)

**Status (22 Dec 2026):** branch created from `base_architecture` (SP Cup Round 1 code, commit `d3e9b71`). The work continues as independent research toward a conference paper: HR first, then SpO₂ and BP. The branch no longer follows SP Cup rules or formats.

## 1. Decisions (user, 22 Dec 2026)
| Topic | Decision |
|---|---|
| Organizer (Sri Ramachandra) dataset | **Excluded permanently.** Nothing in this branch reads it, and the paper reports no number computed on it. |
| Data | **Only public datasets that download without a signed EULA or e-mail request.** They are used **for evaluation only**, because the method is training-free. |
| Storage | Datasets stay on the laptop (no re-downloading). See §3.3 for what fits. |
| Paper claim | **Robust, training-free rPPG.** The method stays competitive on clean benchmarks and degrades least under low light, low resolution and low bitrate/frame rate, against unsupervised methods and cross-dataset deep models on the same degradation protocol. CPU is enough for our method; the deep baselines use the laptop GPU (RTX 4050). |

## 2. Is this continuation allowed? (review of the rule book, 22 Dec 2026; not legal advice)
- **Our code and method are our own work.** Continuing them as research is fine.
  - The rule book's last line says "any work submitted during this competition may be made available to MathWorks for commercial use". That gives MathWorks a use right to what we submitted. It does not stop us publishing our own method.
  - The *SP and VIP Cup Terms & Conditions* that every member signed are not in the repo. Someone should reread their IP clause once.
- **The organizer dataset was released "for use by participants in this challenge"** under a copyright/legal agreement and the hospital's ethics approval (IEC/23/FEB/177/08). An independent paper is outside that scope, which is why the data is excluded.
  - **Data still on the laptop:** `Dataset/` (~11 GB), plus derived data in `cache/traces/`, `outputs/`, `Round1_Baseline/` and the submission zip. All of it is git-ignored and stays ignored on this branch.
  - **Action for the team:** check whether the signed agreement requires deleting the data after the competition. If it does, delete those folders. That would also free about 14 GB.
- **Things derived from the organizer data were removed from this branch:**
  - the fitted population prior (μ = 86.7 bpm);
  - the confidence calibrator weights;
  - the frozen splits;
  - all result tables and figures;
  - the Round 1 report.
- **Structural choices are knowledge, not data, but are still re-validated.** The window length, filter band, fusion rule and ridge strength were *selected* on the organizer data. They stay as starting values in `config/method.json` and are re-checked on a public development set (§5, Phase 1). The paper describes them as design choices validated on public data.
  - The C1 noise calibration (`C1Config.e_per_dn`) was matched to organizer clips. It must be re-derived from a source we own (§4.2).
- **Prior publication:** the Round 1 report was not made public (the rule book says scores are not published), so a paper does not duplicate a publication. Mentioning the SP Cup origin in the acknowledgements is optional.
- **Repository:** `minuraashen/Facevitals` is private (GitHub API returns 404 to anonymous requests). Keep it private while the `base_architecture` docs, which contain organizer-data statistics, are in its history. A public code release for the paper should be a fresh repository made from this branch only.

## 3. Datasets

### 3.1 Open-access candidates (official pages checked 22 Dec 2026)
| Dataset | Access | Licence | Size | Reference signals | Role |
|---|---|---|---|---|---|
| **UBFC-rPPG** (Bobbia 2019) | Direct download (Google Drive / OneDrive) | Not stated; citation requested | Not stated. Mirrors show ~13–30 GB for DATASET_2 (unverified). | PPG + HR (CMS50E); DATASET_1 (8 videos) also SpO₂ | **Core benchmark.** Most-reported HR dataset; lets us quote published numbers directly. |
| **MCD-rPPG** (2025, Hugging Face `kyegorov/mcd_rppg`) | Direct download, per file | **CC BY 4.0** | 135 GB total | 100 Hz PPG + ECG; 13 biomarkers incl. **SBP/DBP and SpO₂** | **Real-world scale**: 600 subjects × 3 cameras (webcam, FullHD camcorder, phone) × 2 states. Main open source for the SpO₂/BP stages. Download a subset. |
| **LGI-PPGI** (Pilz 2018) | Links on GitHub; the maintainer says hosting is unreliable | CC BY 4.0 | 6 sessions listed, ~36 GB | PPG (CMS50E) | Optional: motion, talking, outdoor. |
| **UBFC-Phys** (Meziati Sabour 2021) | IEEE DataPort, free login (page text contradicts itself on subscription) | CC BY 4.0 | ~790 GB (13–17 GB per subject) | Wrist BVP (not finger PPG) | Too large; a few subjects at most. |
| **SCAMPS** (synthetic) | Direct download | Research-use agreement (non-commercial) | 600 GB (10-video sample 1.2 GB) | Synthetic PPG | Skip; known-answer checks are covered by `tools/make_synthetic.py`. |

**Not open (need an EULA or e-mail, so excluded by decision):**
- **PURE**: e-mail from an academic address; 10 subjects, HR + SpO₂;
- **MMPD**: EULA; real low light, skin tones, phone video at 320×240, the hardest public HR set;
- VIPL-HR, COHFACE, MAHNOB-HCI, iBVP, VitalVideos, BP4D+/V4V.

### 3.2 Is open-only enough, used for evaluation only?
- **Evaluation-only is exactly right for a training-free method.** No data is used to fit anything, so every dataset is a test set. The few remaining choices (§5, Phase 1) are re-validated on one development dataset and then frozen before the others are run.
- **Open-only is enough for a defensible robustness paper, with one weakness.**
  - Reviewers usually expect **UBFC-rPPG + PURE** (and often MMPD) in the HR table.
    - With UBFC-rPPG we can still compare directly with published unsupervised and cross-dataset numbers (literature review §6: POS 4.08 / CHROM 4.06 MAE; PhysNet trained on PURE 0.98).
    - MCD-rPPG adds scale and real phone/webcam conditions.
  - The robustness claim does not depend on PURE or MMPD: every degradation is applied in a controlled, reproducible way to every dataset, and the baselines run on the same degraded inputs.
  - **Expect the question "why not PURE/MMPD?"** Two answers:
    1. state the open-data policy as a reproducibility feature;
    2. if a reviewer insists, PURE is a free e-mail request from an academic (uom.lk) address. The decision can be revisited at that point.
- **SpO₂ and BP have a real limit on open data.**
  - MCD-rPPG is the only large open set with SpO₂ and BP. Its SpO₂ is probably mostly 95–99 %, which cannot show desaturation performance. Check this on download.
  - SpO₂ and BP need fitted calibration models. They will be trained and tested on MCD-rPPG with subject-independent cross-validation and reported against the mean predictor. That is no longer evaluation-only.

### 3.3 Will it fit in the laptop's free space?
**No: the standard set does not fit as downloaded.**
- C: has **12 GB free** (476 GB disk, 22 Dec 2026).
- UBFC-rPPG alone is likely 13–30 GB raw.
- MCD-rPPG is 135 GB; UBFC-Phys is ~790 GB.

What does fit:
1. **Store UBFC-rPPG losslessly.** Its videos are uncompressed. `tools/compress_lossless.py` converts each one to FFV1, checks every frame is bit-identical, and only then deletes the original. Results on the copy are identical, and the loader prefers it.
   - Typical lossless savings on webcam video are 2–3×. Measure on the first subject before planning more.
   - Download and convert one subject at a time, so the peak extra space is one raw video.
2. **MCD-rPPG subset:** start with one camera (the phone or the webcam) and a fixed, documented random subset of subjects. Size it once the per-file sizes are visible on Hugging Face. Record the exact file list in `docs/datasets.md` for reproducibility.
3. **Freeing space:**
   - the organizer data and its derived outputs take ~14 GB (§2; only if the agreement allows or requires deletion);
   - `outputs/` takes 2.4 GB.
   - Only the team can decide these. Nothing was deleted.
4. **Traces are small.** Per-frame ROI colour traces for every condition take ≈ 0.1–0.5 MB per recording per condition. Experiments then run in seconds, and the videos are needed only to add new conditions.

If more than UBFC-rPPG and a small MCD subset is wanted, a **1–2 TB external USB drive** is the practical step. `FACEVITALS_DATA` can point anywhere.

## 4. Benchmark protocol (what the paper reports)

### 4.1 Metrics and protocols
- **Video-level protocol** (the rPPG-Toolbox default): one HR per recording.
  - Reference = toolbox FFT HR of the contact PPG over the analysed span (detrend λ = 100, 1st-order Butterworth 0.6–3.3 Hz, next-power-of-2 periodogram).
  - Metrics: MAE, RMSE, MAPE, Pearson r, each ± standard error, matching the toolbox's formulas (`facevitals/reference.py`, `metrics.toolbox_summary`).
  - The paper band 0.75–2.5 Hz is run as a sensitivity check.
- **Window protocol** (stricter, and closer to monitoring):
  - our per-second track vs the reference HR over the same 8 s window;
  - the reference spectrum is zero-padded, so it is not quantised to ~7 bpm FFT bins.
  - Also report 10 s and 30 s windows, as the literature does.
  - On recordings where HR changes, the video-level protocol is ill-posed (one number per changing signal). The synthetic ramp test shows this clearly.
- **Statistics:** paired subject-cluster bootstrap CIs for every "ours vs X" and "degraded vs clean" difference (`metrics.bootstrap_mae_diff`), plus Bland–Altman plots.
- **Selective prediction** (if the confidence is kept): MAE vs coverage curves. Any calibrator is fitted on one dataset and tested on the others.

### 4.2 Degradations (applied by our code to the raw videos; `facevitals/constraints.py`)
| Axis | Levels | Notes |
|---|---|---|
| Low light | Exposure ratio 1 (clean), 1/6, 1/12, 1/30, 1/40, 1/60 | Linear-light sensor model: shot + read noise, fixed and ISO-capped auto exposure. **Report as exposure ratio, not lux:** public datasets do not record lux. The current lux names map to ratio = lux / `baseline_lux`. `e_per_dn` must be re-derived from a source we own: a grey card photographed with our phone at known exposures (no human subject, so no ethics approval), or published sensor parameters. |
| Resolution | Native, 640×480, 320×240, 160×120 | Antialiased bicubic, MATLAB `imresize` equivalent. UBFC-rPPG is natively 640×480. |
| Bitrate / frame rate | H.264 at 1000 / 500 / 250 / 150 kbps, 30 / 15 / 10 fps; with and without B-frames; frame dropping vs temporal averaging | Real libx264 encodes, single-threaded and deterministic, with achieved bitrate verified. |
| On-device traces | 10 Hz ROI colour traces (≈ 13 kbps) | Our proposed low-bandwidth mode. |
| Combined | Low light + low resolution, low resolution + low bitrate | Worst cases. |

### 4.3 Baselines
- **Same front end, textbook back end:** GREEN, CHROM, POS (`facevitals/bench.py`). This isolates the gain of our back end.
- **More label-free baselines on the same front end** (`facevitals/baselines.py`, ported 30 Dec 2026 from the teammate branch `origin/round1-setup-lahiru`): OMIT, ASF+POS, ASF+CHROM, GREEN+SSA and 2SR (from per-frame skin-pixel correlation matrices). ASF and SSA are defined per analysis window, so they run on 10 s windows with 50 % overlap-add, then one toolbox FFT HR per recording like the others. PRISM (training-free, arXiv 2511.21903) still has to be reimplemented.
- **Skin-region ablation:** `BackEndConfig.skin_roi` swaps the chroma-gated full-skin ROI (default `"gated"`) for
  - `"geometric"`: the ungated, eroded full-face region (from `origin/round1-setup-lahiru`);
  - `"frozen"`: the same polygon with a per-subject skin model (Mahalanobis ellipsoid on r, g chromaticity) fitted once on the gated pixels of the first good keyframe and never updated (from `origin/round1-preprocessing`). That branch measured less pixel-set jitter with a frozen model than with a per-frame gate; this is the fairness-relevant variant to report by skin type on MMPD.
- **Reference correlation gate:** `BackEndConfig.ref_min_corr` (0 = off) uses a reference in a window only if it correlates with the face signal there (from `origin/round1-preprocessing`, where background regression helped only when face and background shared the artefact). Its other finding, low-pass the reference before subtracting it, does not carry over: we regress band-passed references out of the band-passed pulse signal per window with a ridge penalty, so drift is already removed by the band-pass and in-band artefacts have to stay in the reference.
- Both options default to off. They, and the skin variants, are chosen on the development split and then frozen.
- **Codec artefact:** `tools/codec_diagnostic.py` (ported and generalised from the same branch) measures the B-frame frame-type pumping at fs/4 (2.5 Hz = 150 bpm at 10 fps): in-band power share per colour channel and projection, phase test by frame index mod 4 and by recorded picture type. On the synthetic clip (`tools/make_synthetic.py`, implementation check only), with x264 B-frames at 10 fps, GREEN and our method stayed on the pulse, while CHROM, POS, OMIT, ASF+POS/CHROM and 2SR all locked onto 151 bpm. This has to be confirmed on real data.
- **rPPG-Toolbox unsupervised implementations** on their own face crops: GREEN, ICA, CHROM, POS, PBV, LGI, OMIT. These are the numbers reviewers know.
- **Pretrained deep models, cross-dataset only** (rPPG-Toolbox checkpoints): PhysNet, TS-CAN, EfficientPhys, DeepPhys, PhysFormer, RhythmFormer, FactorizePhys, PhysMamba where available.
  - **Leakage rule:** never test a checkpoint on the dataset it was trained on. For example, PURE- or SCAMPS-trained checkpoints are tested on UBFC-rPPG; UBFC-trained checkpoints are tested on MCD-rPPG and LGI-PPGI.
  - They run on the *same degraded videos*.
  - `tools/deep_baselines/run_pretrained.py` has the model wrappers. Its `main()` still has to be pointed at the dataset registry.

## 5. Work plan
| Phase | Content | Exit criterion |
|---|---|---|
| **0. Branch and infrastructure** *(done 22 Dec 2026)* | Branch; organizer-derived files removed; dataset registry + UBFC-rPPG loader; toolbox-compatible reference HR; benchmark runner over all degradations; lossless storage tool; synthetic known-answer check; tests | `pytest tests` passes. Synthetic check: window MAE 0.5–0.8 bpm under all six default conditions. |
| **1. UBFC-rPPG, clean** | Download + FFV1; run `base`; re-validate the structural choices (window, band, ridge, fusion) on UBFC-rPPG only, as the development set, with subject-level CV; freeze `config/method.json` | Ours vs POS/CHROM on UBFC-rPPG within published ranges; frozen before any other dataset is run |
| **2. Degradation benchmark** | All §4.2 conditions on UBFC-rPPG; textbook + toolbox unsupervised + deep cross-dataset baselines on the same inputs | Degradation curves with CIs; where ours wins and where it doesn't |
| **3. Generalisation** | MCD-rPPG subset (phone + webcam), LGI-PPGI if downloadable; frozen configuration, no re-tuning | Results on unseen datasets |
| **4. Method improvements** (only where Phase 2 shows a gap) | From the SP Cup findings: forward-only tracker for live use; high-HR / motion handling; confidence fitted on dev data and tested elsewhere | Each change validated on the dev set, then frozen |
| **5. Edge** | Latency on a Raspberry Pi 4/5 (measured, not extrapolated); live camera demo | Measured fps and CPU load |
| **6. Paper (HR)** | Target venue chosen by the team; write-up; public code release from a clean repo | Submission |
| **7. SpO₂, then BP** | On MCD-rPPG (+ UBFC-rPPG DATASET_1 for SpO₂): ratio-of-ratios / DC–AC features from the same ROI traces; subject-independent CV; vs mean predictor; BP graded against AAMI/ISO 81060-2 / BHS thresholds | Honest feasibility result, as a follow-up paper or extension |

**Venue:**
- typical deadlines are EMBC (early in the year), EUSIPCO (spring), the ICIP and ICASSP cycles, the CVPR workshop on physiological measurement (CVPM, spring);
- journals with rolling submission: IEEE JBHI or TBME, Biomedical Signal Processing and Control.
- Check each current call for exact dates; none are verified here.

## 6. What the paper can honestly claim (to be confirmed by Phases 1–3)
1. A **reproducible degradation benchmark** for rPPG: sensor-model low light, resolution, real-encoder bitrate/frame rate, and on-device trace transmission, with open code.
2. A **training-free pipeline**: multi-ROI CHROM/POS, ridge artefact regression against background/frame/motion references, geometric spectral fusion, Viterbi tracking. It is expected to degrade more gracefully than unsupervised and cross-dataset deep baselines.
3. A **low-bandwidth sender design** with measured effects:
   - temporal averaging instead of frame dropping;
   - no B-frames, which avoids pumping artefacts;
   - **on-device trace mode** at ~13 kbps, which kept clean-video accuracy in the SP Cup study. That result must be re-measured on public data before it can be claimed.
4. **Edge latency** measured on Raspberry Pi hardware.

**Not claimed:** beating supervised SOTA on clean UBFC-rPPG/PURE, where deep models reach < 1 bpm MAE intra-dataset; clinical-grade accuracy.
