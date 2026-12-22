# 13 — Literature Review (implementation-focused)

**What this is:** a verified review of the research behind FaceVitals. It covers HR, SpO₂ and BP from RGB face video, plus our constraints C1 (low light), C4 (low resolution) and C5 (low bandwidth / ≤10 fps). It is written for use while implementing: every section ends in concrete defaults or decisions.
**Papers:** listed with DOIs and download status in [../related_papers/README.md](../related_papers/README.md). The `[NN]` tags below refer to that index.

## 0. How the papers were selected and verified
- **Inclusion:**
  - peer-reviewed work at standard venues: IEEE TBME, JBHI, THMS, Access; CVPR, ICCV, ECCV, NeurIPS, WACV, BMVC, ICASSP, FG, EMBC; Optics Express, BOE, Physiol. Meas., npj Digital Medicine, Sci. Rep., Sensors, Hypertension, The Lancet;
  - widely cited foundational papers;
  - dataset and toolbox papers we will actually use.
- **Exclusions:**
  - blogs, unreviewed GitHub claims and predatory venues;
  - the one non-peer-reviewed item, VitalVideos [44], is kept only as a **dataset description** and is flagged as such.
- **Verification:**
  - every DOI was resolved through **Crossref** (title, authors, venue, volume, issue, pages) and cross-checked in **OpenAlex** (venue, citations);
  - every preprint was checked through the **arXiv API**, and its venue confirmed in OpenAlex or Crossref.
- **Sources of PDFs:** only the publisher, arXiv, the official PMC open-data mirror, CVF open access, NSF PAR or university repositories. Nothing came from third-party re-uploads.
- **Fact extraction:**
  - numbers were taken from the paper text with section or table references, then spot-checked against the extracted text;
  - "⚠" marks a garbled table or inconsistency in the source;
  - "(our inference)" marks reasoning that is not in the paper.

## 1. Reading map (what to read first)
| Priority | Read | Why |
|---|---|---|
| 1 | Survey [10] McDuff 2023 | Whole field in one paper; §9.3–9.5 cover illumination, resolution and compression |
| 1 | POS [06] Wang 2017, CHROM [04] de Haan 2013 | Our baseline algorithms |
| 1 | rPPG-Toolbox [11], pyVHR [12] | Reference implementations, evaluation conventions, baseline numbers |
| 2 | McDuff 2017 [19], Xi 2020 [24], Yang 2022 [25], McDuff 2018 [22] | Evidence for C5, C1 and C4 |
| 2 | Kim 2021 [27] | Which face regions to use |
| 2 | EfficientPhys [18], Manni 2023 [42] | Raspberry Pi latency |
| 3 (Round 2) | Tarassenko 2014 [31], Akamatsu 2023 [33], Mathew 2023 [34], van Gastel 2016 [32] | SpO₂ |
| 3 (Round 3) | Mukkamala 2015 [35], Elgendi 2012/2019 [36, 37], Schrumpf 2021 [38], Stergiou 2018 [41] | BP and its validation |

---

## 2. Signal fundamentals
- **The pulse signal is tiny.** In Verkruysse [01], *"a HR pulse amplitude of 0.75 PV corresponds to a 1% variation in reflectance"*, i.e. **under one grey level**. This is why compression (C5) and low light (C1) are so damaging, and why spatial averaging over many skin pixels is essential.
- **Green carries the strongest pulse**: *"the G channel almost always features a much stronger HR signal"* [01]. The survey [10] puts peak BVP SNR at about **570 nm**. Red and blue *"may contain complementary information"* [01], which is the basis for SpO₂.
- **Spatial averaging drives SNR.** In [01] averaging *"was found to improve significantly SNR"*, and ROI choice is not critical as long as noise falls along with amplitude.
- **Lock the camera.** Auto-gain has a time constant and is not uniform across the sensor [01]. Tarassenko [31] says auto white balance, gain and shutter *"should ideally remain approximately constant"*. → In our own captures, and in the simulation, use **fixed exposure, gain and white balance**. This matches the C1 spec in the training slides: "fixed exposure".
- **Low resolution worked from the start.** Verkruysse already recorded at **320×240, 15 fps** and found HR identifiable from 10 s windows even at 11 m [01].

## 3. Classical rPPG algorithms (our Round 1 core)
| Method | Core idea | Implementation details as used in the literature |
|---|---|---|
| GREEN [01] | BVP = spatially averaged G | 4th-order Butterworth with `filtfilt`; bands 0.8–6 Hz [01] |
| ICA [02] | FastICA on normalized RGB; pick the most periodic component | Weak on realistic data: r = 0.08 on MAHNOB [09] |
| CHROM [04] | Chrominance projection cancels specular reflection | As implemented in [14 App.]: zero-phase 3rd-order Butterworth 0.7–2.5 Hz; **1.6 s window, 0.8 s step, Hanning window, 50 % overlap-add** |
| POS [06] | Project temporally normalized RGB onto the plane orthogonal to skin tone | [14 App.]: **1.6 s window, 1-frame step**, divide by the window mean, overlap-add. Projection P = [[0, 1, −1], [−2, 1, 1]], h = S₁ + (σ₁/σ₂)·S₂ (from [06]; ⚠ garbled in the extracted text of [14], so verify in [06]) |
| PBV [05], 2SR [07], LGI | Signature-based, subspace and illumination-invariant variants | Available in pyVHR and rPPG-Toolbox; no better than POS on benchmarks (§6) |

**Decision.** Use **POS as the primary method**, with **CHROM and GREEN as comparisons**, all reported in the paper. POS is consistently the best or near-best classical method (§6). It costs **27 ms per frame on a Raspberry Pi 4B**, CHROM 28 ms and ICA 31 ms [18, Table 4].

## 4. From BVP to HR: filtering, windows, spectrum, SNR
Conventions differ between papers. Pick ours, state it in the report, and keep it fixed:
| Source | Band-pass | Window | HR estimate | Notes |
|---|---|---|---|---|
| Rule book (SP Cup) | **0.7–3 Hz** (42–180 bpm) | — | 60 × spectral peak (`pwelch`) | The organizers' baseline |
| Li 2014 [09] | 0.7–4 Hz, Hamming FIR | 30 s | Welch PSD peak | Detrend, then moving average, then FIR |
| pyVHR [12] | Butterworth order 6, **0.65–4.0 Hz** | **6 s, 1 s step** | Welch peak in [39, 240] bpm | Median over patches; MAD gives uncertainty |
| rPPG-Toolbox [11] | 2nd-order Butterworth **0.75–2.5 Hz** | Whole video or chunks | FFT or peak detection | ⚠ 150 bpm cap; the paper notes filter choice "can have a significant impact" |
| MTTS-CAN [14], DeepPhys [15] | 0.75–2.5 / 0.7–2.5 Hz | 30 s | FFT | |
| Tarassenko [31] | 0.7–5 Hz | **15 s window, 1 s step**, AR(9) | AR pole | Introduces **7.5 s latency** |
| Manni [42] | 0.7–4 Hz | **30 s, 1 s slide** | FFT | Raspberry Pi pipeline |
| Dasari [29] | — | **5 s** outputs | — | |

**SNR**, our quality index, is defined in three slightly different ways:
- **de Haan / MTTS-CAN [14, Eq. 13]:** power in **HR ± 6 bpm plus the first harmonic 2HR ± 12 bpm**, divided by the remaining power in 30–240 bpm.
- **pyVHR [12, Eq. 5]:** ±12 bpm around HR and its first harmonic.
- **DeepPhys [15]:** 0.2 Hz bins in [0.5, 4] Hz.

→ We use the de Haan/MTTS-CAN definition. ⚠ (Our inference) At **10 fps the Nyquist limit is 5 Hz**. For HR above 150 bpm the first harmonic exceeds 5 Hz and **aliases**. Restrict the harmonic term to frequencies below Nyquist under C5, and document it.

**Defaults for us:**
- band-pass **0.7–3 Hz** (rule book), as a zero-phase Butterworth;
- Welch or zero-padded FFT;
- **10 s sliding window with 1 s step** for the per-second trace, plus **one whole-clip estimate** for the organizers' ~30 s test videos;
- also report results with 0.7–4 Hz as a sensitivity check.

Zero-padding refines frequency resolution [01]: a 10 s window gives a raw 0.1 Hz = 6 bpm bin.

## 5. ROI selection (forehead and cheeks, as the rule book requires)
- **Kim 2021 [27]** ranked 31 facial regions defined on the MediaPipe mesh.
  - Best regions: **right malar (cheek), glabella, lower medial forehead, upper medial forehead, left malar**.
  - Worst regions: nasal sidewalls and upper lips.
  - Rule: *"the thinner the skin and the larger the region, the better."*
  - The TOP-5 combined gives MAE 1.85 with POS on UBFC, vs BOT-5 7.26.
  - ⚠ Only Fitzpatrick I–II subjects were tested.
- **Small regions are noisy:** the TOP-5 average only about 696 px each at UBFC resolution [27]. At 320×240 they shrink four-fold. → **Combine the regions** rather than using a single small patch (C4).
- **pyVHR [12]:** a convex-hull skin mask from the **468 MediaPipe landmarks**, minus the eyes and mouth. Patch-wise estimates plus the **median** are more robust under unstable light than the holistic mean.
- **Li 2014 [09]:** exclude the eyes and indent the ROI from the face boundary.
- **Forehead-only is fragile.** Bindis, hair and headgear occlude it [29]. Manni's forehead-only ROI [42] is a weakness. → Use forehead plus both cheeks, as the rule book specifies, and weight the regions by SNR.
- **Landmark jitter.** Face Mesh [43] notes temporal jitter and uses a **1 Euro filter**. Smooth the landmarks before building ROIs, or jitter will inject noise.
- **Face Mesh runs the detector only on the first frame** and on re-acquisition [43]. That makes it cheap enough for a Raspberry Pi.

## 6. Benchmark numbers to beat or quote (HR MAE in bpm)
Classical methods in **rPPG-Toolbox [11]** (App. G; MAE / RMSE / r):
| Method | PURE | UBFC-rPPG | MMPD (320×240, varied light, Fitzpatrick 3–6) |
|---|---|---|---|
| **POS** | 3.67 / 11.82 / 0.88 | 4.08 / 7.72 / 0.92 | 12.36 / 17.71 / 0.18 |
| CHROM | 5.77 / 14.93 / 0.81 | 4.06 / 8.83 / 0.89 | 13.66 / 18.76 / 0.08 |
| GREEN | 10.09 / 23.85 / 0.34 | 19.73 / 31.00 / 0.37 | 21.68 / 27.69 / −0.01 |
| ICA | 4.77 | 16.00 | 18.60 |

- **Other results:**
  - **EfficientPhys [18]** (trained on AFRL plus synthetic data): UBFC MAE **1.14** (EfficientPhys-C), POS 3.52, CHROM 3.10.
  - **MTTS-CAN [14]** on AFRL: 1.45, vs POS 2.48 and CHROM 6.42.
  - **PhysNet** trained on PURE, tested on UBFC: **0.98** [11].
- **Lesson from Li 2014 [09]:** methods tuned on controlled data collapse on realistic data. On MAHNOB, ICA reaches r = 0.08 and their full pipeline r = 0.81.
- **Lesson from MMPD:** **every method degrades badly** on low-light, 320×240, darker-skin video. MMPD is the closest public proxy for our constraint mix [26].

## 7. Edge and lightweight models (for Criterion 4 and the Round 3 Raspberry Pi)
| Item | Fact | Source |
|---|---|---|
| POS / CHROM / ICA on Raspberry Pi 4B | **27 / 28 / 31 ms per frame** | [18] Table 4 |
| EfficientPhys-C on Raspberry Pi 4B | 40 ms per frame, no preprocessing needed | [18] Table 4 |
| TS-CAN on Raspberry Pi 4B | 63 ms per frame | [18] |
| Transformer variant (EfficientPhys-T1) | 300 ms per frame; *"a shallow transformer architecture struggles"* | [18] |
| PhysFormer | 7.03 M params, 47.01 GFLOPs, *"unfriendly for mobile deployment"* | [17] |
| MTTS-CAN | 0.93 M params, **6 ms per frame** on a Firefly-RK3399 (Cortex-A72), TVM-compiled, 36×36 input | [14] |
| DeepPhys / MTTS-CAN input | Frames downsampled to **36×36** (bicubic) | [15], [14] |
| EfficientPhys input | 72×72 with `cv2.INTER_AREA` | [18] |
| Raspberry Pi 4 full pipeline (Dlib, CHROM) | Total 0.3145 s; **face detection is the bottleneck** at 0.254 s, with no GPU (⚠ the paper doesn't say whether this is per frame or per window) | [42] |
| Raspberry Pi 4 resolution test | Accuracy within 3 bpm: **320×240 95.2 %**, 640×480 97.6 %, 1280×720 97.7 % at 0.5 m; *"640 × 480 and 1280 × 720 … quite similar"* | [42] |
| pyVHR on a desktop | Holistic mode under 0.025 s per frame; 100 patches about 0.12 s on CPU | [12] |

→ **Deep models need only 36–72 px face crops**, so C4 hardly limits a deep model's input. The cost on a Raspberry Pi lies in **face detection**, so detect once, then track (Face Mesh's tracking mode).
→ For Criterion 4, report per-frame latency, parameter count and FLOPs in a table like [18]'s.

## 8. Constraint C1 — low light (≤ 50 lux)
| Finding | Source |
|---|---|
| Real darkroom with 11 lux levels from 1 to 100 lux at 640×480 and 30 fps. HR error drops significantly only **down to 15.8 lux**; red and blue pulse appears *"starting from 15.8 lux"* | Xi 2020 [24] |
| POS MAE: **0.97 at 39.8 lux**, 1.70 at 10 lux, **59.89 at 1 lux**. GREEN 14.93 at 1 lux | [24] Table II |
| *"From 1.0 lux to 10 lux, the precision of Green is the highest, followed by ICA and POS … In the case of brighter lighting, POS is the most reliable"* | [24] |
| **Face detection fails first**: IOU < 0.5 at 1 lux, with 5 of 15 subjects missed. Enhancement gives IOU > 0.7 | [24] |
| Enhancement with improved LIME (a Retinex method) helps the signal only **below about 6–10 lux**. Above that it adds noise: POS 0.86 → 6.66 MAE at 63 lux | [24] |
| BH-rPPG at 8.0, 42.4 and 104 lux, 640×480. At 8 lux, POS 1.88, GREEN 3.19, CHROM 3.6, ICA 8.93. Classical methods are *"more robust"* than deep learning; PhysNet 8.98 at 8 lux | Yang 2022 [25] |
| **Histogram equalization hurts at every light level**; Zero-DCE contributes little. Enhancement *"break[s] the coherency of pixel variation between frames"* | [25] |
| Brightness augmentation in [0.5, 1.5] improves deep models | [25] |
| Under low light the webcam's **actual frame rate dropped from 30 to about 20 fps** | [25] |
| Ambient 100 Hz flicker aliases into the HR band at low frame rates; cancel it with a **background ROI** | Tarassenko [31]; Li [09] uses background NLMS |

**Implications for us:**
1. **Use enhancement for face detection only, never on the signal path**: CLAHE or gamma on a copy of the frame for the detector, raw pixels for the RGB traces. Every paper agrees with this.
2. **50 lux alone is a mild stress** for POS: MAE about 1 at 39.8 lux [24]. To show robustness convincingly, also report a **degradation curve** (50, 25, 10 and 5 lux equivalent), where real failures start.
3. **Have a fallback for very dark input.** [24] finds GREEN better than POS at 10 lux or below, while [25] finds POS best at 8 lux; the two conflict. → Choose the method or channel weights adaptively by SNR rather than fixing one method.
4. **Simulate frame drops.** A fixed-exposure gain-plus-noise simulation won't reproduce the auto-exposure frame drops seen in [25]. Optionally simulate a variable frame rate and resample the traces using real timestamps.
5. **Larger ROIs and averaging** fight sensor noise [01, 25].

## 9. Constraint C4 — low resolution (≤ 640×480; stress test 320×240)
| Finding | Source |
|---|---|
| Reducing 658×492 to **329×246** (and 120 to 30 fps) had little impact on pulse-rate MAE when measured over windows | Blackford & Estepp 2015 [23], as summarized in [19] and [10] |
| At **41×30 px**: ICA MAE 4.41 vs 2.85 at full resolution. **Bicubic upsampling ×4 → 3.30; learned super-resolution (DRCN) → 3.08**. With POS, upsampled 3.47 and 3.12 vs 3.57 at full resolution | McDuff 2018 [22] Table 1 |
| The gain comes from **better skin segmentation** after upsampling, not from creating new signal | [22] |
| Raspberry Pi 4: 320×240 → 95.2 % within 3 bpm vs 97.6 % at VGA | Manni [42] |
| UBFC (640×480) already counts as C4; the organizers confirmed this | Rule book Q&A |
| MMPD videos are stored at 320×240 (resampling method not stated) | [26] |

**Implications for us:**
- C4 hurts mostly through **fewer skin pixels and coarser segmentation**.
- **Mitigation:** upsample the ROI region (bicubic) before skin segmentation and landmarking at QVGA. Optionally add a light super-resolution model for detection only.
- Use bicubic downsampling for the simulation, as the training slide specifies.
- Expect **mild degradation at VGA** and moderate degradation at QVGA.

## 10. Constraint C5 — low bandwidth (≤ 500 kbps) and low frame rate (≤ 10 fps)
| Finding | Source |
|---|---|
| *"compression, even at a low CRF, degrades the blood volume pulse (BVP) SNR considerably"*; SNR falls **roughly linearly with log bitrate** | McDuff 2017 [19] |
| 658×492 at 120 fps, x264, stationary task: raw 1.78 bpm error; **CRF 12 (890 kb/s) 2.31; CRF 15 (360 kb/s) 3.24; CRF 18 (200 kb/s) 3.35; CRF 30 (78 kb/s) 7.01**. Severe degradation at CRF ≥ 30 | [19] Table I |
| *"degradation of the BVP signal begins before there are deteriorations in image quality"*, so visual quality is the wrong target | [19] |
| **Recommendation**: *"reduce the bit rate by down-sampling the video resolution prior to encoding rather than relying solely on … lossy compression"* | [19] |
| x264 was better for stationary video and x265 for motion | [19] |
| HR is *"less sensitive to decreases in resolution and color subsampling, both of which can be used to reduce video bitrates"*; mitigation by training at the same compression level | Survey [10] §9.5 |
| Training on compressed video beats other methods across 5 compression levels and 3 formats | Nowara 2021 [20] (abstract; PDF not downloaded) |
| At 1000/500/250 kb/s (MPEG4, x264, x265) all methods degrade as bitrate drops. Learned enhancement (STVEN) trained jointly helps; generic denoising (DnCNN) does not | Yu 2019 [21] |
| Frame rate: **120 → 30 fps had little effect** [23]; Tarassenko measured HR at **12 fps** (MAE about 3 bpm, clinical) [31]; Verkruysse worked at 15 fps [01] | [23], [31], [01] |
| 30 fps is *"the bare minimum … for heart rate variability and subtle waveform dynamics"*; this applies to HRV and morphology, **not** mean HR | MTTS-CAN [14] |

**Implications for us:**
1. **Bits per frame (our inference).** 500 kbps at 10 fps is **50 kb per frame**. McDuff's CRF 12–15 rows have about 3–7.4 kb per frame at 658×492 (calculated from Table I bitrates at 120 fps). Our C5 budget is therefore **far more generous per frame than the settings that broke rPPG**. The main C5 risk is the **frame rate**: 10 fps gives a 5 Hz Nyquist limit, coarse waveforms and harmonic aliasing (§4). Say this in the report, backed by the numbers.
2. **Simulation order:** downscale (optional) → frame-rate decimation → H.264 encode at a **capped bitrate** with `-b:v 500k -maxrate 500k -bufsize 1000k -r 10`. Also report a lower-bitrate sweep (250, 150 kbps) to show a degradation curve.
3. **Mitigation:**
   - zero-phase filtering;
   - interpolating the RGB traces to a uniform grid using the frame timestamps (cubic) before POS;
   - longer windows for frequency resolution;
   - reducing resolution before encoding [19];
   - for deep models, training on compressed, low-fps data [10, 20].
4. **Round 3 warning:** at 10 fps, PTT and pulse-morphology features are almost unusable (§13).

## 11. Skin tone and demographics (C2 not chosen, but it matters for the report and the private test set)
- Performance is stable for Fitzpatrick types I–V and **collapses for type VI**:
  - POS SNR −5.58 dB for type VI;
  - CHROM MAE 3.23 for type V vs **13.58 for type VI**.
  - CHROM and POS are the most robust; a deep model (CAN) did worst on V–VI.
  - No significant gender difference.
  - Source: Nowara 2020 [28].
- MMPD with POS: MAE 5.76 for type 3 vs 12.78 for type 5 [26].
- The **rPPG-biases** dataset (India and Sierra Leone, smartphone, 25 fps, 120 s, Masimo reference):
  - no significant country or gender bias, but large per-method offsets (CHROM −6.40 ± 14.15, POS 9.59 ± 14.14 bpm);
  - the outliers came from motion, changing light and a second person in frame;
  - source: Dasari 2021 [29].
- The organizers' dataset has **3 skin tones**, so the private test set may include darker skin. Report results per ITA° stratum anyway; ITA° is defined in Chardon [48]. It costs little and pre-empts reviewer questions.

## 12. SpO₂ from RGB video (Round 2)
- **Ratio of ratios:** `SpO₂ = A − B·(AC/DC)_λ1 / (AC/DC)_λ2`, using **red and blue** in RGB [31, Eq. 5]. Akamatsu uses all three of R, G and B [33].
- **AC and DC computation:**
  - **Tarassenko [31]:** DC is a **10 s moving average**; AC is the **mean peak-to-trough height in 10 s windows** after a 0.7–5 Hz band-pass.
  - **van Gastel [32]:** DC is low-passed at **0.05 Hz**; AC is the median of peak-to-valley values; 10 s windows with a 1 s step.
  - **Akamatsu [33]:** DC uses a **low-pass below 0.3 Hz**; AC uses a **0.75–2.5 Hz band-pass**.
- **Calibration is the main problem:**
  - Tarassenko calibrated **per subject**, and *"SpO₂ calibration remains a challenge"*; ratio of ratios was noisy over 87–95 % (r² = 0.64) [31].
  - Blue *"suffers much more from specular reflections … jeopardizes the calibratibility"* [32].
  - RGB cameras' broad spectral sensitivity makes calibration hard [10 §4.4].
- **Results on faces:**
  - Akamatsu [33] (ICASSP 2023): 50 subjects, 30 fps webcam, breath-holding to desaturate, 10 s windows, 5-fold subject-wise cross-validation.
  - CNN MAE **1.17–1.18 %**, RMSE 1.40, **r ≈ 0.5**; plain ratio of ratios MAE 1.37, **r = 0.17**.
  - SpO₂ range only about 85–100 %.
- **Results on hands (still RGB):**
  - Mathew [34] (JBHI 2023): leave-one-participant-out MAE about 1.97 %, **r 0.46**.
  - Ratio of ratios *"simply predicting a nearly constant SpO₂ near the middle"* got low error with r ≈ 0.
- **⚠ Key reporting trap.** With healthy subjects (95–100 %), **low MAE is meaningless without correlation**. Always report r, Bland–Altman and a "predict the mean" baseline, and test on desaturation segments.
- **Clinical bar:** ISO 80601-2-61 requires **≤ 4 % error over 70–100 % SpO₂** [32, 34].
- **APBV (adaptive PBV) [32]:**
  - much more motion-robust than ratio of ratios (MAE 2.03 vs 24.2 percentage points with motion);
  - shown only in **NIR**, which is not allowed for us; the authors say it *"could also be applied in visible light"*, an idea worth trying with RGB.

**Plan for Round 2:**
- temporal ratio-of-ratios features (R/B, R/G) computed with the [31]/[33] filters, plus a regression model;
- subject-independent cross-validation;
- report MAE, RMSE, r, Bland–Altman and a mean-predictor baseline;
- data: UBFC Set 1 (has SpO₂), the organizers' dataset (breath-holding not mentioned; check), and PURE (SpO₂).

## 13. Blood pressure from RGB video (Round 3)
- **Feasibility is weak.** The survey says *"currently there is little evidence that cameras could be used to directly measure blood pressure"* [10 §4.1]. A study with more than 1300 subjects (most likely Luo 2019 [39]; the survey text does not name it in our extraction) predicted SBP and DBP *"with reasonable performance"* but included *"only … normotensive subjects"* [10].
- **PTT theory, from Mukkamala [35]:**
  - foot-to-foot PTT tracks **diastolic** BP best;
  - PAT = PTT + PEP, with PEP 10–35 % of PTT;
  - typical calibration slope **−0.5 to −1.6 mmHg/ms**;
  - **periodic recalibration is needed**; the one-time-calibration RMSE was about 8 mmHg;
  - **sampling about 1 kHz** for 1.5 mmHg resolution, or 40 Hz with upsampling and multi-beat averaging.
  - (Our inference) At **10 fps a one-frame PTT error of 100 ms is about 50–160 mmHg**, so raw-frame PTT is unusable. It needs sub-frame interpolation (parabolic peak and foot fitting on upsampled traces) **and** averaging over many beats.
- **Calibration model:** *"BP = K₁/PTT + K₂"* with constants calibrated per person; *"DBP has no definite theoretical relationship"* with morphology [37].
- **Morphology features** [36, 37]:
  - systolic amplitude;
  - pulse width at half height (vascular resistance);
  - inflection-point area ratio;
  - augmentation index;
  - stiffness index (systolic–diastolic delay);
  - **crest time** (foot to peak);
  - second-derivative ratios **b/a** (hypertension) and c/a;
  - slope transit time from a single PPG [37].
  - (Our inference) Crest time and similar features need under 100 ms timing, which 10 fps cannot give without interpolation.
- **Deep learning reality check: Schrumpf 2021 [38]:**
  - on PPG (MIMIC-III), ResNet MAE is SBP 7.7 / DBP 4.4 mmHg on a **subject-mixed** split, but **16.4 / 8.5 on a subject-disjoint split**, close to the **mean regressor's 19.6 / 9.8**;
  - on **rPPG** (17 ICU patients, POS, 32 fps): SBP MAE 28.9 → **14.1 after fine-tuning** → 12.7 with personalization;
  - errors are lowest where the training data is densest, a *"tendency towards predicting the mode"*;
  - *"None of the results met"* the BHS or AAMI standards.
- **Validation standard: Stergiou 2018 [41]** (AAMI/ESH/ISO):
  - mean error **≤ 5 mmHg with SD ≤ 8 mmHg** for SBP and DBP;
  - **≥ 85 subjects**, at least 30 % of each sex;
  - required BP spread: ≥ 5 % with SBP ≤ 100 and ≥ 5 % with SBP ≥ 160; ≥ 5 % with DBP ≤ 60 and ≥ 5 % with DBP ≥ 100;
  - sequential same-arm protocol (R0-T0, then R1-T1-…-R4 at 60 s or more apart);
  - report the share of errors within 5, 10 and 15 mmHg, plus Bland–Altman plots;
  - *"Separate validation protocols will be developed for … cuffless … monitors"*, so we compare against these criteria but cannot claim compliance.
  - ⚠ [37] words the criterion as "≤ 5 **or** SD ≤ 8"; use Stergiou's "and".
- **Data for BP:**
  - the organizers' dataset (exercise tasks create BP variation);
  - VitalVideos [44]: about 850 participants, 1920×1200, 30 fps lossless, **one Omron cuff reading per participant**, at least 150 lux; non-commercial licence; no IRB review; not peer-reviewed. One reading per subject encourages predicting the mean.

**Plan for Round 3:**
- per-subject **calibrated** model (one cuff reading, then track changes) **and** a calibration-free model, both reported;
- compare against a mean-predictor baseline;
- subject-disjoint splits;
- state the 10 fps limitation honestly, or run the BP feature path at higher fps when C5 isn't active. Check the rules: C5 must hold, so BP must also be shown at 10 fps.

## 14. Evaluation and reporting conventions
- **Metrics:** MAE, RMSE, Pearson r (rule book) plus SNR [04, 14], and Bland–Altman bias with 95 % limits of agreement (bias ± 1.96 SD) [47].
- State whether metrics are **per window or per video** [11 uses video-level or chunked results].
- **Subject-independent splits** are mandatory. Subject-mixed splits inflate results massively [38].
- Always include a **mean-predictor baseline** for SpO₂ and BP [34, 38].
- Report **latency per frame, parameters and FLOPs** in a table like [18] Table 4 (Criterion 4).
- Report results **per condition**: baseline, C1, C4, C5, plus degradation curves, and per skin-tone stratum.

## 15. Datasets mentioned (for choosing data)
| Dataset | Content | Use for us | Source |
|---|---|---|---|
| UBFC-rPPG Set 2 | 42 subjects, 640×480, 30 fps, uncompressed, PPG and HR | Round 1 main (counts as C4) | [08], [10] |
| UBFC-rPPG Set 1 | 8 videos, HR **and SpO₂** | Round 2 | Rule book Annexure 1 |
| PURE | 10 subjects, 59 videos, 640×480, 60 Hz, PPG and SpO₂ | HR cross-dataset test; SpO₂ | [45], [10] |
| MMPD | 33 subjects, 660 one-minute videos, mobile phone, **320×240**, 4 lighting types, Fitzpatrick 3–6, motion | **Best public proxy for C1 + C4**; lighting given in lumens, not lux | [26] |
| rPPG biases (AiPEX) | 88 videos, India and Sierra Leone, smartphone 25 fps, 120 s, mean HR | Skin-tone check | [29] |
| VitalVideos | About 850 participants, lossless 30 fps, PPG, 1 BP reading | Round 3 BP (licence restrictions) | [44] |
| MAHNOB-HCI | 27 subjects, 527 videos, 780×580, 61 fps, dark and heavily compressed | Realistic stress test | [09], [10] |
| VIPL-HR, COHFACE | 107 subjects / 3130 videos; 40 subjects / 160 videos at 20 Hz | Optional | [10] |

## 16. Conflicts and open questions found in the literature
1. **Which method is best in very low light?** [24] says GREEN wins at 10 lux or below; [25] says POS wins at 8 lux. → Choose adaptively by SNR.
2. **Enhancement:** [24] finds it helps only below about 6–10 lux; [25] finds HE hurts everywhere. → Use it for detection only.
3. **Band-pass:** 0.7–3 Hz (rule book) vs 0.75–2.5 Hz (toolbox) vs 0.65–4 Hz (pyVHR). → Use the rule book's band and run a sensitivity check.
4. **No paper tests ≤ 10 fps for face rPPG HR**; the lowest found is 12 fps [31]. → Our C5 results are new evidence, so report them carefully.
5. **The bitrate-to-harm mapping doesn't transfer** across resolution and fps; normalize to bits per frame (§10).
6. **SpO₂ and BP from RGB are not clinically solved**; report honestly with correlation and baselines.

## 17. Papers not downloaded (get them via the university library)
- **Paywalled:**
  - Poh 2011 [03], CHROM [04], 2SR [07], Blackford 2015 [23];
  - Luo 2019 [39], Jeong 2016 [40];
  - PURE [45], Rouast 2018 [46];
  - Bland–Altman 1986 [47], Chardon 1991 [48].
- **Open access, but the site blocks automated downloads** (open in a browser):
  - Verkruysse [01], Poh 2010 [02], PBV [05];
  - **POS [06]**: author preprint on the TU/e portal;
  - UBFC [08]: HAL;
  - IEEE Access framework [13], Nowara 2021 [20], Kong 2013 [30].
- Facts here from Verkruysse [01] and Mukkamala [35] come from their **PMC author-manuscript text**.
- Facts for CHROM and POS parameters come from [14]'s appendix, plus the known published formulas.
- Links are in the [index](../related_papers/README.md).
