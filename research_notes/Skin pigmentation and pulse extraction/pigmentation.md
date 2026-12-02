# Skin pigmentation, DC/AC extraction, and a bounded next experiment

## Does darker pigmentation imply a larger camera DC component?

### Takeaway
The concern about pigmentation is physically plausible, but the proposed DC direction confuses absorption with measured reflected intensity. With illumination and acquisition fixed, greater melanin absorption generally reduces light returning to the camera and can weaken the pulsatile signal; across independently recorded phone/webcam videos, digital DC also depends on exposure, gain, lighting, white balance and processing.

### Cited Findings
- Nowara et al.'s original CVPRW 2020 analysis explicitly explains that melanin absorbs more incident light, reducing returning intensity and weakening imaging PPG. Its principal experiment includes 73 people and 417 videos; only two people/four videos have type VI, so the evidence supports a concern without determining the magnitude for SRMC. — [Original paper](https://openaccess.thecvf.com/content_CVPRW_2020/papers/w19/Nowara_A_Meta-Analysis_of_the_Impact_of_Skin_Tone_and_Gender_CVPRW_2020_paper.pdf)
- Chari et al.'s author-hosted Diverse R-PPG manuscript models reduced signal strength with increasing melanin, followed by an imaging-noise model involving gain, read noise and quantisation. Under its assumptions, the biophysical signal/interference ratio can cancel melanin dependence while the practical imaging signal/noise ratio still degrades. This distinction is directly relevant to why normalising a signal does not recreate weak captured information. Treat the hosted manuscript's publication status cautiously. — [Diverse R-PPG, pp.18–20](https://krishk97.github.io/files/Diverse-RPPG.pdf)
- A 2024 IEEE BSN primary study with 126 participants and two simultaneously recording cameras found camera type important; darker skin was associated with reduced signal quality, but the association with HR measurement error was statistically inconclusive. This is useful counterweight to deterministic claims. The verified material is the publisher abstract, not full methods. — [Rivest-Henault et al.](https://ieeexplore.ieee.org/document/10780670/)

### Inferences
- A useful explanatory model is C(t)=D+A*p(t)+n(t), and C(t)/D−1=(A/D)*p(t)+n(t)/D. Dividing by D scales both desired variation and noise. It does not guarantee improved signal-to-noise ratio.
- A larger *non-pulsatile absorption* term is not the same quantity as a larger *raw RGB intensity baseline*. Avoid saying darker skin universally has higher or lower stored video DC, because acquisition varies.
- The user-provided description of Tamil/Indian participants does not establish individual pigmentation measurements. Ethnicity is not a numerical melanin estimate. Similarly, do not label the available UBFC subjects as white or light without dataset metadata.
- SRMC-versus-UBFC error is a dataset comparison confounded by reference timing, camera, illumination, compression, task and capture protocol. It cannot estimate a causal pigmentation effect.

### Gaps
- No verified per-person skin reflectance/melanin measurements for the local SRMC or local UBFC subset were available in this strand. No held-out video was accessed.
- No evidence here quantifies what fraction of SRMC's current error is due to pigmentation.

## Do CHROM and POS already account for DC and skin colour?

### Takeaway
Yes at the mathematical preprocessing level: both use channel-wise temporal normalisation. That is a partial treatment of baseline colour, not proof of equal performance across pigmentation or low illumination. Another agent is auditing the actual local implementation; do not infer implementation correctness solely from this paper.

### Cited Findings
- Wang et al.'s original Algorithmic Principles paper states that model-based methods remove dependence on average skin reflection colour, encompassing intrinsic colour and illuminant colour, by dividing each RGB signal by its own temporal mean (Section III.B, equations 10–13). POS Algorithm 1 also performs this operation before projection. The optical model includes diffuse, specular and camera-noise contributions; only diffuse reflection carries the pulse in that model. It explicitly qualifies robustness under extreme illumination. — [Wang et al., original paper](https://sstuijk.estue.nl/publications/tbme16-algorithmic-rppg.pdf)

### Inferences
- If the local code implements those steps on preserved positive raw RGB means, the answer to “did we address DC?” is “yes, already”; the answer to “did we establish robustness for the available participants?” is “not from aggregate dataset comparisons.”
- Subtracting a bigger constant, multiplying AC by a skin-dependent gain, or adjusting HR by ethnicity has no evidential basis. Constant scaling cannot recover a frequency absent in the noisy observations.
- Do not independently z-score all colour channels before CHROM/POS merely to increase amplitude: this changes the relative colour amplitudes used by their physical projections.
- Do not claim total bandpassed standard deviation divided by DC is physiological AC/DC on SRMC: it includes motion, lighting and codec noise. Call it normalised temporal variation. A synchronized waveform permits a better reference-assisted estimate, still evaluation-only.

### Gaps
- Normalisation's assumptions do not include every real phone image-processing effect. Gamma, colour processing, clipping, exposure and very small channel values need measured diagnostics rather than a new universal correction.

## What is the useful bounded response before the held-out test?

### Takeaway
Reserve one development-only optical-quality/ROI audit and, only if supported, one predefined signal-extraction ablation. Do not reopen neural search or the completed encoder investigation because of an unverified demographic explanation.

### Cited Findings
- Kiddle et al.'s 2023 primary proof-of-concept study used 4,310 videos from 1,315 participants, finding improved green-waveform quality with midface tiling/aggregation, including darker skin groups. However its tile SNR used the measured pulse rate to define the signal band, so that exact selection rule is reference-assisted and cannot simply be deployed in FaceVitals. It evaluated waveform quality rather than demonstrating the proposed pipeline's HR error gain. — [Methods and limitations](https://pmc.ncbi.nlm.nih.gov/articles/PMC10131655/)

### Inferences
1. Freeze current V4 as comparator. Audit training clips only: raw per-channel means, black/white clipping fractions, channel variation/DC, per-patch area, inter-patch brightness differences, changing pool composition and the fraction covered by markings/hair/specular highlights. Use existing caches where sufficient; pixel clipping and mark overlap require actual pixel/geometry inspection, not just cached averages.
2. Call strata “recorded brightness/colour” or “optical quality”; do not fabricate skin-tone categories from ethnicity or mean RGB. Match or stratify by recording format and task where possible, and report group counts. Use independent supplied skin-tone annotations only if they genuinely exist and are suitable.
3. Inspect whether the red forehead mark actually intersects any included region. Existing removal of a top forehead row does not test a central lower-forehead/glabella mark. This is a distinct spatial contamination hypothesis, not pigmentation. A mark-specific exclusion needs an annotation/detection approach independent of HR labels, plus an area-matched control if claiming a mark mechanism.
4. A reasonable single candidate, if audit supports it, is exclusion of verified contaminated pixels/patches with all other extraction/readout settings fixed. Use stable geometry/masks to avoid introducing periodic pixel-membership changes. Avoid generic fixed RGB “skin” thresholds that reject darker genuine skin or favour brighter skin without evidence.
5. Compare paired grouped development performance against frozen V4 on common clips and across all clips with coverage. Include MAE, r, within-five-bpm, fixed constant baseline, sample/group counts and confidence intervals. Use no-reference inference; GT may score diagnostics only, with decoy controls for label-assisted pulse-presence analyses.
6. Secondary checks should cover UBFC raw and compressed controls plus C4/C5 as appropriate. Improvement on UBFC alone cannot establish pigmentation robustness. Existing annotated diverse data, if already accessible with suitable terms, can be a follow-up validation resource; acquisition should not become an open-ended prerequisite.
7. If there is no reproducible evidence or no gain, retain V4 and close this bounded hypothesis. If a candidate wins, amend the freeze and revalidate runtime before the one-time test. There is no promised numerical improvement.

### Gaps
- The strongest specific next extraction change depends on the local mark-placement and optical-quality audit, which this literature strand did not perform.
- Better illumination/exposure is a plausible future capture intervention, but it cannot be applied retrospectively to recover photons missing from the supplied videos.
