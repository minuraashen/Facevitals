# 05 — Datasets & Ethics

"Pick **any one** route — and **document it clearly**." (Rule book §3; training slide.) All datasets used, provided or self-collected, must be clearly documented. Organizer Q&A: **any dataset can be used** (incl. UBFC-rPPG, PURE, VIPL-HR, MCD-rPPG, or own videos).

> **Team decision (30 Nov 2026):** we will **not** record our own dataset. We use the **organizer dataset and/or public open-access datasets** (UBFC-rPPG Sets 1 & 2, rPPG-biases, and others if they help). IRB and consent paperwork is therefore not needed. We still need the organizer agreement and self-attestation form, and public-dataset licences, citations and a screen recording of the process.
> Note: the slide says "Pick **any one** route", but the organizer Q&A says "any dataset can be used". If we combine the organizer dataset with public ones, document each source separately in the report.

## Where the data lives in our repo (set up 1 Dec 2026)
- **Organizer data** → [`../Dataset/`](../Dataset/README.md): `Controlled/`, `Hospital/`, `LowLight/`, named `Subject{ID}_{SkinTone}_{Condition}_{Parameter}.ext` (rule book §3).
- **The organizer dataset is the primary data** for tuning and evaluation: about 5 GB, South Indian subjects, the closest match to the private test set.
- **Public data** → [`../Public_Datasets/`](../Public_Datasets/README.md): **only rPPG-biases** (Indian and Sierra Leonean subjects, Annexure 1), a skin-tone-matched check of the signal step. Implementation correctness is checked with synthetic traces and a reference POS implementation instead of UBFC.
- UBFC-rPPG and MCD-rPPG are not used for now.
- PURE, MMPD and BH-rPPG were dropped.
- Both folders are git-ignored apart from their READMEs.

## Route 1 — Organizer dataset (Sri Ramachandra)
- Clinical recordings from **Sri Ramachandra Hospital, Tamil Nadu (Chennai), India**. Ethical clearance **IEC/23/FEB/177/08** already obtained.
- To get it: **execute a copyright and legal agreement** with the organizers **and** submit the **Dataset Access & Self-Attestation form**, then approach the primary organizer (Dr. Vijay Jeyakumar).
- The pilot study's ethical clearance and data-collection protocol will be published as a **reference protocol** teams may adapt (recording setup, participant preparation, skin-tone classification).

### Pilot study details (training slide "Previous Setup")
- Camera on tripod **40–60 cm** from a seated subject, **dedicated light source**
- References: **pulse oximeter, thermometer, BP device** recorded in sync
- Skin tone classified with the **Von Luschan chart** — **majorly 3 tones** (i.e. limited Fitzpatrick coverage — relevant to C2)
- Training session ([11](11_video_intro_notes.md)): 3 skin tones × 3 lighting levels (**Dim ≈ 200, Med ≈ 1000+, Bright ≈ 2000+ lux**) × 3 tasks; abnormal subjects only rest. The automatic transcript says "1909 participants", but no PDF gives a count and we received **202 subjects** (103 N + 99 AB), so treat that number as unverified. Access issues were reported with Google accounts
- Preparation: **no anti-pyretics, intense activity, food or drink before capture**
- Split: **Controlled, Hospital and Low Light** recordings
- **Delivered (1 Dec 2026) as two sets: `SRMC_N` = Normal and `SRMC_AB` = Abnormal subjects**, confirmed by the ground truth. Normal vs Abnormal is kept as a subject-group column in the manifest, not as a folder (see `Dataset/README.md`).
- Study design: **Task 1 (Brisk Walk), Task 2 (Staircase Climbing), Task 3 (Sit-ups)** — exercise to vary HR/BP
- Available readings: **HR, BP, SpO₂, Temperature**

→ This is the only listed source with **BP ground truth**, so it is very likely needed for Round 3.

## Route 2 — Own dataset *(not used by our team: no own recordings, so no IRB needed)*
- Follow **IRB / national ethics procedures** of our own country ("IRB ethical clearance is **mandatory** if any human participation is involved").
- **Informed consent from every participant.**
- **Submit IRB documents in the first round** of judging. Ethical documents are verified during evaluation.
- Record **lux, skin type, age band** (and everything in the subject-record list in [04](04_submission_format.md)).

## Route 3 — Public dataset
- Use Annexure 1 or similar datasets; **respect each licence**; **cite the dataset and recordings used**; **screen-record your full process**.

### Annexure 1 datasets
| Dataset | Content | Ground truth | Access |
|---|---|---|---|
| **UBFC-rPPG** Set 1 ("Dataset 1") | 8 videos | `gtdump.xmp`: col1 timestep (ms), col2 HR, col3 **SpO₂**, col4 PPG | Open — https://sites.google.com/view/ybenezeth/ubfcrppg |
| **UBFC-rPPG** Set 2 ("Dataset 2") | 42 videos, **640×480** | line1 PPG, line2 HR, line3 timestep (seconds, scientific notation) | Open |
| **rPPG biases** (AiPEX Lab) | 88 subjects' video data, **India and Sierra Leone**; per subject: R1 forehead **60×30 px**, R2 left cheek **25×25 px** (viewer's left), R3 right cheek **25×25 px** (viewer's right) | **Mean HR per video** in `.csv` in `Ground_Truth` folder | Open — https://github.com/AiPEX-Lab/rppg_biases/blob/main/README.md |

Notes:
- UBFC Set 1 is the only listed public set with **SpO₂** ground truth (useful for Round 2, but only 8 videos).
- UBFC 640×480 counts as **C4** range — state that in the report.
- rPPG-biases provides pre-cropped ROI videos (not full faces) and only mean HR → good for **C2** skin-tone stratification, unusable for C3/C7 face-level work.
- Other well-known sets (our knowledge, not from docs): PURE (HR+SpO₂, motion), VIPL-HR (varied conditions, NIR too), MMPD (skin types, lighting, motion — useful for C1/C2), MCD-rPPG, VitalVideos (BP + skin types). Check licences before use.

## Ethics summary — what must be in the submission
- Organizer dataset → signed copyright/legal agreement + self-attestation form.
- Own data → IRB approval + consent forms, submitted in Round 1.
- Public data → licence compliance, citations, screen recording of process.
- **Any work submitted may be made available to MathWorks for commercial use** (rule book final note).
