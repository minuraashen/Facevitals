# Unified dataset design

## Sources and access

The competition document states that the organizer dataset is available through a copyright/legal agreement; contact the primary organizer. Its pilot ethics reference is Sri Ramachandra IEC/23/FEB/177/08. The released video files were inventoried on 2026-11-30 (see *Organizer dataset inventory* below); reference labels have not been received yet. Own recordings require appropriate IRB approval and informed consent before acquisition; document authorization and retention rules. The official Annexure 1 lists UBFC-rPPG and AiPEX rPPG biases. Public availability does not imply unrestricted redistribution.

| Dataset candidate | Intended role | Labels / caution | Access starting point |
|---|---|---|---|
| Organizer dataset (SRMC_N) | Target domain, constraint evaluation, real low-light (C1) | Videos received, **no reference labels yet**; inspect HR, PPG/ECG, SpO₂, BP and metadata once released; preserve designated test sets | Primary organizer, signed agreement; local copy `datasets/raw/FaceVitals/` |
| UBFC-rPPG | Initial HR waveform baseline | Annexure lists dataset 1 (8 videos, time/HR/SpO₂/PPG in XMP) and dataset 2 (42 videos, PPG/HR/time); verify each file and label quality | https://sites.google.com/view/ybenezeth/ubfcrppg |
| AiPEX rPPG biases | Skin-tone robustness | Annexure describes 88 videos from India and Sierra Leone, ROI regions (forehead 60×30, cheeks 25×25 px, cheeks named from the viewer's side) and mean HR CSV labels only, so HR evaluation but no waveform supervision; inspect identity grouping | https://github.com/AiPEX-Lab/rppg_biases |
| PURE | Motion experiments | Candidate HR/PPG; inspect original metadata and terms | https://www.tu-ilmenau.de/ (search PURE pulse rate detection dataset) |
| MMPD | Mobile environment and demographic diversity | Candidate HR/PPG and condition metadata; verify fields and access | https://github.com/THU-CS-PI/MMPD_rPPG_dataset |
| COHFACE | Illumination robustness | Candidate HR/PPG; check usage terms and synchronization | https://www.idiap.ch/ (search COHFACE) |
| iBVP | Waveform learning and quality | Use RGB only for inference; verify annotations and terms | https://github.com/PhysiologicAILab/iBVP-Dataset |
| VIPL-HR | Larger scale candidate | Verify modalities, access and exact reference labels; no assumed BP/SpO₂ coverage | Original dataset publication and official access portal |
| Own data | Target gaps, Pi camera and real constraints | Approved clinical reference recordings only; no deliberate desaturation or unsafe BP manipulation | Local approved protocol |

This is a shortlist from our prior discussion and the supplied competition document, not a new verified public-dataset audit. Before downloading, inspect original papers/official access terms and inventory subject counts, age, skin-tone scheme, frame rate, resolution, camera, lighting spectrum/lux, motions, reference units and sampling rate. Mark unreported metadata unknown. No assumption that any dataset covers all three rounds.

## Organizer dataset inventory (2026-11-30)

Local, Git-ignored copy at `datasets/raw/FaceVitals/` (folders `SRMC_N`, `SRMC_N 2`, `SRMC_N 3`; the three `.zip` files contain the same 197 videos). Counts below come from file names and container headers only; no frames were analysed.

| Item | Observed |
|---|---|
| Files | 197 videos (123 MOV, 74 MP4); no label, CSV or metadata files |
| Subjects | 103 pseudonymous IDs, `S_N1`–`S_N103` |
| Naming | `S_N{id}_{condition}.{ext}`, condition = `Resting`, `Task1`, or `{Bright,Med,Dim}_Task{1,2,3}` |
| Duration | 5.0–41.0 s per clip, median 30.7 s, about 92 min total |
| Resolution | Mostly 1920×1080 (MOV) and 848×480 (MP4); also 1280×720, 1920×1440, portrait 480×848 and 1088×(1104–1312) |
| Frame rate (container average) | Mostly ~30 fps; 38 MP4 clips at ~20 fps; single clips at 24, ~21.6, ~24.6, 60 and ~240 fps. Non-integer averages (29.94–30.16) suggest variable frame rate, so per-frame timestamps must come from the container |

Clips per condition: `Resting` 78; `Task1` (no lighting tag) 5; `Bright_Task1/2/3` 7 each; `Med_Task1/2/3` 15 each; `Dim_Task1/2/3` 16 each.

Conditions per subject:

| Recorded conditions | Subjects |
|---|---|
| Resting only | 73 |
| Resting + Task1 | 5 |
| Med Task1–3 | 8 |
| Dim Task1–3 | 5 |
| Dim + Med Task1–3 | 5 |
| Bright + Dim Task1–3 | 4 |
| Bright + Dim + Med Task1–3 | 2 |
| Bright Task1–3 | 1 |

Open questions for the organizer (unknown until answered; do not infer):

- Reference readings (HR, SpO₂, any PPG/ECG, BP) and their timestamps for each clip; `ML.py` expects a `NewDataFrameForTraining.csv` (`video_name`, SpO₂), which was not supplied.
- Meaning of `Task1`/`Task2`/`Task3` (activity, posture, or another protocol step); they are not the competition's Task 1 (official Task 1 is the controlled HR baseline).
- What `N` in `SRMC_N` denotes, and the lux values behind `Bright`/`Med`/`Dim`.
- Camera models, subject distance, Fitzpatrick type and age (needed for the official `params` export).
- The published data-collection protocol (IEC/23/FEB/177/08) and any designated test subjects.

Implications: accuracy metrics cannot be computed on this data until references arrive. The Bright/Med/Dim clips (about 30 subjects) are measured low-light data, making C1 feasible (D6). Mixed resolutions and frame rates must be recorded per clip in the manifest; clips below 30 fps are not Task 1 baseline conditions. Splits must group all clips of a subject together.

## Management architecture

Use one adapter per source, immutable local raw data, a canonical manifest and deterministic versioned split files. Prefer references to original video/label files rather than duplicating large videos; cache processed crops and signals only when needed. Distinguish raw reference waveforms from device HR summaries and from pseudo-labels. Keep original timebases and explicit alignment provenance.

Canonical manifest fields (conceptual, no code):

| Group | Fields |
|---|---|
| Identity | dataset_id, dataset_version, pseudonymous subject_id, session_id, recording_id, parent_recording_id |
| Video | path, format, codec, RGB channel order, width, height, nominal fps, frame timestamp path, timebase, camera model |
| Reference | optional HR, PPG, ECG, SpO₂, SBP, DBP paths; per-label units, device, timestamps, sampling rate, valid intervals, provenance and quality |
| Conditions | lux, lighting type, exposure/white balance if available, pose/motion, skin-tone scheme and value, age band, occlusion, constraints, measured vs simulated |
| Governance | license/access class, consent/ethics record reference (private), allowed use, data version |
| Evaluation | split, split version, label availability flags, exclusion reasons and QC status |

Official `params` export needs camera resolution, frame rate, lux, camera-to-subject distance, Fitzpatrick type, age and applied constraints: record these at capture for own data and mark them unknown (never guessed) for public data. The organizer's recommended naming `Subject{ID}_{SkinTone}_{Condition}_{Parameter}.ext` and folders `/Dataset/Controlled/`, `/Hospital/`, `/LowLight/` are export/collection conventions; the canonical manifest remains the internal source of truth.

Missing labels remain null/masked. Do not infer demographic categories from appearance. Keep any identifying mapping separate and access-controlled. BP cuff readings are episodic; do not treat them as continuous waveform labels. If timing offsets cannot be established, mark unsupported rather than silently aligning by index.

## Processing order

1. Verify legal access, integrity and source metadata; inventory original recordings and reference formats.
2. Adapt into canonical manifest; verify RGB decoding, actual sampling, timestamps, units and reference quality. Record transformations and alignment uncertainty.
3. Deduplicate and group by participant and original recording across sources where permitted. Respect official splits. Freeze subject-disjoint train/validation/test and external holdout definitions before generating windows or augmentations.
4. Reuse shared frontend for training and evaluation, with versioned configuration and cached artifacts. No fitted transformation may see test data.
5. Generate training windows with valid reference targets and masks. Apply training-only physiology-preserving augmentation; time transforms affect video and reference consistently. Real dark lighting and skin diversity are not replaced by synthetic brightness changes.
6. Train with balanced source/subject sampling. Use PPG supervision only when genuine aligned waveform exists; use separate HR-only objective or exclude as appropriate.
7. Select on validation, freeze weights and thresholds. Evaluate on held-out subjects and an unseen dataset; report source-specific, pooled and constraint-stratified metrics, sample counts and failures.

### Combining datasets (organizer SRMC, UBFC-rPPG, AiPEX)

All three may be combined; the official document allows any similar public dataset. Before use, record each dataset's licence, citation and terms, and document every dataset in the report.

- **Round 1 has no trained model.** GREEN/POS/CHROM are fixed. Combining datasets means tuning the few chosen settings (quality thresholds, window length, ROI choice) on a balanced mix of datasets, then testing on each one. Training on combined data matters later, for neural models.
- **Subject-disjoint splits within each dataset.** Freeze them before tuning. The organizer set is the primary target, and its test subjects are never used for tuning.
- **Report per dataset first, then pooled.** A pooled number is never shown alone, so that failure on one source (for example darker skin tones in AiPEX) stays visible.
- **Leave-one-dataset-out.** Tune on two datasets and test on the third, rotating through all three. This is the generalisation evidence.
- **Balance the sources when tuning.** Weight or sample per dataset so the largest source does not dominate.
- **Match the label level.** Labels differ by dataset:

| Dataset | Reference available | Evaluation level |
|---|---|---|
| UBFC-rPPG | PPG waveform + HR time series (Annexure 1) | Per-window HR and per-video mean HR; waveform checks |
| AiPEX rPPG biases | Mean HR per video only (Annexure 1) | Per-video mean HR only |
| Organizer SRMC | Not yet received | Decide once references arrive |

Every dataset is evaluated on per-video mean HR; per-window metrics only where a time-resolved reference exists.

Suggested starting within-dataset split 70/15/15 by subject if sample size permits; use grouped CV for small sets. Example cross-dataset test: train UBFC/PURE, hold out MMPD (if untouched); multi-source training may instead reserve independent competition/local recordings. Never use the same holdout for tuning and final reporting. Track synthetic descendants with parent ID; do not split them separately. Constraint-degraded clips (C1/C4/C5/C7 official recipes) are derived records: `measured_vs_simulated = simulated`, parent recording ID, recipe name and parameters, and the parent's split.

## Storage policy

`datasets/raw/` and `datasets/processed/` are ignored local storage; `datasets/manifests/` and `datasets/splits/` may contain only sanitized, shareable metadata. Restricted manifests and all human data stay outside Git. Do not publish restricted data in submissions beyond what licenses/consent and organizer rules permit. `submissions/` is a separate export staging area, not the canonical dataset. Use data versions and hashes for reproducibility. No actual dataset included in this starter.
