# Unified dataset design

## Sources and access

The competition document states that the organizer dataset is available through a copyright/legal agreement; contact the primary organizer. Its pilot ethics reference is Sri Ramachandra IEC/23/FEB/177/08. Actual released files and field coverage have not been inspected. Own recordings require appropriate IRB approval and informed consent before acquisition; document authorization and retention rules. The official Annexure 1 lists UBFC-rPPG and AiPEX rPPG biases. Public availability does not imply unrestricted redistribution.

| Dataset candidate | Intended role | Labels / caution | Access starting point |
|---|---|---|---|
| Organizer dataset | Target domain, constraint evaluation | Inspect HR, PPG/ECG, SpO₂, BP and metadata actually released; preserve designated test sets | Primary organizer, signed agreement |
| UBFC-rPPG | Initial HR waveform baseline | Annexure lists dataset 1 (8 videos, time/HR/SpO₂/PPG in XMP) and dataset 2 (42 videos, PPG/HR/time); verify each file and label quality | https://sites.google.com/view/ybenezeth/ubfcrppg |
| AiPEX rPPG biases | Skin-tone robustness | Annexure describes 88 videos from India and Sierra Leone, ROI regions (forehead 60×30, cheeks 25×25 px, cheeks named from the viewer's side) and mean HR CSV labels only, so HR evaluation but no waveform supervision; inspect identity grouping | https://github.com/AiPEX-Lab/rppg_biases |
| PURE | Motion experiments | Candidate HR/PPG; inspect original metadata and terms | https://www.tu-ilmenau.de/ (search PURE pulse rate detection dataset) |
| MMPD | Mobile environment and demographic diversity | Candidate HR/PPG and condition metadata; verify fields and access | https://github.com/THU-CS-PI/MMPD_rPPG_dataset |
| COHFACE | Illumination robustness | Candidate HR/PPG; check usage terms and synchronization | https://www.idiap.ch/ (search COHFACE) |
| iBVP | Waveform learning and quality | Use RGB only for inference; verify annotations and terms | https://github.com/PhysiologicAILab/iBVP-Dataset |
| VIPL-HR | Larger scale candidate | Verify modalities, access and exact reference labels; no assumed BP/SpO₂ coverage | Original dataset publication and official access portal |
| Own data | Target gaps, Pi camera and real constraints | Approved clinical reference recordings only; no deliberate desaturation or unsafe BP manipulation | Local approved protocol |

This is a shortlist from our prior discussion and the supplied competition document, not a new verified public-dataset audit. Before downloading, inspect original papers/official access terms and inventory subject counts, age, skin-tone scheme, frame rate, resolution, camera, lighting spectrum/lux, motions, reference units and sampling rate. Mark unreported metadata unknown. No assumption that any dataset covers all three rounds.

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

Suggested starting within-dataset split 70/15/15 by subject if sample size permits; use grouped CV for small sets. Example cross-dataset test: train UBFC/PURE, hold out MMPD (if untouched); multi-source training may instead reserve independent competition/local recordings. Never use the same holdout for tuning and final reporting. Track synthetic descendants with parent ID; do not split them separately. Constraint-degraded clips (C1/C4/C5/C7 official recipes) are derived records: `measured_vs_simulated = simulated`, parent recording ID, recipe name and parameters, and the parent's split.

## Storage policy

`datasets/raw/` and `datasets/processed/` are ignored local storage; `datasets/manifests/` and `datasets/splits/` may contain only sanitized, shareable metadata. Restricted manifests and all human data stay outside Git. Do not publish restricted data in submissions beyond what licenses/consent and organizer rules permit. `submissions/` is a separate export staging area, not the canonical dataset. Use data versions and hashes for reproducibility. No actual dataset included in this starter.
