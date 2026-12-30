# Unified dataset design

## Sources and access

The competition document states that the organizer dataset is available through a copyright/legal agreement; contact the primary organizer. Its pilot ethics reference is Sri Ramachandra IEC/23/FEB/177/08. The 2026-12-01 release (Normal + Abnormal videos with ground-truth sheets) is inventoried below, with known issues and mitigation rules. Own recordings require appropriate IRB approval and informed consent before acquisition; document authorization and retention rules. The official Annexure 1 lists UBFC-rPPG and AiPEX rPPG biases. Public availability does not imply unrestricted redistribution.

| Dataset candidate | Intended role | Labels / caution | Access starting point |
|---|---|---|---|
| Organizer dataset (SRMC_N + SRMC_AB) | Target domain, constraint evaluation, real low-light (C1) | 296 videos; one PR/SpO₂/BP reading per clip (no time series); known issues and exclusion rules below; preserve designated test sets | Primary organizer, signed agreement; local copy `datasets/raw/FaceVitals/` |
| UBFC-rPPG | Initial HR waveform baseline | Annexure lists dataset 1 (8 videos, time/HR/SpO₂/PPG in XMP) and dataset 2 (42 videos, PPG/HR/time); verify each file and label quality | https://sites.google.com/view/ybenezeth/ubfcrppg |
| AiPEX rPPG biases | Skin-tone robustness (rPPG/HR stages only) | 88 subjects, ROI crop videos only (no full face); one mean HR per video; inventoried below | https://github.com/AiPEX-Lab/rppg_biases; local copy `datasets/raw/rppg_biases/` |
| PURE | Motion experiments | Candidate HR/PPG; inspect original metadata and terms | https://www.tu-ilmenau.de/ (search PURE pulse rate detection dataset) |
| MMPD | Mobile environment and demographic diversity | Candidate HR/PPG and condition metadata; verify fields and access | https://github.com/THU-CS-PI/MMPD_rPPG_dataset |
| COHFACE | Illumination robustness | Candidate HR/PPG; check usage terms and synchronization | https://www.idiap.ch/ (search COHFACE) |
| iBVP | Waveform learning and quality | Use RGB only for inference; verify annotations and terms | https://github.com/PhysiologicAILab/iBVP-Dataset |
| VIPL-HR | Larger scale candidate | Verify modalities, access and exact reference labels; no assumed BP/SpO₂ coverage | Original dataset publication and official access portal |
| Own data | Target gaps, Pi camera and real constraints | Approved clinical reference recordings only; no deliberate desaturation or unsafe BP manipulation | Local approved protocol |

This is a shortlist from our prior discussion and the supplied competition document, not a new verified public-dataset audit. Before downloading, inspect original papers/official access terms and inventory subject counts, age, skin-tone scheme, frame rate, resolution, camera, lighting spectrum/lux, motions, reference units and sampling rate. Mark unreported metadata unknown. No assumption that any dataset covers all three rounds.

## Organizer dataset (SRMC), release of 2026-12-01

Local, Git-ignored copy at `datasets/raw/FaceVitals/`. It has two parts, Normal (`SRMC_N`, `SRMC_N 2`, `SRMC_N 3`) and Abnormal (`SRMC_AB`, `SRMC_AB 2`, `SRMC_AB 3`), plus two ground-truth sheets. The matching `.zip` files and the superseded 2026-11-30 release (`old/`) were deleted on 2026-12-29, after a CRC-32 check that every video in them has an identical extracted copy. The Normal videos are identical, frame for frame, to the earlier release.

**Privacy.** The ground-truth sheets contain participant names and health issues. Adapters must drop the `NAME` and `HEALTH ISSUES` columns when loading. Never write those columns to manifests, logs or Git. Docs refer to subject IDs only.

### Videos (timing inventory 2026-12-01, `python -m facevitals.acquisition.inventory`)

| Item | Normal (`S_N*`) | Abnormal (`S_AB*`) |
|---|---|---|
| Clips / subjects | 197 / 103 | 99 / 99 |
| Total duration | 92 min | 51 min |
| Conditions | `Resting` 78; `Task1` (no light tag) 5; `{Bright,Med,Dim}_Task{1,2,3}` 114 | `Resting` 98 (one named `S_AB52_Vitiligo _Resting`, with a space; subject has vitiligo); `Task1` 1 |
| Per-clip duration | 5–41 s (median 31 s); 20 clips under 20 s | 30–35 s |
| Resolution | Mostly 1920×1080 and 848×480; a few portrait/odd sizes | 1920×1080, 1920×1440, 4K portrait 2160×3840 (14), portrait 1080×1920 (12), 848×480 (12) |
| Measured frame rate | ~30 fps 152; 15–25 fps 41; 60 fps 2; 240 fps 1 | ~30 fps 88; 15–25 fps 11 |
| Meets Task 1 baseline (≥1280×720 and ≥29.9 fps) | 128 | 86 |
| Read errors / broken timestamps | 0 | 0 |
| Gaps (dropped frame) | 1 clip (S_N75_Resting) | 1 clip (S_AB19_Resting) |
| Rotation metadata | 2 clips at 180° | 26 clips at 90° (portrait); the reader rotates them upright |

### Ground truth (`PatientDetails_Normal.xlsx - Normal.csv`, `... - Abnormal.csv`)

- There is one reading per clip: `PR` (pulse rate, the HR reference), `SpO2`, `BP-SYS`, `BP-DIA`, temperature. Static fields are gender, age, skin tone (Dark / Medium Fair / Fair), height, weight, protocol and ward.
- **There is no time series.** HR evaluation is therefore per-video (mean HR over the clip). A synchronized `reference_signal.csv` for the official export cannot be built from these sheets.
- PR ranges from 40 to 142 bpm. Mean PR rises with task: Resting 84, Task1 88, Task2 91, Task3 100. `PROTOCOL` says "Walking" for the untagged Task1 clips (S_N1, 4, 5, 6, 12; S_AB27, S_AB37). For all other clips it repeats the task name. **Task meaning (team information, 2026-12-01):** Task1 = walking, Task2 = climbing stairs, Task3 = push-ups. The videos were recorded **immediately after** the exercise, so subjects are not seen exercising, and HR is likely falling (recovering) during task clips. **The GT PR is most likely an average value; not confirmed** (interval and timing relative to the video unknown).
- The Abnormal sheet has no header on the gender column, calls the temperature column `TEM(F)`, and has five unnamed extra columns. A few rows hold numbers or text in those columns, and their meaning is unknown.
- The data includes children (S_N62, S_N103, S_AB22) and ward patients (ICU, HDU, general wards).

### Known issues and mitigation rules (until the organizer answers)

| # | Issue | Clips / IDs | Rule |
|---|---|---|---|
| 1 | Videos without a GT row | S_N43_Dim_Task1–3 | Exclude from evaluation |
| 2 | GT rows without a video | S_AB27_Task1, S_AB37_Resting | Drop the rows |
| 3 | Identical PR/SpO₂/BP for Dim and Med (probably copied) | S_N53 Dim & Med, Task1–3 | Exclude S_N53 Dim/Med from evaluation |
| 4 | Suspected slow-motion recording (240 fps) | S_N54_Med_Task1 | Exclude until confirmed |
| 5 | PR below the official HR band (42 bpm) | S_AB51_Resting (PR 40) | Exclude from in-band metrics; report separately |
| 6 | Possibly the same person under two IDs | S_AB11 & S_AB18 (very likely); S_N33 & S_AB12; S_N74 & S_N92 | Put each pair in the same split (conservative) |
| 7 | A different name on one row of a subject | S_N50_Dim_Task3 | Keep with S_N50; flag |
| 8 | Skin tone differs within a subject | S_N60 (Task3), S_N61 (Task1) | Use the subject's majority value (Medium Fair); flag |
| 9 | Same Drive link on two rows | S_N46_Bright_Task2, S_N46_Dim_Task2 | No effect (local files are distinct) |
| 10 | Implausible non-HR values | S_N53 Task2 BP 156/134; S_N102 temp 91 °F; S_N103 height 85 cm at age 9 | Keep for HR; flag for SpO₂/BP rounds |
| 11 | Clips shorter than 20 s | 20 Normal clips (list in the timing CSV) | Usable only with shorter windows; flag in the window comparison |
| 12 | Below the Task 1 baseline (resolution or fps) | 69 Normal, 13 Abnormal | Not used as baseline; usable for constraint studies |

Other notes: nine rows have a pulse pressure under 25 mmHg (possibly real). Ward labels are spelled inconsistently. Ten names appear under more than one ID; apart from the pairs in rule 6, ages differ widely, so these look like common names.

Open questions sent to the organizer: issues 1–3, 6–8 and 10; the lux values for Bright/Med/Dim; the unnamed Abnormal columns; whether a PR time series exists; and the data-collection protocol (IEC/23/FEB/177/08). (The meaning of Task1/2/3 is answered above.)

Further questions (2026-12-01), prompted by the HR diagnostic (`docs/archive/round1/ROUND1_WORKPLAN.md`: the same pipeline reaches MAE ~2 bpm on UBFC but ~12.5 on SRMC, no better than always predicting 84 bpm, and Resting clips fail as much as task clips):

- **Reference:** the PR device and whether it was worn during recording; whether GT is an average (over which interval, how computed) or a single reading (when, relative to the video); for task clips, the delay between the end of exercise and the video start, and video length; whether the per-second PR series or PPG waveform exists, even for a subset; for Resting clips, the rest time before recording and whether the reading was taken under the same conditions.
- **Video files:** phone models and camera apps; whether exposure / white balance were locked, and stabilisation, HDR, beauty or night modes used; whether the shared files are camera originals or re-encoded for sharing (they average ~0.15 bits/pixel) and whether originals can be shared; why formats vary (848×480 at 20 fps, 4K portrait, odd sizes).
- **Conditions:** light sources for Bright/Med/Dim (LED, fluorescent, daylight; lux; flicker); camera-to-face distance; whether subjects were asked to stay still and silent.
- **Evaluation:** how Round 1 HR is scored (one value per clip or per window; metrics) and how "no estimate / low quality" outputs are counted.

## AiPEX rPPG biases (inventory 2026-12-01)

Local, Git-ignored clone at `datasets/raw/rppg_biases/` (it is the GitHub repository, including its own `.git`). The repository is MIT-licensed, and its README says participants consented to public sharing of de-identified data. Cite Dasari et al., *npj Digital Medicine* 4, 2021 (doi:10.1038/s41746-021-00462-z).

| Item | Observed |
|---|---|
| Content | 88 subjects (India 44, Sierra Leone 44). Each has **three ROI crop videos**: forehead, left cheek, right cheek. Cheeks are named from the viewer's side, so the adapter must swap them to the subject's side (`RoiId`). |
| Video | 264 AVI files (MPEG-4 Part 2), 200×200 pixels (crops of 60×30 and 25×25 px, upscaled), constant 15 fps |
| Duration | 27 s – 11.7 min (median 7.7 min); the three ROIs of a video always have equal frame counts |
| Ground truth | `Ground_Truth/{India,Sierra_Leone}_GT.csv`: **one mean HR per video** (Masimo pulse oximeter). Narrow range: India 66–86 bpm, Sierra Leone 69–93 bpm. All rows match a video. |
| Demographics | Country only (from the folder). No per-video gender, age or skin-tone labels. `Results_Final_Main.csv` holds the paper's results grouped by sex, not linked to video IDs. |
| Read errors / gaps | 0 / 0 |
| Crop content (rough YCrCb check, 5 frames per clip; organizer thresholds Cr 133–180, Cb 77–135) | 232 of 264 crops look like skin; 14 too dark (e.g. hair); 15 mixed; 3 not skin (e.g. cloth). All 88 videos have at least one skin-like ROI. Per-clip results: `outputs/manifests/aipex_rppg_biases_skin_check.csv` |
| Signal quality | Frame-to-frame changes are 5–15 levels in green, about 10× a typical pulse amplitude (compression and crop jitter) |

Use and limits:

- **Usable** for the `rppg` → `signal` → `vitals` part of the pipeline on real skin of Indian and Sierra Leonean subjects. The ROI mean is computed directly from each crop; the face detection, landmark and ROI steps are bypassed.
- **Not usable** for the face frontend (detection, tracking, landmarks), C3, C7 or C4, because there are no full frames.
- Evaluate on per-video mean HR only: average our windowed estimates over the whole clip. Weight results by video, not by duration, because durations vary 25-fold.
- Rules:
  - Exclude ROI crops flagged too dark or not skin.
  - Keep a video if at least one ROI passes.
  - Report per country.
  - The skin check is rough. Replace it with the `quality` module's image checks once they exist.
- Results are not directly comparable with the full-face pipeline. Report them in a separate table.
- Identity: the README gives no subject-to-video mapping beyond one video per subject. Treat each video as one subject.

## UBFC-rPPG (inventory 2026-12-01)

Local copy: `datasets/raw/UBFC/` (adapter `facevitals.datasets.ubfc`). Cite Bobbia et al., Pattern Recognit. Lett. 2019. Use follows the terms on the dataset site.

**Partial download.** The 20.4 GB `UBFC_DATASET.zip` was truncated during download; its central directory was missing. Complete entries were recovered by CRC-32 check, and the zip and the cut-off `subject10` were deleted. **Present:** `Agreement.xlsx`, all of DATASET_1 (8 videos), and 11 DATASET_2 subjects (1, 10–18, 20). These came from a second download, `DATASET_2.zip`, which was also cut off at about 20 GB; it was recovered the same way and deleted. Both downloads stopping at about 20 GB suggests a download limit, so download the rest of DATASET_2 (subject22 onward) a few folders at a time.

**Reference dropouts.** In subjects 11, 18 and 20 the HR series falls to 1–8 bpm in continuous stretches: 20.6 %, 12.3 % and **51.1 %** of the samples (subject11 36.5–50.4 s, subject18 48.8–57.1 s, subject20 16.9–54.9 s). These clips are flagged `hr_series_out_of_band_samples`, and the manifest median uses in-band samples only. **The windowed evaluation must skip windows that overlap a dropout**, not score them.

| Part | Files | Video | Reference |
|---|---|---|---|
| DATASET_1 | `<name>/vid.avi`, `gtdump.xmp` (7 numbered + `after-exercise`) | raw 640×480, 28.67 fps (after-exercise 28.64), 42.7–117.6 s | CSV `time_ms, HR, SpO₂, PPG` at about 62.5 Hz on its own clock; span matches the video within 0.1 s |
| DATASET_2 | `subject<N>/vid.avi`, `ground_truth.txt` | raw 640×480, 29.26 fps (subject1: 1547 frames, 52.8 s) | 3 rows `PPG / HR / time_s`, **one sample per frame** |

Findings and rules:

- **Container timing is synthetic.** The AVI timestamps are perfectly regular: 34.88 ms for DATASET_1, 34.17 ms for subject1. But the DATASET_2 time row shows that real capture was irregular: subject1 has a 0 ms step and a 223 ms gap. Frame *i* pairs with reference sample *i*. The real capture times are only in the reference file, so clips get the flag `reference_time_irregular`. How to use those times is decided in the reference-alignment task. Never treat the AVI rate as proof of uniform sampling.
- **Consent table** (`Agreement.xlsx`, Subject 1–49: image consent / sharing consent).
  - Sharing "NO" → exclude `no_share_consent`.
  - Image consent missing or "NO" → flag `no_image_consent` (subject 27).
  - The numbering appears to be DATASET_2's: the 7 subjects without consent or data (2, 6, 7, 19, 21, 28, 29) leave exactly 42. That is an inference, so DATASET_1 clips are flagged `consent_unknown`.
  - **Never show frames from `no_image_consent` or `consent_unknown` clips** in slides, reports or the website.
- **Identity.** DATASET_1 subjects are not identified, and `after-exercise` may be one of them, so all of DATASET_1 is **one split group** (`identity_unknown`). Overlap between DATASET_1 and DATASET_2 people is unknown.
- `hr_bpm` in the manifest is the median of the device HR stream within 42–180 bpm, as a summary only. Evaluation uses the series through `load_ubfc_reference()`. Values out of band are flagged.
- **No `ubfc_v1` split yet:** wait until the rest of DATASET_2 has been downloaded.

## Multi-person content (scan 2026-12-01)

All 296 SRMC clips and 19 UBFC clips scanned at 1 frame/s with MediaPipe and YuNet (counts only, `outputs/benchmarks/multiface_scan/`). **No clip in which both detectors see two faces**; UBFC: no 2-face frame at all. SRMC: MediaPipe saw 2 faces in 23 of 8747 sampled frames across 7 clips (second-face scores 0.52–0.83, at most 4 s in a row: S_N89_Resting 10 of 21 samples), YuNet in 12 frames of one clip (S_AB3_Resting, second box 40× the face area, a false detection). AiPEX has no face videos (pre-cropped ROI patches), so it cannot contain bystanders. Checked by eye (2026-12-01): **S_AB39_Resting and S_AB3_Resting contain other people in the background** (further from the camera than the patient; MediaPipe detects them correctly, intermittently: 94 and 10 of 943/917 frames with two faces). S_N89_Resting has one face (MediaPipe duplicates). These two clips are the only real multi-person content and are used as real C3 checks (patient large and near, bystanders small and static); none of the datasets has a bystander near the camera, crossing or walking in. That case is covered only by simulated composites; a real test needs a new consented recording (approval required first).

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
| AiPEX rPPG biases | Mean HR per whole video (Masimo) | Per-video mean HR only; rPPG/HR stages only (ROI crops) |
| Organizer SRMC | One PR reading per clip | Per-video HR only |

Every dataset is evaluated on per-video mean HR; per-window metrics only where a time-resolved reference exists.

Suggested starting within-dataset split 70/15/15 by subject if sample size permits; use grouped CV for small sets. Example cross-dataset test: train UBFC/PURE, hold out MMPD (if untouched); multi-source training may instead reserve independent competition/local recordings. Never use the same holdout for tuning and final reporting. Track synthetic descendants with parent ID; do not split them separately. Constraint-degraded clips (C1/C4/C5/C7 official recipes) are derived records: `measured_vs_simulated = simulated`, parent recording ID, recipe name and parameters, and the parent's split.

## Storage policy

`datasets/raw/` and `datasets/processed/` are ignored local storage. `datasets/manifests/` is also ignored: the manifest holds clinical reference values per pseudonymous subject, so each teammate rebuilds it locally. `datasets/splits/` is shared in Git. Split files hold only group/subject IDs, split names and aggregated per-stratum counts. Restricted manifests and all human data stay outside Git.

Rebuild the manifest and create splits (`conda activate myenv`; timing CSVs from `python -m facevitals.acquisition.inventory`):

```
python -m facevitals.datasets.manifest \
    --srmc datasets/raw/FaceVitals --srmc-timing outputs/manifests/organizer_srmc_v2_timing.csv \
    --aipex datasets/raw/rppg_biases --aipex-timing outputs/manifests/aipex_rppg_biases_timing.csv \
    --out datasets/manifests/manifest.csv
python -m facevitals.datasets.splits --manifest datasets/manifests/manifest.csv --dataset srmc --version v1
```

Per-clip SRMC rules live in `configs/datasets/srmc_rules.yaml` (`rules_version`). Split files are frozen: the CLI refuses to overwrite them, so any change needs a new version. Every subject group has a split, including groups whose clips are currently excluded, so a later fix does not reshuffle the split. Do not publish restricted data in submissions beyond what licenses/consent and organizer rules permit. `submissions/` is a separate export staging area, not the canonical dataset. Use data versions and hashes for reproducibility. No actual dataset included in this starter.
