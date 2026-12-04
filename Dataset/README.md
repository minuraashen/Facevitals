# Dataset/ — organizer dataset (Sri Ramachandra)

This folder follows the **rule book §3, "Recommended File Naming and Folder Structure"** and the training slide "Dataset file naming". Don't add, rename or reorganise folders here without checking those rules first.

> **Rule book §3:** *"Convention: `Subject{ID}_{SkinTone}_{Condition}_{Parameter}.ext` — e.g., `Subject014_TypeV_LowLight_HR.csv`. Condition tags: Controlled, Hospital, LowLight, LowRes, as applicable to the constraints addressed. Suggested top-level folders: `/Dataset/Controlled/`, `/Dataset/Hospital/`, `/Dataset/LowLight/`, mirroring the controlled-vs-hospital split used in our pilot study. Each subject record should log: raw video, extracted ROI frames, reference-instrument readings for all three parameters, ambient illuminance (lux), Von Luschan/Fitzpatrick skin-tone classification, and self-reported age band."*

## What the organizer sent (1 Dec 2026)

The data came as two Drive sets, confirmed by the ground truth:

| Set | Meaning |
|---|---|
| `SRMC_N` | **Normal** subjects |
| `SRMC_AB` | **Abnormal** subjects |

Normal vs Abnormal is a **subject group**, not a recording condition, and the naming rule has no field for it. So it does **not** become a folder here. It goes in the `group` column of `subjects_manifest.csv`. Results are reported for N and AB separately as well as combined, and each subject stays within a single data split.

### Inspection of `SRMC_N` (1 Dec 2026)

**Download layout:** the three folders `SRMC_N-20261201T015353Z-1-001/-002/-003` are Google Drive's ~2 GB **parts of one folder**, with no duplicates. Together they hold **197 videos from 103 subjects** (`S_N1` to `S_N103`), 5.2 GB.

**Organizer file naming:** `S_N{ID}_[{Light}_]{Protocol}.ext`.

| Organizer tag | Meaning |
|---|---|
| `Light` | `Bright` / `Med` / `Dim`, only on task videos |
| `Protocol` | `Resting`, `Task1` (walking), `Task2`, `Task3` |

**Recording groups (from the ground truth):**

| Group | Videos | Subjects | Lighting |
|---|---|---|---|
| Ward patients resting | 41 | Ward patients with normal vitals | No lighting tag |
| Ward patients after walking | 5 | Ward patients | No lighting tag |
| Volunteers resting | 37 | Volunteers (ward "Not Applicable") | No lighting tag |
| Volunteers, tasks 1–3 | 114 | Volunteers | Dim 48, Med 45, Bright 21 |

**Ground truth:**
- `PatientDetails_Normal.xlsx` has sheets `Normal` (194 rows), `Abnormal` (101 rows), and a hidden `Copy of Normal`. The hidden sheet is an older 46-row draft using `SRMC_N…` IDs; **ignore it**.
- The two `.csv` files are exports of the `Normal` and `Abnormal` sheets.
- There is **one spot reading per video** (`SpO2`, `BP-SYS`, `BP-DIA`, `TEMP(F)`, `PR` = pulse rate), not a time series.
- Skin tone is `Fair` / `Medium Fair` / `Dark`.

**Matching:**
- All 194 Normal ground-truth rows match a video exactly.
- **`S_N43_Dim_Task1/2/3` have no ground-truth row**. Exclude them from evaluation.

**Video formats (mixed devices):**
- 1920×1080 or 1920×1440 HEVC `.MOV` at ~30 fps (all Bright and Med videos);
- 848×480 H.264 `.mp4` at 20 or 30 fps;
- a few 720p and odd-sized videos (e.g. 1088×1296);
- one 240 fps slow-motion clip.

Durations run from 5 s to 41 s (median 31 s). Bitrates run from 1.4 to 85 Mbps (median 7.9 Mbps), all well above C5's 500 kbps. 19 clips are shorter than 20 s.

### Inspection of `SRMC_AB` (added 1 Dec 2026)

**Download layout:** `SRMC_AB-20261201T053253Z-1-001/-002/-003`, again Drive parts of one folder (`SRMC_AB/`). Together they hold **99 videos from 99 subjects** (`S_AB1` … `S_AB101`), 5.9 GB. All are **resting** clips of ward patients, 30–35 s long.

**Ground truth:** the `Abnormal` sheet has 101 rows. 99 match a video exactly. `S_AB27_Task1` and `S_AB37_Resting` have no video (`has_video = 0`).

**Who:**
- wards: General 46, HDU 30, ICU 19, Resp/TB 4;
- 52 female / 47 male, age 10–88 (median 56);
- skin tone: Medium Fair 62, Dark 33, Fair 4.

**Readings:** wider than in SRMC_N.
- PR 40–131 bpm (median 83; 2 below 50, 5 above 110);
- **SpO₂ 74–100 %** (median 95). These are real desaturations, valuable for Round 2;
- systolic BP 84–174 mmHg.

**Video formats:**
- 1920×1080 / 1920×1440 HEVC (48);
- 1920×1080 or 1080×1920 H.264 (24);
- **2160×3840 HEVC 4K (13)**, the heaviest to decode;
- 848×480 H.264 (12).

26 clips carry 90° rotation metadata; OpenCV applies it, and the front end retries other rotations if no face is found.

**Privacy:** the sheets contain **patient names and diagnoses**. They must never be committed, shared or copied into submission files. Our manifest keeps only the ID and the vitals.

## Layout (organised 1 Dec 2026 by `tools/organize_dataset.py`)

```
Dataset/
  Controlled/   103 videos  ← volunteers: Bright + Med tasks (66) and resting clips (37, light assumed)
  Hospital/     145 videos  ← ward patients: SRMC_N resting (41) and walking (5); SRMC_AB resting (99)
  LowLight/      48 videos  ← volunteers: Dim tasks (≈ 200 lux, so NOT C1 ≤ 50 lux data), incl. 3 without ground truth
  subjects_manifest.csv     ← one row per video / ground-truth row, de-identified (generated)
  move_log.csv              ← every move (old → new path), used by --undo (generated)
  PatientDetails_Normal.xlsx, *.csv  ← organizer ground truth, untouched (contains names, never share)
```

**Condition rules used by the script:**
- ward patient → `Hospital`;
- otherwise `Dim` → `LowLight`;
- `Bright` / `Med` → `Controlled`;
- no light tag → `Controlled`, with `light_assumed = 1`.

The exact light level stays in the `light` column.

**Other placement rules:**
- Public datasets do **not** go here. They go in [`../Public_Datasets/`](../Public_Datasets/README.md).
- `LowRes` is a valid condition tag, but there is no `LowRes/` folder: the organizer data has no real low-resolution recordings. Our C4 and C5 versions are **simulated in code** from the raw videos (training slide: bicubic downscaling; H.264 at ≤ 500 kbps, ≤ 10 fps). Nothing degraded is stored in `Dataset/`.
- Videos are never converted or re-encoded here. "Raw" means unedited by us.

## File naming (decision of 1 Dec 2026)

**Files keep the organizer's names** (`S_N45_Dim_Task2.MOV`) inside the rule folders.
- The rule-book pattern `Subject{ID}_{SkinTone}_{Condition}_{Parameter}` is only *recommended* for datasets. It has no task field, so one subject's three tasks would clash.
- The ground truth (and probably the private test set) uses the organizer IDs.
- Everything the pattern needs is in the manifest:
  - `subject_id` (`N045`);
  - `skin_tone` (`Fair` / `MediumFair` / `Dark`, the organizer's 3-level scale; no Fitzpatrick mapping is invented);
  - `condition`;
  - the parameters.
- Where rule-style names are needed (e.g. the submission's per-subject folders such as `SubjectN045_Fair_LowLight/`), they are **generated from the manifest**, never typed by hand.

## `subjects_manifest.csv`

It is generated from the ground-truth CSVs and the video files. **Never edit it by hand. Rerun the script instead.**

| Columns | Content |
|---|---|
| `video_id`, `file_name`, `path` | Canonical ID (spaces removed), real filename, path relative to `Dataset/` |
| `has_video`, `has_gt` | Whether a video exists and whether a ground-truth row exists |
| `group`, `subject_id`, `split_group` | `N`/`AB`; e.g. `N045`. **Use `split_group` for subject-independent splits.** Subjects that look like the same person share one. |
| `condition`, `light`, `light_assumed` | `Controlled`/`Hospital`/`LowLight`; `Bright`/`Med`/`Dim`/empty; 1 if the light was assumed |
| `task`, `task_desc` | `Resting`/`Task1`–`Task3`. The descriptions (brisk walk, staircase, sit-ups) follow the training slide's pilot protocol; the ground truth only confirms Task1 = walking. |
| `skin_tone`, `skin_tone_subject` | As written on that row; the subject's majority value |
| `sex`, `age`, `age_band`, `height_cm`, `weight_kg` | Demographics (age band as the rule book asks) |
| `spo2`, `bp_sys`, `bp_dia`, `temp_f`, `pr_bpm` | **Reference readings**: one spot value per video. `pr_bpm` is the HR reference. |
| `ward_type`, `ward_raw` | `General`/`HDU`/`ICU`/`Resp/TB`/`None (volunteer)`; original text |
| `vitiligo` | 1 for the vitiligo subject (C2-relevant) |
| `lux` | **Empty**: no per-clip lux in the organizer data. Training session (docs/11 §4): Dim ≈ 200, Med ≈ 1000+, Bright ≈ 2000+ lux (approximate; untagged clips unknown) |
| `width` … `bitrate_kbps` | Video metadata read with OpenCV (resolution, fps, frames, duration, codec, rotation, size, bitrate), `short_clip` = under 20 s |
| `split` | Left empty here. The frozen subject-independent splits live in `config/splits_round1.csv` (per `split_group`; made by `tools/make_splits.py`) |
| `notes` | Data-quality flags (below) |

The manifest leaves out NAME, HEALTH ISSUES (diagnoses) and the Drive links. A check after generation found no name, diagnosis or link in it.

## Data-quality findings (flagged in `notes`)

| Finding | Videos | Handling |
|---|---|---|
| `S_N43_Dim_Task1/2/3` have no ground-truth row | 3 | Kept in `LowLight/`, `has_gt = 0`, **excluded from evaluation** |
| `S_AB27_Task1`, `S_AB37_Resting` have a ground-truth row but no video | 2 | Manifest rows with `has_video = 0` |
| 26 SRMC_AB clips have rotation metadata 90° (portrait phone) | 26 | OpenCV applies it; the face-finding rotation retry covers any mismatch |
| 13 SRMC_AB clips are 4K HEVC | 13 | Decoded at full resolution; constraint branches start from a 1280 px copy |
| `N074` and `N092`: same name, age and sex, different readings | 2 | Possibly the same person, so they share `split_group = N074` |
| `S_N50_Dim_Task3`: the name differs from N050's other 5 rows | 1 | Probably a data-entry error; kept as N050 (ask the organizer if it matters) |
| `N060`, `N061`: skin tone differs across their 3 rows (Fair vs Medium Fair) | 6 | Row value kept; `skin_tone_subject` = majority |
| `S_N52_Med_Task1`, `S_N96_Resting`: rotation metadata 180° | 2 | Check the frames are upright before processing |
| One clip at 240 fps (slow motion) | 1 | Resample, or treat carefully |
| One temperature below 93 °F | 1 | Probably a surface reading; temperature isn't scored |
| 37 volunteer resting clips have no light tag | 37 | Placed in `Controlled` by assumption (`light_assumed = 1`) |
| 19 clips shorter than 20 s (shortest 5 s) | 19 | `short_clip = 1`; HR from very short clips is less reliable |
| The `Abnormal` sheet's side summary says "Total patients 86", but the sheet has 101 rows / 99 subjects | – | The summary block is stale; the script ignores it |

## Adding `SRMC_AB` (or any new or corrected data)

1. Extract the Drive zip(s) anywhere inside `Dataset/` (e.g. `Dataset/SRMC_AB-…-001/`). Leave the parts as they are.
2. If the organizer sends a new ground-truth sheet, export each sheet to CSV with the same filenames (or replace the existing ones).
3. Run `python tools/organize_dataset.py` (dry run) and read the summary and any ERRORS.
4. Run `python tools/organize_dataset.py --apply`. Videos move into the condition folders, the manifest is rebuilt and empty download folders are removed.
5. If needed, `python tools/organize_dataset.py --undo` moves everything back using `move_log.csv`.

Keep the original Drive zips **outside the repo** as an untouched backup.

## Git and ethics
- Everything in here except this README and the `.gitkeep` files is **git-ignored**.
- The organizer data is covered by the copyright/legal agreement and ethical clearance IEC/23/FEB/177/08. **Never push it to any remote or share it outside the team.**
