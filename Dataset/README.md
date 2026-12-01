# Dataset/ — organizer dataset (Sri Ramachandra)

This folder follows the **rule book §3, "Recommended File Naming and Folder Structure"** and the training slide "Dataset file naming". Don't add, rename or reorganise folders here without checking those rules first.

> **Rule book §3:** *"Convention: `Subject{ID}_{SkinTone}_{Condition}_{Parameter}.ext` — e.g., `Subject014_TypeV_LowLight_HR.csv`. Condition tags: Controlled, Hospital, LowLight, LowRes, as applicable to the constraints addressed. Suggested top-level folders: `/Dataset/Controlled/`, `/Dataset/Hospital/`, `/Dataset/LowLight/`, mirroring the controlled-vs-hospital split used in our pilot study. Each subject record should log: raw video, extracted ROI frames, reference-instrument readings for all three parameters, ambient illuminance (lux), Von Luschan/Fitzpatrick skin-tone classification, and self-reported age band."*

## Layout

```
Dataset/
  Controlled/   ← recordings in the controlled lighting setup
  Hospital/     ← recordings made in the hospital setting
  LowLight/     ← recordings in the low-light setup (real C1 data)
```

- Public datasets do **not** go here. They go in [`../Public_Datasets/`](../Public_Datasets/README.md).
- `LowRes` is a valid condition tag, but there is no `LowRes/` folder, because the organizer data has no real low-resolution recordings. Our C4 and C5 versions are **simulated in code** from the raw videos (training slide: bicubic downscaling; H.264 at ≤ 500 kbps, ≤ 10 fps). Nothing degraded is stored in `Dataset/`.

## File naming, once everything is in place

`Subject{ID}_{SkinTone}_{Condition}_{Parameter}.ext`

| Field | Values we use | Note |
|---|---|---|
| `ID` | The organizer's participant ID, zero-padded like the rule example (`014`) | 1,909 participants is more than 3 digits allow. Use the width the organizer uses and keep it fixed. |
| `SkinTone` | `TypeI` … `TypeVI` (Fitzpatrick, as in `TypeV`) | The organizer classifies with Von Luschan; keep the mapping in the manifest |
| `Condition` | `Controlled`, `Hospital`, `LowLight` | Must match the folder the file is in |
| `Parameter` | `Video`, `HR`, `SpO2`, `BP`, `Temp` | Only `HR` appears in the rules; the others extend the same pattern |
| ROI frames | Folder `Subject014_TypeV_LowLight_ROI/` | Written by our pipeline later, not by hand |

Example: `LowLight/Subject014_TypeV_LowLight_Video.mp4`, `LowLight/Subject014_TypeV_LowLight_HR.csv`.

The per-subject metadata the rule asks for (lux, skin tone in Von Luschan and Fitzpatrick, age band, task, original filename) goes in **one manifest**, `Dataset/subjects_manifest.csv`. A script will create it, so it isn't written by hand.

## How to place the data **now** (ground truth arrives this evening)

1. Keep the original download (zip or archive) **outside the repo** as an untouched backup.
2. Copy each raw video into the condition folder it belongs to (`Controlled/`, `Hospital/` or `LowLight/`), with **original filenames unchanged** for now.
3. If the organizer files already follow `Subject{ID}_{SkinTone}_{Condition}_…`, keep them as they are.
4. Don't convert or re-encode the videos. "Raw" means unedited by us.
5. Once the ground truth arrives, one rename script will apply the convention to videos and ground truth together and record every old→new name in `subjects_manifest.csv`. That keeps every file traceable to the organizer's original.
6. If the organizer's lighting categories aren't exactly Controlled / Hospital / Low Light, or the task types (brisk walk, staircase, sit-ups) are separate videos, **stop and check** before renaming. The convention has no task field, so the task will go in the manifest.

## Git and ethics
- Everything in here except this README and the `.gitkeep` files is **git-ignored**.
- The organizer data is covered by the copyright/legal agreement and ethical clearance IEC/23/FEB/177/08. **Never push it to any remote or share it outside the team.**
