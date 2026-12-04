# 04 — Submission Format (naming, files, folders)

"Strict adherence to the naming and folder structure is required for **automated and subjective evaluation**."
Organizer Q&A: format everything properly and put it all in **one submission file**, following naming and folder structure exactly.
Python pipelines are allowed — **keep the same file names and structure** (i.e. still produce the equivalent of `process_round1` and the `.mat`).

All work goes through the **official SPS registration & submission platform** (https://www2.securecms.com/SPCup/SPCRegistration.asp). Only work submitted there is considered.

Every submission: **technical report in IEEE conference paper format** (methodology + results) + **programs/code**. Per organizer Q&A: **report, code, PPT and demo video for every round** (updates to be posted on the FaceVitals web page).

---

## File naming convention
`RoundX_Condition_Constraint.mat`
- **RoundX**: round number
  - Round 1 – Controlled/Uncontrolled-Environment HR Extraction
  - Round 2 – Two-Parameter Extraction (HR + SpO₂)
  - Round 3 – Full three-parameter system with clinical validation (HR + SpO₂ + BP)
- **Condition**: recording condition — e.g. `Baseline`, `LowLight`, `LowResolution`, `LowBandwidth`
- **Constraint**: tag from Section 2 — e.g. `C1`, `C4`, `C7`, or **`None`** for the unconstrained baseline
- Examples: `Round1_Baseline_None.mat`, `Round2_LowLight_C1.mat`

## Files to be submitted
### Round 1 — Baseline Heart Rate
- `Round1_Baseline_None.mat` — facial video and reference HR at baseline conditions
- `process_round1.m` — MATLAB/Python script implementing the processing pipeline
- Corresponding files:
  - `target_video.mp4` — raw facial video
  - `reference_signal.csv` — synchronized ground-truth HR (pulse oximeter/ECG)
  - `processed_output.csv` — estimated HR output from the implemented algorithm

### Round 2 — HR + SpO₂
- `Round2_[Condition]_[Constraint].mat` — facial video and reference HR/SpO₂ under the tested condition
- `process_round2.m` — processing script
- Corresponding files as above, **extended with SpO₂ reference and output channels**

### Round 3 — Full three-parameter system
- **Real-time processing code (deployable pipeline)**
- `target_video.mp4` (**or live stream log**)
- `reference_signal.csv` — HR, SpO₂, BP ground truth
- `processed_output.csv` — real-time estimated output for all three parameters
- `benchmark_comparison.csv` — comparison against the standard dataset / clinical reference device

## `.mat` contents (Tasks/Rounds 1 and 2)
Each `.mat` must contain:
| Variable | Contents |
|---|---|
| `facial_video` | Raw RGB video frames of the subject |
| `roi_data` | Extracted facial ROI coordinates/masks (forehead, cheeks) |
| `reference_signal` | Ground-truth physiological signal(s) for the round |
| `processed_signal` | Output of our extraction algorithm |
| `metrics` | Evaluation results (MAE, RMSE, Pearson r, Bland–Altman limits) |
| `params` | Metadata: camera resolution, frame rate, illuminance (lux), camera-to-subject distance, subject Fitzpatrick skin type, subject age, which constraint(s) from Section 2 were applied |

Python: write with `scipy.io.savemat(path, {...}, do_compression=True)`; for videos > 2 GB use `hdf5storage` (v7.3). A full raw video as a 4-D uint8 array is large — expect file-size issues; see [10](10_ambiguities_open_questions.md).

## Directory structure (as specified)
```
/Round1_Baseline/
/Round2_HR_SpO2/
/Round3_Constrained/
/Round4_FullSystem_Clinical/
```
(Four folders despite three rounds — see [10](10_ambiguities_open_questions.md).)

## Notes
- **Video files must exactly match the signals/subject IDs stored in the corresponding `.mat` files.**
- All submitted data must comply with ethical clearance conditions for participant-collected data (documented consent + institutional ethical approval).
- **Each subject (Sub 1, Sub 2, …) must give its own output.**

## Dataset (recordings) naming — separate from submission naming (§3)
`Subject{ID}_{SkinTone}_{Condition}_{Parameter}.ext` → e.g. `Subject014_TypeV_LowLight_HR.csv`
- Condition tags: `Controlled`, `Hospital`, `LowLight`, `LowRes` (as applicable)
- Suggested top-level folders: `/Dataset/Controlled/`, `/Dataset/Hospital/`, `/Dataset/LowLight/` (mirrors the pilot study's controlled-vs-hospital split)
- Each subject record should log: **raw video, extracted ROI frames, reference-instrument readings for all three parameters, ambient illuminance (lux), Von Luschan/Fitzpatrick skin-tone classification, self-reported age band**.

## Proposed package layout for us (Round 1)
```
Round1_Baseline/
  process_round1.py            # (+ process_round1.m wrapper if wanted)
  main.py                      # ONE main function that runs baseline + all constraints
  Round1_Baseline_None.mat
  Round1_LowLight_C1.mat       # one .mat per condition/constraint
  Round1_LowResolution_C4.mat
  Round1_LowBandwidth_C5.mat
  SubjectN045_Fair_LowLight/      target_video.mp4  reference_signal.csv  processed_output.csv   # folder named by the dataset pattern (see 10 #19), generated from Dataset/subjects_manifest.csv
  SubjectN012_MediumFair_Hospital/ ...                                                         # skin tone = organizer's 3-level scale (Fair / MediumFair / Dark)
  report.pdf  (IEEE conference format)
  slides.pptx
  demo_video.mp4
  dataset_docs/  (organizer self-attestation, public licences + citations, process screen recording)
```
