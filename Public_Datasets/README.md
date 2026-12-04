# Public_Datasets/ — public open-access datasets (Route 3)

The rule book §3 and the training slide say that for public datasets we must ***"respect each licence; cite the dataset and recordings used; screen-record your full process."*** The organizer Q&A adds: *"any dataset can be used"* (it names UBFC-rPPG, PURE, VIPL-HR and MCD-rPPG).

**Every dataset stays in its original folder structure and filenames, exactly as downloaded.**
- That keeps the licence terms and citations exact, because we can name the recordings we used.
- Standard loaders such as rPPG-Toolbox expect the original layout.
- The `Subject{ID}_{SkinTone}_{Condition}_{Parameter}` convention is for **recording** data and lives in [`../Dataset/`](../Dataset/README.md).
- If a public-dataset video ever has to go into the submission (still an open question to the organizer, see docs/10, question 2), it gets renamed then, through a mapping file, never by hand here.

Everything in this folder except READMEs and `.gitkeep` is **git-ignored**.

All access details below were checked on **1 Dec 2026** against each dataset's official page, the author's GitHub or Hugging Face account, or the paper's DOI in Crossref. Use only these official sources; several unofficial re-uploads exist (e.g. third-party Hugging Face copies of MCD-rPPG).

## Data strategy (revised 1 Dec 2026): the organizer dataset plus rPPG-biases only

The **organizer dataset is the primary data** for development, tuning and evaluation.
- About 5 GB of 25–50 MB clips of South Indian subjects, recorded under Controlled, Hospital and LowLight conditions.
- It has the HR, SpO₂ and BP references needed for all three rounds.
- It is the closest match to the organizers' private test set, most likely the same population and setup (our inference).

**rPPG-biases is the only public dataset in use.** It is the one public set closest to our population: Indian and Sierra Leonean subjects, listed in the rule book's Annexure 1. Public data never replaces organizer data for tuning or model selection.

| Folder | Role | Size | Access | Licence and terms |
|---|---|---|---|---|
| `rPPG-biases/` | Extra skin-tone-matched check of the **signal step** (POS / CHROM / GREEN on darker skin). Only forehead (60×30) and cheek (25×25) crops, smartphone 25 fps, about 120 s, with **one mean HR per video**. So it can't test face detection or ROI selection, and gives video-level error only. | **1.96 GB** (264 `.avi` = 88 subjects × 3 regions, in `Data/India/` and `Data/Sierra Leone/`; ground truth in `Ground_Truth/India_GT.csv` and `Sierra_Leone_GT.csv`). Use "Download ZIP", not `git clone`, which roughly doubles it. | GitHub repo https://github.com/AiPEX-Lab/rppg_biases | MIT; cite Dasari et al. 2021 |

**Checking that our implementation is correct, without UBFC.** rPPG-biases ships the authors' own results in `Results_Final_Main.csv` (POS, CHROM, DeepPhys and others). But they are grouped by country and gender, not keyed by video, and their POS estimates are themselves noisy, so they allow only an aggregate comparison. Instead:
1. Unit-test POS / CHROM / GREEN on **synthetic RGB traces with a known pulse frequency**.
2. Run a **reference implementation** (the POS code in rPPG-Toolbox or pyVHR) on the same organizer clips and compare its output with ours.

**Not used for now** (sections below kept for reference):
- **UBFC-rPPG:** 37.9 GB zipped; not matched to our population. Reconsider if a judge-facing standard benchmark is needed.
- **MCD-rPPG:** 58.5 GB for the front camera; Russian subjects. Reconsider only to pretrain a deep model after Round 1.

**Dropped:**
- **PURE:** 10 subjects, controlled lab light, adds nothing for us.
- **MMPD:** 370 GB, needs a faculty-sent request.
- **BH-rPPG:** access only by email request. Its paper (Yang 2022, `related_papers/` #25) stays in the literature review for its low-light findings.
- **VitalVideos:** restrictively licensed.

## UBFC-rPPG (not used for now, reference only)
- **Official page:** https://sites.google.com/view/ybenezeth/ubfcrppg. Its "Contact and download" section has the Google Drive and OneDrive links.
- **Content:**
  - Logitech C920 webcam, 30 fps, 640×480, uncompressed 8-bit RGB, CMS50E pulse oximeter, about 1 m from the camera.
  - **Dataset 1 ("simple")**: 8 videos, ground truth in `gtdump.xmp` (time in ms, HR, **SpO₂**, PPG).
  - **Dataset 2 ("realistic")**: 42 videos, ground-truth text file per subject (line 1 PPG, line 2 HR, line 3 time in s).
- **Drive files:** `DATASET_1.zip`, `DATASET_2.zip_01.zip` … `_04.zip`, `Agreement.xlsx`, `readme.txt`, `ubfcrppg_data_processor.m/.py`. **Open `Agreement.xlsx` and `readme.txt` first**, in case terms must be accepted. If Drive says "quota exceeded", use the OneDrive link on the official page.
- **Place:** extract both sets as downloaded, keeping the original folder names, into `UBFC-rPPG/`. Then record the exact top-level folder names here.
- **Cite:**
  - S. Bobbia, R. Macwan, Y. Benezeth, A. Mansouri, J. Dubois, "Unsupervised skin tissue segmentation for remote photoplethysmography," *Pattern Recognition Letters*, vol. 124, pp. 82–90, 2019, doi:10.1016/j.patrec.2017.10.017.
  - The dataset page itself says "2017", the year it appeared online. Cite the volume year, 2019.

## MCD-rPPG (not used for now, reference only)
- **Paper:** K. Egorov, S. Botman, P. Blinov, G. Zubkova, A. Ivaschenko, A. Kolsanov, A. Savchenko, "Gaze into the Heart: A Multi-View Video Dataset for rPPG and Health Biomarkers Estimation," *Proc. 33rd ACM Int. Conf. on Multimedia (MM '25)*, 2025, doi:10.1145/3746027.3758255. Verified in Crossref.
- **Official copies only:**
  - Hugging Face: https://huggingface.co/datasets/kyegorov/mcd_rppg
  - Code: https://github.com/ksyegorov/mcd_rppg
- **Content:**
  - 600 subjects × 2 states (`before` / `after` 15 squats) × 3 cameras, 3-minute videos, 135 GB in total.
  - `db.csv` has one row per video with columns `upper_ap`/`lower_ap` (systolic/diastolic BP), `saturation` (SpO₂), `pulse`, age, sex, BMI and others, plus paths to `video/`, `ppg_sync/`, `ecg/` and `meta/`.
  - Recorded mainly in Russia, under ordinary indoor light. It is **not** low-light data.
- **Cameras** (from `db.csv`; size of the `video/` folder):
  - `FullHDwebcam` (front view): 1,200 files, **58.2 GB** ← use this one
  - `USBVideo` (left view): 48.3 GB
  - `IriunWebcam` (phone): 23.4 GB
- ⚠ **Check free disk space first.** The whole dataset is 135.3 GB. The front camera set we use (videos 58.2 GB + `ppg_sync` 78 MB + `meta` 219 MB + `db.csv`) is about **58.5 GB**, roughly 97 MB per subject. We don't need `ecg/` (3.8 GB) or raw `ppg/` (0.7 GB). On a small drive, use an external SSD or start with about 100 subjects (≈ 10 GB).
- **Download the front camera only**, with the Hugging Face CLI (`pip install -U huggingface_hub`), run from the repo root:
  ```
  hf download kyegorov/mcd_rppg --repo-type dataset --local-dir Public_Datasets/MCD-rPPG --include "db.csv" "README.md" "video/*_FullHDwebcam_*" "ppg_sync/*_FullHDwebcam_*" "meta/*_FullHDwebcam_*"
  ```
  On an older CLI, replace `hf download` with `huggingface-cli download`. It's fine to start with fewer subjects: stop and resume, because the CLI skips files it already has.
- **Cite:** the paper above. CC BY 4.0 requires attribution.

## PURE (dropped, reference only)
- **Official page:** https://www.tu-ilmenau.de/neurob/data-sets-code/pulse/
- **Content:** 10 subjects, 6 head-motion setups each (59 videos), 640×480 lossless PNG frames at 30 Hz, CMS50E pulse wave and **SpO₂** at 60 Hz.
- **Access:** email **nikr-datasets-request@tu-ilmenau.de** asking for access.
- **Cite:** R. Stricker, S. Müller, H.-M. Gross, "Non-contact video-based pulse rate measurement on a mobile service robot," *Proc. IEEE RO-MAN*, 2014, pp. 1056–1062.

## MMPD (dropped, reference only)
- **Official repo:** https://github.com/THU-CS-PI/MMPD_rPPG_dataset
- **Paper:** J. Tang et al., "MMPD: Multi-Domain Mobile Video Physiology Dataset," *IEEE EMBC*, 2023. This is paper 26 in `related_papers/`.
- **Access:**
  1. Fill in the data release agreement linked in the repo README.
  2. A **faculty member** sends it from an institutional email to tjk24@mails.tsinghua.edu.cn, CC yuntaowang@tsinghua.edu.cn.
  3. Use the subject line "MMPD Access Request - <institution>".
- **Size:** full set 370 GB (320×240).

## Logging (for the report and the rule-required screen recording)
For each dataset, note:
- download date;
- the source URL used;
- the subset taken, if not the whole dataset;
- which recordings went into train / validation / test, with **subject-independent splits**.
