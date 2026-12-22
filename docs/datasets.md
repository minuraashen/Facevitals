# Public datasets: download, layout, storage

The policy is in [research_plan.md §1 and §3](research_plan.md#3-datasets). Only open-download datasets are used, for evaluation only.

## Data root
Videos live **outside the repo** at `%FACEVITALS_DATA%`, or `%USERPROFILE%\rppg_data` if that is not set. To set it once (PowerShell):
```
[Environment]::SetEnvironmentVariable("FACEVITALS_DATA", "C:\Users\ADMIN\rppg_data", "User")
```
`python tools/run_benchmark.py --list` shows how many recordings each loader finds.

## UBFC-rPPG (`ubfc-rppg2`, `ubfc-rppg1`)
- **Get it:** https://sites.google.com/view/ybenezeth/ubfcrppg (Google Drive or OneDrive links). Read the conditions on that page before downloading and cite Bobbia et al., *Pattern Recognition Letters* 124, 2019. Check there whether any subject's face may not appear in figures.
- **Layout:**
  ```
  <data root>/UBFC-rPPG/DATASET_2/subject1/vid.avi + ground_truth.txt
  <data root>/UBFC-rPPG/DATASET_1/<folder>/vid.avi + gtdump.xmp
  ```
- **Fitting it into the disk (one subject at a time):**
  1. Download one `subjectN` folder into the layout above.
  2. Run `python tools/compress_lossless.py <data root>/UBFC-rPPG --delete-original`. Each `vid.avi` becomes a bit-identical `vid.mkv` (FFV1, verified frame by frame), and the `.avi` is deleted only after verification.
  3. Repeat for the next subject. Note the saving on the first subject and update §Storage log below.

## MCD-rPPG (loader not written yet)
- **Get it:** https://huggingface.co/datasets/kyegorov/mcd_rppg (CC BY 4.0, 135 GB). Files download individually, e.g. with `huggingface_hub.hf_hub_download` or the web UI.
- **Plan:** download `db.csv` and the `meta/` files first. Then choose one camera and a seeded random subset of subjects, and record the exact file list here. The loader is written after inspecting the real file format, so nothing is guessed.

## LGI-PPGI (optional; loader not written yet)
- https://github.com/partofthestars/LGI-PPGI-DB (CC BY 4.0). The maintainer says the session links may not work.

## Storage log
| Date | Dataset | Raw size | Stored size | Free space after |
|---|---|---|---|---|
| 22 Dec 2026 | none yet | | | 12 GB free on C: |
