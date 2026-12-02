# 10 — Ambiguities, Inconsistencies & Open Questions

Things in the documents that are unclear or contradict each other. Ask the organizer (vijayjeyakumar@ieee.org, **CC sp-competitions@listserv.ieee.org**) about anything still open that blocks us.

**Precedence rule we use:** the **training slides** (`SP_Cup_2027_FaceVitals_Training.pdf`) are the **most recent** source, so where they differ from the rule book or the MathWorks slides, **the training slides win**. The intro video ([11](11_video_intro_notes.md)) is used as supporting evidence.

Status legend: ✅ resolved · 🟡 resolved by our interpretation (state it in the report) · ❌ still open (ask)

## Inconsistencies, after cross-checking all three PDFs

| # | Issue | Status | Resolution and evidence |
|---|---|---|---|
| 1 | **Task 1 vs Round 1** | ✅ | Training slides: *"Address at least two [constraints] from Task 1"*, and the "Controlled Baseline HR" slide calls the ideal setup *"the ideal-case reference against which every constrained round is compared"*, with deliverable *"technical report on the pipeline and metrics, plus ≥ 2 constraints (C1–C7) addressed and justified."* There is one Round 1 deadline. → **Task 1 is the baseline inside the Round 1 submission.** Deliver `Round1_Baseline_None` + `Round1_LowLight_C1` + `Round1_LowResolution_C4` + `Round1_LowBandwidth_C5`. |
| 2 | **Four folders, three rounds** (`Round1_Baseline`, `Round2_HR_SpO2`, `Round3_Constrained`, `Round4_FullSystem_Clinical`) | 🟡 | The training slides repeat the same four folders, so it isn't a typo in one document. But every other slide (rounds, timeline, files per round) has only three rounds, so the folder list is a leftover from an older four-task design. → Round 1 goes in **`/Round1_Baseline/`**. Round 2 goes in `/Round2_HR_SpO2/`. Round 3 most likely uses `/Round4_FullSystem_Clinical/`, since it is the full clinical system. Confirm before Round 3, not urgent now. |
| 3 | **Is a `.mat` needed for Round 3?** | 🟡 | The training slide "Files per round" lists for Round 3 only *"real-time code, live-stream log, all vitals + benchmark_comparison.csv"*, with no `.mat`. → **Not required for Round 3**, but including one costs nothing. Rounds 1 and 2 need it. |
| 4 | **`process_round1.m` with a Python pipeline** | 🟡 | The slides allow MATLAB or Python, *"keep the same file names and structure."* → Ship **`process_round1.py`** plus a thin **`process_round1.m`** wrapper that calls it (`pyrunfile`/`system`). That satisfies both readings. Low risk. |
| 5 | **Raw video inside the `.mat`** | ❌ | The slide still says `facial_video` = *"Raw RGB frames of the subject"*. A 30 s 720p 30 fps clip is about 2.5 GB uncompressed. → Fallback if not answered: save v7.3 (HDF5, compressed) frames at the **analysed** resolution, or the face crop only, and state it in the report. **Ask.** |
| 6 | **Camera distance: 95 cm vs 40–60 cm** | ✅ | On the same training slide, Figure 1 (copied from the rule book) shows 95 cm, while the text and the "Controlled Baseline HR" slide say **40–60 cm**. The figure is an old drawing. → **40–60 cm.** |
| 7 | **Five vs six judging criteria** | ✅ | The training slide lists **six** and says *"highest points awarded from the six criteria."* |
| 8 | **Dataset file naming, with or without underscores** | ✅ | The training slide "Dataset file naming" uses underscores, `Subject{ID}_{SkinTone}_{Condition}_{Parameter}`, and the example `Subject014_TypeV_LowLight_HR.csv` has underscores. The Q&A version without underscores is a typo. |
| 9 | **Two sets of condition tags** | ✅ | They are two separate naming systems, both shown side by side on one slide. **Submission `.mat` files** use `Baseline / LowLight / LowResolution / LowBandwidth`. **Data and recording files** use `Controlled / Hospital / LowLight / LowRes`. |
| 10 | **Annexure numbering jumps 1 → 4** | ✅ | The training slide "Public Datasets You Can Use" lists all of Annexure 1: UBFC-rPPG Set 1 (8 videos; HR, **SpO₂**, PPG), UBFC-rPPG Set 2 (42 videos, 640×480; PPG, HR), rPPG-biases (88 subjects; mean HR per video). It adds *"any similar public dataset is allowed if documented."* Nothing is missing. |
| 11 | **C1 simulation options listed twice** | ✅ | Training slide: *"im2double × gain, then imnoise 'poisson' or 'gaussian'"*, a single method. **New detail:** the slide says **"≤ 50 lux, fixed exposure"**, while the rule book says "fixed or auto-exposure". → Simulate with **fixed exposure**: no auto-brightening before the signal path. |
| 12 | **Eligibility examples mention 2023** | ✅ | Template leftover with no effect on us. |
| 13 | **Final venue: ICASSP or ICIP** | ✅ | Training slide timeline: **Final at ICASSP 2027, 16–21 May 2027.** |
| 14 | **Is a Raspberry Pi required?** | 🟡 | The rule book says "recommended, optional … where a Raspberry Pi is used". The **training slide** says *"Optional common target (MathWorks Raspberry Pi Blockset). Round 3 judges real-time performance on it,"* and Round 3 says *"Build a hardware setup with good efficiency."* → Officially optional, but the newest wording assumes it. **Plan for a Raspberry Pi in Round 3.** Keep the Round 1 pipeline lightweight (classical POS/CHROM) so it ports easily. |
| 15 | **C2 skin-tone "pre-specified tolerance"** | ✅ (N/A) | We didn't choose C2. If we add it later, we define the tolerance ourselves in the report. |
| 16 | **Validation set vs test set** | ✅ | Criteria 2 and 3 are separate. Training session ([11](11_video_intro_notes.md) §1): no official validation or test set will be released; organizers test on a **private set** of about 30 s videos **and a live camera feed**, against medical-grade instruments (live feed). → We report our own validation and test results on subject-independent splits, and our code must run on unseen videos. |
| 17 | **Round 1 "uncontrolled conditions" not defined** | ✅ | The training slide for Round 1 doesn't mention "uncontrolled" at all. It says *"Extract HR … handle more constraints … explain the techniques used for each constraint."* → The "uncontrolled" part **is the constraint conditions** (C1, C4, C5 for us). |
| 18 | **Pilot dataset has mostly 3 skin tones** | ✅ (fact) | Confirmed by the slide (*"Majorly 3 Tones"*) and the video (3 skin tones). This only matters for C2, which we didn't choose. |

## New points found while cross-checking

| # | Issue | Status | Notes |
|---|---|---|---|
| 19 | **Per-subject file names.** The rule book uses fixed names (`target_video.mp4`, `reference_signal.csv`, `processed_output.csv`). The slide Q&A on organising the submission answers with `Subject014_TypeV_LowLight_HR.csv`. | 🟡 | Both are satisfied with **one folder per subject and condition**, named by the subject pattern, holding the fixed-name companion files. Example: `Round1_Baseline/Subject014_TypeV_LowLight/target_video.mp4`, `reference_signal.csv`, `processed_output.csv`. |
| 20 | **One `.mat` per condition or per subject?** | 🟡 | The slide says *"Video files must match the subject IDs stored in the .mat"*, so a `.mat` holds subject IDs. Several subjects per `.mat` is allowed. → **One `.mat` per condition**, containing all subjects in a struct array keyed by subject ID. |
| 21 | **C4 and C5 overlap.** The slide describes C4 as *"Sub-HD, compressed, low fps: degrade gracefully"*. | ✅ | Keep the split clean: **C4 = spatial resolution** (VGA/QVGA). **C5 = bitrate and frame rate** (≤ 500 kbps, ≤ 10 fps). Optionally show C4 and C5 combined as a stress case. |
| 22 | **Data-source documentation** | ✅ | Slide: *"Pick any one route — and document it clearly."* Public datasets: respect the licence, cite, **screen-record your full process**. Own data: IRB documents in Round 1, and record lux, skin type and age band. |

## Questions still worth asking the organizer
*(Revised 2 Dec 2026 after reading the training-session transcript, [11](11_video_intro_notes.md). Already answered there: scoring is one HR per whole video; Round 1 evaluation includes a live camera; the reference devices were synchronized with the recording. The public-dataset question was dropped because we use organizer data only.)*
1. **(Blocking for size)** Must `facial_video` inside the `.mat` hold every raw frame, or can it reference `target_video.mp4` (unmodified original) with its resolution, frame rate and frame count?
2. **Live feed:** how will camera access be given in Round 1: our code on their machine with a webcam, or remote access to ours? Is a command or output format expected?
3. For simulated constraints, should we submit only the raw video plus the simulation code, or also the degraded videos?
4. Is there a size limit for the submission file? (Ours is about 2–3 GB with the original videos.)
5. Should the submission contain only our held-out test recordings (55), or results for all organizer recordings?
6. *(Later)* Which folder is Round 3's? Is per-subject BP calibration with a cuff allowed? When will the organizer dataset with BP be available? Is a length or format specified for the demo video?

## User's own unclear points
- **What exactly is `target_video.mp4`?** Not defined. Our reading: the video(s) we evaluated on and report results for, i.e. our held-out **test split** (subjects never used for training or validation). This is separate from the organizers' **private** test set, which they run our code on themselves. The starter code also opens `VideoReader('target_video.mp4')`, so it is simply "the video being processed".
- **"Raw" means unedited by us, not "well-lit".** The organizer's Dim recordings are raw videos, but at **≈ 200 lux** they are not C1 (≤ 50 lux) data ([11](11_video_intro_notes.md) §4). C1 is simulated in code from each raw recording.

*(Add more here as they come up.)*
