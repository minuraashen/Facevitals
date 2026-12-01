# Decision log

Newest first. Each entry: date, decision, reason, status. Revisit by adding a new entry rather than editing old ones.

## 2026-12-01: First HR baseline

| # | Decision | Reason | Status |
|---|---|---|---|
| D23 | First end-to-end HR pipeline (`runtime.HrPipeline` = `FrontendStage` + `SignalStage`, same code for files and camera). Every 1 s once the buffer is ready: per method (GREEN, POS, CHROM) and per ready ROI, waveform → Hann periodogram peak in 0.7–3 Hz → bpm, plus spectral SNR (de Haan 2013 eq. 19; template half-width max(0.1 Hz, 2 / window), recorded only). Method HR = **median of the usable ROIs' HRs**. One HR per clip for scoring = **median of the valid 1 s outputs**. Frontend output cached per clip (`outputs/roi_cache/<frontend key>/`, numbers only) so rPPG-side comparisons replay in seconds. Metrics: MAE, RMSE, Pearson r, Bland–Altman (N−1), **% within ±5 bpm** (`acc_5bpm_pct`), coverage; clip and subject level | Baseline for the one-step-at-a-time comparisons (D12); GREEN/POS/CHROM are the organizer-named methods (official document, MATLAB workflow) from the local papers. The ±5 bpm metric was requested by the team | **Baseline only, not a selection.** Run `outputs/benchmarks/hr_baseline/20261201-184706` (SRMC train, 195 clips, 140 subjects; config 0.5). Clip level: CHROM MAE 14.0 / RMSE 18.7 / r 0.20 / within ±5 bpm 28.3 % / bias −5.7; POS 17.3 / 22.9 / 0.18 / 27.7 % / −12.4; GREEN 23.3 / 29.2 / 0.02 / 19.5 % / −20.8. Coverage 159/195 clips (34 of the 36 misses are shorter than ~21 s, the 1 s lock + 20 s window; S_AB70, S_AB74 have ROIs valid only ~45 % of frames). All methods read low (predictions mostly 60–80 bpm, references 80–90); not a global timing error (30 fps clips: median pred/ref 0.96), the 848×480 20 fps clips are worse (CHROM bias −13). The reference is one oximeter reading per clip at an unknown time, which limits any method's agreement |

## 2026-12-01: Signal buffer

| # | Decision | Reason | Status |
|---|---|---|---|
| D22 | One bounded ring buffer for the designated target (`buffer.SignalBuffer`), preallocated to window × 60 fps, raw values stored unchanged (mean, spatial std, visibility, valid, motion). **Full reset** on target ID or epoch change, no target, no frame for > `max_gap_s`, or timestamps not increasing. **Per-ROI restart** when one ROI's hole between valid samples exceeds `max_gap_s`; older samples of that ROI are cut off, other ROIs keep their history. **Short holes** stay NaN in the buffer; the rPPG input step bridges interior holes ≤ `max_gap_s` covering ≤ `max_fill_frac` of the window by linear resampling over the valid samples (flagged as `filled_frac`); leading/trailing holes are never bridged. States: empty / warming up / ready (one full window collected) / unsupported sampling (< 6 fps or > 60 fps); dropped frames (interval > 1.5 × median) counted per window. `SignalWindow` gains optional `spatial_std_rgb`, `visibility`, `motion_px` (contract change) | Never mix identities or carry data across a long gap (AGENTS.md); bridging only short same-identity holes keeps windows usable through brief landmark failures (S_AB59: one ROI briefly lost) without inventing data; std/visibility/motion are needed by B0 (D5) and the quality step | Structure accepted. **Values provisional**: window 20 s, `max_gap_s` 0.5 s, `max_fill_frac` 0.1 are starting values only, to be chosen one at a time by HR error and coverage on train/validation (D12). Note: with a 1 s target lock + 20 s window the first value comes at about 21 s; SRMC clips are 21–32 s long (S_N36: 21.3 s, no 20 s window), so the window comparison must report coverage |

## 2026-12-01: ROI extraction

| # | Decision | Reason | Status |
|---|---|---|---|
| D21 | ROI statistics are computed on the target only, at native resolution, over the pixels whose centres fall inside each landmark polygon (even-odd rule, half-open edges). Pixels with any channel ≤ 5 or ≥ 250 are excluded. Per ROI: raw 0–255 mean and population std, unclipped pixel count, visibility (polygon fraction inside the frame). An ROI is invalid (NaN) with fewer than 50 pixels, visibility below 0.5, or no landmarks that frame; nothing is carried forward. `motion_px` is the box-centre shift since the previous observation of the same target and epoch | Clipped pixels carry no pulse and bias the mean; native resolution keeps the colour detail the landmark crop discards; the exact pixel-centre rule gives exact means on synthetic tests and never lets adjacent polygons share a pixel (cv2.fillPoly also fills boundary pixels: 231 instead of 200 for a 20×10 rectangle). Cost on the Mac 0.4 ms (848×480) to 6.2 ms (4K) per frame | Accepted for the pipeline; thresholds (50 px, 0.5, 5/250) are not tuned. ROI **type** (landmark polygons vs full box vs skin mask) is still to be compared by HR error |

## 2026-12-01: Landmark model, crop margin and roll alignment

| # | Decision | Reason | Status |
|---|---|---|---|
| D20 | Landmark option A (MediaPipe Face Landmarker, 478 points) is the default, run on the designated target only, every frame, no carry-forward. C (detector keypoints + fixed face-frame template) is the fallback and the zero-cost baseline. B (dlib 68) is comparison only. The crop is the detector box expanded by left 0.35 / top 0.25 / right 0.25 / bottom 0.2 box widths/heights, rotated upright by the eye-line roll from the detector keypoints, longest side ≤ 320 px. `FaceTrack.landmark_scheme` is now required whenever `landmarks_xy` is set | Run `outputs/benchmarks/landmarks/20261201-162332` (30 SRMC train clips × 10 s, baseline/C4 VGA/C4 QVGA/C1 low light, Mac). A has the lowest ROI jitter in every condition (region mean 0.15 % of box height vs dlib 0.32, keypoints 0.31; Resting clips 0.21 vs 0.49 / 0.43) and holds under C1 (0.17), where dlib degrades (0.50). Success: dlib and keypoints 100 %; A 99.6 % (lowest clip S_AB59, strongly tilted head, 87 %; it was 11 % before roll alignment). Side check 100 % for all. Cost per frame, A 4–9 ms (≈ 3.6 ms at QVGA), dlib 1.4–7 ms, keypoints ≈ 0. Polygon agreement between options IoU 0.5–0.7, so the choice of option moves the ROI noticeably. Margin: p99 of landmark extents over the box per side in the margin scan (`20261201-151718-margin`, 1,509 frames), rounded up to 0.05. dlib's model (iBUG 300-W) is non-commercial | **Provisional**: Pi latency (`PI_TESTS.md` P8); the final test is HR MAE per ROI option later (no landmark ground truth here). Margin was scanned before roll alignment; recheck on strongly tilted faces |

## 2026-12-01: Tracker comparison

| # | Decision | Reason | Status |
|---|---|---|---|
| D19 | Tracker A (Kalman + Hungarian, the official C3 recipe) is the default, with detection every frame. B (IoU) is kept as the baseline. KLT (C) is kept as an option for the Pi in case detection there is too slow to run every frame. Target policy: automatic largest-central designation after 1 s; never switches; re-acquisition only on a single new face in the gate within 2 s; no automatic re-designation | A, B and C were equally correct on real clips and composites (0 switches), so the choice rests on the official recipe and robustness under motion (synthetic crossing/occlusion tests) at negligible cost (0.06 ms). KLT costs as much as a detection on the Mac, so it saves time only if Pi detection is much slower | **Provisional**: Pi latency (`PI_TESTS.md` P7). Real background-bystander check (S_AB39, S_AB3, full clips): all 5 variants 1 target ID, target always the patient. Close/crossing bystanders untested on real video |

## 2026-12-01: Face detector comparison

| # | Decision | Reason | Status |
|---|---|---|---|
| D18 | MediaPipe face detector (BlazeFace short-range) is the leading candidate, YuNet the fallback, Haar dropped. Detector input is 320 px on the long side. The detector box is used for localisation and tracking only, never as the ROI area | On 30 SRMC train clips: 100 % detection under baseline, C4 and simulated C1, and fastest on the Mac (2.1–5.1 ms). Haar fails in low light (29 %). MediaPipe's box excludes most of the forehead, so ROIs come from landmarks or eye keypoints | **Provisional**: needs Pi latency (`PI_TESTS.md` P5). S_AB59_Resting confirmed by eye as a correct detection (2026-12-01) |

## 2026-12-01: Dataset adapters and splits

| # | Decision | Reason | Status |
|---|---|---|---|
| D13 | Adapter code in `src/facevitals/datasets/`. Per-clip SRMC rules in `configs/datasets/srmc_rules.yaml`. Generated manifests stay local; split files are committed | Importable and tested like the rest of the package. Rules change by editing config when the organizer answers. Manifests contain clinical values per subject (AGENTS.md: none in Git) | Accepted |
| D14 | Adapters drop names, health issues, Drive links and ward on load. Names are used only transiently to flag inconsistent rows | Privacy: those fields are not needed for HR | Accepted |
| D15 | Misleading clips are excluded with a reason instead of being deleted or repaired. Suspected same-person IDs share one split group | Use only trustworthy clips while keeping every decision visible and reversible; conservative grouping prevents identity leakage | Accepted |
| D16 | Splits: 70/15/15 per dataset, unit = group, stratified (SRMC: part, skin tone, lighting tasks; AiPEX: country), seed 2027. Every group is assigned; files are frozen and versioned | Subject-disjoint, reproducible splits fixed before any tuning | Accepted |
| D17 | UBFC: all DATASET_1 clips form one split group; the consent table controls use (no sharing consent → exclude) and image display (`no_image_consent`/`consent_unknown` → never shown). Manifest gains a generic `reference_path` column for per-sample references | DATASET_1 identities are unknown; consent must be honoured; references stay evaluation-only | Accepted |

## 2026-11-30: Round 1 method scope and comparison protocol

| # | Decision | Reason | Status |
|---|---|---|---|
| D11 | CHROM moved into Round 1 alongside GREEN and POS; ICA stays later | CHROM paper is local (de Haan 2013), small implementation, cost similar to POS; ICA paper not local and costlier | Accepted |
| D12 | Every pipeline step is chosen by a one-step-at-a-time comparison (accuracy, coverage, Pi latency) on development data; papers only shortlist candidates | Published speeds/accuracies come from other hardware and settings; full grid search is too costly | Accepted |

## 2026-11-30: Repository foundation for Round 1

| # | Decision | Reason | Status |
|---|---|---|---|
| D1 | Organizer starter files (`App.py`, `ML.py`, `hybrid_model.pkl`, `selfie_segmenter.tflite`) moved unchanged to `baselines/organizer_spo2/` and treated as SpO₂ baseline B0 for Round 2 | They implement Arulselvi et al. 2023 (spatial std/mean, 7 frames) and are not HR code; the method does not use temporal pulsatile AC | Accepted |
| D2 | B0 model parameters extracted statically to JSON; the pickle is never unpickled in our code | Unpickling executes code; the model is six numbers (StandardScaler + LinearRegression, intercept 97.71 = training mean) | Accepted |
| D3 | Python package under `src/facevitals/`, `pyproject.toml`, Python ≥3.11; dev env is conda `myenv` (Python 3.12) | Importable, testable layout; 3.11 is the Raspberry Pi OS Bookworm default | Accepted |
| D4 | Typed contracts (`contracts.py`) enforce RGB order, read-only raw values, no target switching, value only when valid, no look-ahead output time | Encodes AGENTS.md non-negotiables so violations fail in tests, not in results | Accepted |
| D5 | ROI observation stores spatial RGB std (K×3) in addition to raw means | Reproduces B0 from shared buffers at negligible cost | Accepted |
| D6 | Round 1 constraints proposed as C4 + C5 primary, C7 third; C1 if organizer low-light data exists | Reproducible with official simulation recipes without new participants; C5 matches offline edge design | Proposed; confirm with team |
| D7 | Official C5 condition uses plain frame-skip decimation (as specified); anti-aliased decimation only as a supplementary variant | Match the official recipe for comparability | Accepted |
| D8 | Submission `.mat` written as v7.3 (HDF5) unless organizer allows video by reference | Raw 720p30 30 s video ≈2.5 GB exceeds the v5/v7 2 GB variable limit | Proposed; confirm with organizer |
| D9 | `selfie_segmenter.tflite` not in the HR critical path; optional later use as background lighting reference for C1 if it measurably helps on the Pi | Semantic person mask, cannot separate multiple people (C3) or detect masks (C7) | Accepted |
| D10 | Neural rPPG work moved after Round 2; SpO₂ temporal AC/DC module scheduled before Round 2 (16 Jan 2027) | Round 2 requires HR + SpO₂; classical HR is the Round 1 deliverable | Accepted |
