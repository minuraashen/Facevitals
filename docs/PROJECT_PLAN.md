# Project plan | Edge-first architecture V2.0

Status: Phase 1 scaffolding started (package layout, typed data contracts in `src/facevitals/contracts.py`, unit tests, Round 1 starting config). No estimator implemented or benchmarked yet. This plan records the team's discussed direction and separates official requirements from engineering choices. Decisions are logged in `docs/DECISIONS.md`; the Round 1 task list is `docs/archive/round1/ROUND1_WORKPLAN.md`.

## 1. Competition scope

Source: `references/2027-SP-Cup-Official-Document-FaceVitals.pdf`, sections 2.1–2.4, dataset strategy, submissions and Annexure 1. Inference uses RGB facial video only, both recorded and live. No thermal, NIR or contact sensors as inference inputs. Reference devices are permitted for supervision and validation. The supplied document recommends Raspberry Pi as an optional common target; our team chooses edge deployment as a central requirement.

- Round 1: HR in controlled and uncontrolled conditions. Initial report must address at least two constraints. Report MAE, RMSE, Pearson r and Bland–Altman limits of agreement.
- Round 2: add SpO₂, compare against reference pulse oximeter.
- Round 3: integrated HR, SpO₂, SBP/DBP; recognized benchmark and/or clinical-grade reference validation and live demo under at least two constraints.
- Baseline capture: ≥300 lux, ≥1280×720, ≥30 fps, 40–60 cm, frontal ±10°, unobstructed forehead and bilateral cheeks, uncompressed or H.264 ≥5 Mbps; ECG ≥100 Hz or pulse oximeter per manufacturer; synchronized reference.
- Reference BP: calibrated oscillometric or auscultatory sphygmomanometer.

| Constraint | Official specification / focus | Proposed response |
|---|---|---|
| C1 | ≤50 lux at face | Exposure-aware quality, real low-light testing; synthetic degradation supplementary |
| C2 | Skin-tone range and vitiligo | Diverse real data, ITA where valid, per-group error and prespecified tolerance |
| C3 | Designated target among multiple faces | Explicit target designation policy (largest/most central face with landmarks found at start, or operator selection), persistent target ID, re-detection, reset buffers on identity loss; test with a bystander present |
| C4 | VGA ≤640×480, QVGA ≤320×240 | Robust ROI tracking; evaluate downsampled and real recordings |
| C5 | ≤500 kbps and ≤10 fps; offline support | Timestamp-aware decoding; official condition uses plain frame-skip decimation + MPEG-4 ≤500 kbps re-encode (anti-aliased decimation reported only as a supplementary variant); fully offline runtime |
| C6 | Ages 60–70+ | Real older participants with appropriate consent/approval; separate subgroup results |
| C7 | ≥40% lower-face occlusion | Visible-skin masks, forehead/periocular fallback and validity checks |

Round 1 constraint focus (revised): **C4 + C5 primary, C7 third.** All three can be generated from baseline video with the official simulation recipes (no new participants or IRB needed), and C5 matches our offline edge design. Add C1 if the organizer dataset provides real low-light recordings. C2 and C6 require real stratified data and are later work. Do not claim all constraints are satisfied by the architecture alone.

Official simulation recipes (section 2.2) to reproduce in `src/facevitals/degradation/` with documented Python equivalence or in MATLAB: C1 brightness gain via im2double, Poisson noise, or gain + Gaussian noise; C4 bicubic imresize to VGA/QVGA; C5 frame-skip to the target fps + MPEG-4 re-encode at constrained bitrate; C6 edge-emphasis imfilter (supplementary only); C7 filled polygon over ≥40% of the lower face aligned to landmarks. Every degraded clip is tagged `simulated` with its parent recording ID and parameters, and inherits the parent's split.

## 2. Approach selection

Research architecture supports classical and neural branches; final runtime need not run both. Establish GREEN and POS first; compare CHROM and ICA with identical frontend and HR estimation. Temporal neural waveform prediction is preferred to static frame HR regression (static frames do not explicitly encode pulse frequency). Compare EfficientPhys-C, DeepPhys, PhysNet, TS-CAN before selecting a model; EfficientPhys-C is the initial lightweight candidate, not a measured winner. Test classical-only and neural-only modes separately. Optional quality-triggered neural fallback is a hypothesis: validate improvement and compute overhead; if both fail, return invalid. Do not assume deep learning or fusion is inherently superior.

## 3. Shared frontend and contracts

Implemented as frozen dataclasses in `src/facevitals/contracts.py` (`Frame`, `FaceTrack`, `RoiObservation`, `SignalWindow`, `WaveformCandidate`, `VitalResult`, `Validity`). They enforce: RGB uint8 frames with explicit `Frame.from_bgr`; read-only raw arrays; NaN statistics for invalid ROIs; strictly increasing timestamps; no target switch inside a window; a value only when validity is `OK`; no output timestamp before the window end.

| Record | Required information |
|---|---|
| Frame | RGB uint8 H×W×3; monotonic capture timestamp in seconds; sequence ID; source metadata |
| Track | Anonymous track ID; designated-target flag; bbox; landmarks in original frame coordinates; confidence; timestamp |
| ROI observation | Target ID; fixed ROI IDs (forehead/left cheek/right cheek, subject's anatomical sides); raw RGB means (K×3); spatial RGB std (K×3, enables organizer baseline B0 reproduction at negligible cost); valid pixel count; visibility; validity; motion; timestamp. Polygons are kept for `roi_data` export |
| Window | T timestamps, T×K×3 raw RGB, T×K validity/quality; optional T×h×w×3 model-specific facial crops; target ID; effective sampling rate |
| Waveform candidate | Values and timestamps, method/ROI, validity mask, quality, filter/model metadata |
| Vital result | Parameter, value or null, units, target ID, window start/end, output timestamp, quality/confidence, validity reason, method/config version |

Store original channel means before any normalization. Preserve timing and waveform morphology; HR-specific narrow filtering and learned normalization must not overwrite the inputs to future SpO₂/BP modules. Maintain separate signals per ROI before fusion. Never pass ground truth into inference records.

Capture at native resolution; run periodic detector at reduced resolution, map coordinates back; track between detections and refresh landmarks adaptively. Quality assessment is both pre-extraction (blur, visibility, saturation, motion) and post-extraction (spectral concentration, ROI agreement, plausible frequency). Do not treat dark skin alone as a rejection criterion. When acquisition is irregular, use timestamps, validate sampling, and resample only within valid continuous segments. Explicitly handle RGB vs OpenCV BGR.

## 4. Classical and learned signal processing

For a valid contiguous RGB window, normalize each channel by its temporal mean, as required by each method (no shared destructive transform).
- GREEN: green channel temporal normalization and bandpass.
- POS: S1=Gn−Bn; S2=Gn+Bn−2Rn; h=S1+std(S1)/std(S2)·S2. Approximately 1.6 s sliding windows with overlap-add. Guard degenerate variances; handle boundaries and live buffering.
- CHROM: X=3Rn−2Gn; Y=1.5Rn+Gn−1.5Bn; bandpass X/Y then h=Xf−std(Xf)/std(Yf)·Yf. Typically 1.6 s windows, 50% overlap and Hann taper. Verify original implementation details.
- ICA: separate RGB sources; original Poh uses JADE, FastICA is an alternative baseline. Select plausible pulse component by spectral quality, not ground truth; report convergence/failures.
- Neural: model-specific temporal crops, waveform supervision where aligned reference waveforms exist; HR-only labels need an explicitly different objective. Select loss and architecture after reviewing primary papers. Train externally; export and validate optimized model on target.

Common HR estimator: physiological band ~0.7–3 Hz, window/taper, FFT or PSD dominant peak, BPM=60×frequency. Test harmonics, periodic motion and flat signals. Use causal streaming filtering or clearly account for window look-ahead. Short POS/CHROM extraction windows are distinct from HR observation duration. Investigate ROI selection/fusion only after individual benchmarks.

Organizer baseline B0 (`baselines/organizer_spo2/`, Arulselvi et al. 2023): per-frame spatial std/mean of R and B on a forehead box at 7 frames, StandardScaler + LinearRegression (intercept 97.71 % = training mean, 111 samples). It does not use temporal pulsatile AC and behaves close to a constant predictor; reproduce and report it as the Round 2 comparator alongside a training-mean predictor, never build on it, and never unpickle it in the runtime.

Future SpO₂: use channel-specific raw DC and temporal pulsatile AC, ratio-of-ratios and independently validated calibration. Blue is not equivalent to infrared. Preserve absolute channel amplitudes; no invented saturation labels. Future BP: preserve waveform timing and morphology, original clips and features; calibration and clinically meaningful validation remain open questions. Do not claim accurate cuffless BP from morphology alone.

## 5. Edge runtime and initial engineering targets

Provisional Pi 5, 8 GB, 64-bit Raspberry Pi OS, CPU only, active cooling. Confirm actual hardware. Code targets Python ≥3.11 (Raspberry Pi OS Bookworm default); development uses the conda environment `myenv` (Python 3.12, numpy, scipy, OpenCV, h5py, pytest). Python/OpenCV/NumPy/SciPy initially; Picamera2 or OpenCV for capture; PyTorch off-device; ONNX Runtime or LiteRT candidates for inference after compatibility testing. Quantization must preserve small physiological variations. No accelerator or cloud dependency assumed.

| Target | Starting design, not measured |
|---|---|
| Acquisition | 720p/30 fps baseline; 10 fps constrained input |
| Detection | Every 10 frames initially; early refresh on loss |
| Tracking / ROI means | Each valid frame |
| Landmark update | Adaptive based on motion/quality |
| Observation | Compare 10, 20, 30 s windows; 20 s initial buffer |
| HR update | 1 s target after warm-up |
| Throughput | 30 fps sustained baseline target, no growing queues |
| Memory | <1 GB peak application RAM initial goal |
| Network | Fully offline inference |

Bounded ring buffers, no entire full-resolution live video in RAM. At 30 fps ×20 s, 3 ROIs ×3 channels float32 costs 21,600 bytes for RGB means only; 72×72 RGB uint8 crop history ~9.33 MB, excluding metadata/overhead. Keep crops only when needed. Separate observation latency, processing latency and update interval; measure end-to-end p50/p95 latency, effective FPS, dropped frames, CPU/RAM, temperature, power (if measurable), startup and sustained performance. Profile face frontend separately from rPPG/HR and neural branch. Use bounded scheduling and invalidate stale windows rather than hiding dropped frames.

## 6. Evaluation

Use synchronized independent paired measurements. Difference d=prediction−reference, paired mean m=(prediction+reference)/2; bias=mean(d); sample SD with N−1; LoA=bias±1.96 SD for approximately normal, stable independent differences. MAE=mean(|d|), RMSE=sqrt(mean(d²)), Pearson r association not agreement. Report units BPM, percentage points, mmHg. Constant predictions can have low RMSE on narrow SpO₂ ranges; include a training-mean baseline. Separate SBP/DBP. Assess repeated-window clustering using subject-level summaries/cluster bootstrap or repeated-measures methods rather than treating overlapping windows as independent. Report error by constraint and subgroup, sample counts, failure/coverage rates and uncertainty; no post-hoc test threshold tuning. Log actual timing alignment and label provenance. For C2, fix the per-Fitzpatrick-type tolerance (official acceptance criterion) before evaluating test data; compute ITA from landmark-defined skin regions, not colour-thresholded pixels. Report model and time complexity (parameters, FLOPs where applicable, Pi latency), which is one of the six final judging criteria.

## 7. Roadmap and milestones

| Phase | Deliverables / gate |
|---|---|
| 0 | Confirm Pi model, official dataset access and submission format; agree constraints (C4 + C5 + C7 proposed) and data contracts ✅ contracts drafted |
| 1 | Shared capture, designated-target tracking, landmark ROI extraction, timestamp buffers; synthetic tests and offline smoke test |
| 2 | GREEN/POS/CHROM + HR + metrics; constraint degradation generator; end-to-end baseline on Pi; compare observed accuracy and latency |
| 3 | Dataset adapters and frozen splits; ICA; baseline, constraint and cross-dataset evaluation; Round 1 submission export |
| 4 | **Before Round 2 (16 Jan 2027):** temporal AC/DC SpO₂ module, B0 and training-mean comparators, HR+SpO₂ export |
| 5 | After Round 2: review neural papers, select model, train externally, export, numerical parity, Pi profiling; compare modes, optional fallback/fusion only if justified |
| 6 | SBP/DBP module and clinical evaluation; real-time demo under ≥2 constraints (Round 3 / final) |

Parallel workstreams: dataset engineering; computer vision; classical rPPG; neural research; evaluation and edge deployment. No fixed team assignments assumed. First executable milestone is classical-only live/offline HR. Do not postpone Pi testing until final integration.

## 8. Submission and open decisions

The supplied document specifies `.mat` variables `facial_video`, `roi_data`, `reference_signal`, `processed_signal`, `metrics`, `params`; matching `target_video.mp4`, `reference_signal.csv`, `processed_output.csv`; Round 1 `Round1_Baseline_None.mat`, processing script `process_round1.m` (described as MATLAB/Python), technical report IEEE conference format. Confirm Python script naming with organizer. Round 2 extends HR/SpO₂, Round 3 includes deployable code and `benchmark_comparison.csv`. The document lists four folder names despite three competition rounds; preserve staging folders but verify exact submission mapping with organizers. Do not confuse internal dataset storage with submission exports.

The supplied PDF lists Round 1 deadline 30 November 2026 and Round 2 deadline 16 January 2027; the team reports an updated Round 1 timeline. Track the portal for official dates.

Export notes: 30 s of 1280×720×3 uint8 at 30 fps is ≈2.5 GB, above the 2 GB variable limit of MATLAB v5/v7 `.mat`; write `.mat` v7.3 (HDF5, via h5py) or confirm with the organizer whether `facial_video` may reference `target_video.mp4`. Provide `process_round1.m` as at least a MATLAB wrapper around the Python pipeline unless the organizer confirms a `.py` name is acceptable. `params` requires lux, distance, Fitzpatrick type and age, so capture protocols must record them. No actual clinical dataset, hardware measurements or model accuracy inspected. Decisions pending: actual Pi/camera, data licenses, IRB approval, dataset fields, final constraints, neural architecture, quality thresholds, and acceptance criteria. Research prototype only; not a medical device.
