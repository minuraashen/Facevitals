# Round 1 HR improvement: finalized experiment order

Updated: 2026-12-01

Status: proposed experiments, revised against the available results and the team's recording-protocol information. No implementation or measured improvement is implied by this plan.

## Objective and working assumptions

Use the supplied RGB videos and unchanged clip-level GT to reduce SRMC HR MAE and increase Pearson r on independent subjects. Organizer clarification is not a prerequisite for any step.

The team reports that task videos were recorded immediately after exercise. HR may change during these videos. Treat the supplied GT as the target for the entire recording; the hypothesis that it represents a time-average is plausible but unconfirmed. Select the mapping from video evidence to this target using development data. Do not invent a per-window HR reference or force a decreasing recovery curve onto every recording. Resting clips must remain a separate evaluation stratum.

The existing benchmark already processes the entire video. Its final prediction is the median of valid sliding-window HR outputs (`evaluation/hr_metrics.py: clip_estimate`). The first experiment changes temporal aggregation, not merely how much video is opened. A global spectral maximum, a median of window estimates, and a time-average of HR are different quantities.

## Evidence available before these experiments

| Evaluation | Clips | Method | MAE (bpm) | Pearson r | Constant 84 bpm MAE on these same clips |
| --- | ---: | --- | ---: | ---: | ---: |
| SRMC train | 192 | CHROM | 12.45 | 0.228 | 12.08 |
| SRMC train | 189 | D30 gated POS | 12.57 | 0.297 | 12.07 |
| SRMC validation | 36 | CHROM | 13.61 | 0.273 | 12.42 |
| SRMC validation | 36 | D30 gated POS | 15.72 | 0.161 | 12.42 |
| Available UBFC | 19 | CHROM, raw | 1.86 | 0.993 | Recompute for the chosen UBFC split |
| Available UBFC | 19 | CHROM, H.264 approximately 0.15 bpp, 30-frame GOP | 6.08 | 0.835 | Recompute for the chosen UBFC split |

The 84 bpm constant is the existing SRMC training-median baseline. Its MAE is 12.09 over all 195 training clips; that denominator must not be silently compared with 192 or 189 covered clips. Pearson r is undefined for a constant prediction.

Other findings that determine this order:

- The 19 UBFC recordings comprise eight DATASET_1 clips and eleven DATASET_2 subjects. CHROM MAE is 0.86 and 2.59 bpm respectively; the pooled result is not a 19-subject DATASET_2 benchmark.
- SRMC reference-frequency peak dominance is approximately 25%, versus 18% for a decoy; UBFC is approximately 97%. This establishes weak agreement with the SRMC label at window level, not absence of every physiological pulse. A changing HR need not equal a clip-average label in each window.
- The top-three oracle diagnostic is close to its decoy result. Reference-assisted diagnostics require repeated null controls before being interpreted as recoverability evidence.
- D29 found a frequency bias in harmonic-inclusive SNR, addressed by fundamental-only SNR in D30. The older best-SNR comparison is historical, not a clean test of every possible quality-based selection scheme.
- D30's POS gate preserves 189/192 training clips but accepts only 1,663/3,368 ready updates (about 49%). Validation MAE improvement has a confidence interval crossing zero. Clip coverage and temporal coverage must both be reported.
- Controlled compression and capture checks do not reproduce the complete SRMC failure. They support a stress test, not a conclusion that all camera-processing effects are excluded.

Evidence files:

- [SRMC train baseline](../../../outputs/benchmarks/hr_baseline/20261201-201946/per_clip.csv) and [validation baseline](../../../outputs/benchmarks/hr_baseline/20261201-202020/per_clip.csv).
- [D30 paired gating results](../../../outputs/benchmarks/hr_gating/20261201-201927/result.csv).
- [UBFC diagnostic metadata](../../../outputs/diagnostics/hr/20261201-203008-ubfc/run_meta.json).
- [Compression/keyframe results](../../../outputs/diagnostics/compression/20261201-212608/result.csv).
- [Capture checks](../../../outputs/diagnostics/capture/20261201-212414/summary.csv) and [diagnostic summary](../../../outputs/diagnostics/hr/SUMMARY.md).

## Evaluation rules

- RGB video and its timestamps are inference inputs. GT is used only for training or scoring. Never select a window, peak, ROI, or algorithm using the current evaluation clip's GT.
- Preserve existing subject/group splits and all raw RGB records. Related identities and all augmented or compressed copies stay in one split. Preserve the existing single-group treatment of UBFC DATASET_1.
- Treat already-inspected UBFC recordings as development data. Reserve newly available eligible subjects before inspecting their outputs. Completing UBFC is useful supporting work, not a blocker for SRMC experiments.
- Fit models, normalizers, thresholds, and temporal weights on training data. Use subject-grouped inner folds for exploration; use existing validation only for shortlisted candidates. Repeatedly used validation is development evidence, not a fresh final test.
- In every comparison include the current pipeline and a training-derived constant median, recomputed on exactly the scored clips. Report MAE, r, RMSE, bias, within ±5 bpm, clip coverage, time coverage, and failure reasons.
- Use D27's paired subject-bootstrap decision rule: lower MAE with no significant deterioration in r, or higher r with no significant deterioration in MAE, followed by the required validation check. Report intervals and effect sizes; non-significance alone does not prove equivalence.
- Report Resting versus task clips and low/middle/high reference-HR strata. Task names, subject IDs, filenames, demographic labels, and GT-derived strata are not model inputs.
- SRMC high-evidence subsets are exploratory only. Freeze membership from the baseline, disclose reference-dependent selection, and keep all eligible SRMC clips as the primary comparison.
- For reference-assisted diagnostics, use multiple reference permutations excluding the same subject/group; compare the observed statistic with the null distribution. Do not treat overlapping windows as independent subjects.
- Keep failure states honest. A constant fallback may be a benchmark control, but is not a valid physiological measurement.

## Experiment 1 — Whole-video temporal aggregation using the current extraction

**Priority: first.** Test the supplied average-HR hypothesis using cached RGB traces and existing predictions, before changing ROIs or algorithms.

Keep the current frontend, CHROM/POS/GREEN extraction, HR band, and initial 10-second observation window fixed. Compare these small, predefined alternatives:

| Candidate | Recording-level output | Purpose |
| --- | --- | --- |
| A: current baseline | Median of valid window HRs | Reproduce existing results |
| B: temporal mean | Duration-weighted mean of window-derived HR evidence | Approximate a time-average instead of a median |
| C: robust temporal mean | A fixed, mildly trimmed duration-weighted mean | Test resistance to occasional false peaks; trimming can also remove genuine recovery extremes |
| D: whole-record spectrum | Dominant frequency from the full contiguous pulse trace | Test whether longer observation supplies useful frequency evidence |

For B/C, map window estimates to the intervals they represent using actual timestamps. Normalize overlapping contributions so central times are not counted many times. Account explicitly for the beginning and end: the first valid output represents an earlier window, not just its output timestamp. Do not extrapolate across long gaps, identities, or unobserved intervals. Report omitted duration.

For D, retain the method's short internal CHROM/POS extraction windows and overlap-add. Changing observation length must not accidentally replace the original color-transform normalization window. Do not join unrelated valid spans or assume the strongest frequency equals the average HR when frequency changes.

Compare POS ungated and the existing D30-gated version as a separate contrast: discarding approximately half of ready updates can change which times contribute to a clip average. Keep mathematical validity checks in both versions. Do not change extraction and gating simultaneously without an explicit ablation.

After selecting the aggregation family in training folds, compare 8/10/15-second observation windows as a small second experiment. Preserve native durations and timestamps; do not rescale every recording to the same duration. Retain short-clip coverage reporting.

**Diagnostic:** calculate early, middle, and late HR summaries on training data to examine whether temporal position matters. These are exploratory clip-to-label comparisons, not window-level ground truth. Do not choose the best segment separately for each evaluation clip.

**Decision:** freeze the simplest aggregation supported by SRMC paired validation results. A longer FFT or a mean is not assumed to win. Test on existing raw/compressed UBFC as a secondary check against obvious degradation.

## Experiment 2 — Improve spatial extraction

Keep Experiment 1's selected temporal aggregation fixed. Change one frontend component at a time:

1. Compare current three-ROI extraction with a combined visible-skin RGB average. This tests whether more useful skin area alone helps.
2. Add glabella and nasal-dorsum regions; compare against the existing cheek/forehead set.
3. Use a modest set of tracked skin patches, starting around 12–25 patches. Test a larger count only if the smaller set shows useful gains. Sample from original image coordinates where possible and assess any resampling introduced by stabilization.
4. Reject non-skin, occluded, clipped, and strongly specular pixels using video-derived evidence. Measure retained skin area as well as patch count.
5. Add OMIT as an independent estimator using the same frontend and temporal readout. Keep GREEN/POS/CHROM as controls; ICA remains a separate candidate under the project plan.

More patches do not automatically provide independent noise samples. Control for total skin area and compare pooling RGB before extraction with combining independently extracted patch signals. Keep those as separate ablations.

**Datasets:** primary comparison on SRMC; secondary checks on raw UBFC and H.264 stress at approximately 0.15 bpp with approximately one-second GOP. Keep an HEVC condition to avoid choosing a method specialized to one encoder. Expanding eligible UBFC DATASET_2 can proceed alongside these experiments.

**Decision:** retain improvements supported on SRMC without an unacceptable loss in synchronized-data performance or coverage. Record frontend CPU cost at each patch count. External stress performance supports interpretation but does not replace target-domain selection.

## Experiment 3 — Follow changing frequency across the full recording

Use the improved extraction from Experiment 2. Test temporal candidate tracking if spectra contain competing peaks or evidence of frequency variation.

- Retain several distinct candidates per window and their spectral strengths, rather than committing immediately to the largest peak.
- Score candidates using patch support, spectral prominence, and video-derived motion/illumination evidence.
- Compare independent window selection with a simple trajectory tracker that softly penalizes implausible jumps. Allow rising, falling, and steady trajectories; do not impose a task-specific decline or anchor estimates near 84 bpm.
- Compute the clip prediction from the selected trajectory using the temporal aggregation established earlier. Also compare against the same aggregation without tracking.
- Add patch-spectrum clustering as a separate ablation only if heterogeneous patch signals justify it. Shared lighting can produce a false consensus.

For SRMC, evaluate the final clip prediction against its label. Do not penalize every window for differing from that label. Use synchronized UBFC references for window-level tracking accuracy and repeated decoys for any reference-assisted recoverability analysis.

**Decision:** keep tracking/clustering only if it improves independent clip-level metrics. When spectra provide no distinguishable candidate structure and tracking gains do not generalize, skip further tracker complexity and proceed to Experiment 4.

## Experiment 4 — Learn the clip-level readout from the supplied GT

**Priority before a large neural model.** One scalar label per video can supervise a scalar video prediction. It cannot provide a genuine waveform or a separate label for each crop/window.

Start with a small, regularized model on features computed entirely from RGB evidence:

- First candidate: nonnegative temporal weights over early/middle/late summaries, constrained to sum to one. Use one globally learned set of weights; the equal-weight model is the baseline.
- Next candidate if needed: ridge or another deliberately low-capacity regressor over a small fixed feature set, such as method-specific clip estimates, temporal spread/slope, spectral ambiguity, and spatial agreement. Fit missing-feature handling using training data only.
- Evaluate scalar absolute-error or Huber training loss and both MAE/r at selection. Do not optimize Pearson alone, which can hide scale or bias errors.

Each recording contributes one target and one loss. Fit on SRMC training subjects using grouped folds; fit any stacked model from out-of-fold upstream predictions when the upstream stage is also learned. Compare with the unlearned readout, constant baseline, and a shuffled-label training control.

A positive affine calibration alone cannot improve Pearson r; it may improve MAE. Claims of improved tracking require a genuine held-out correlation gain from additional video information.

**Decision:** prefer the smallest readout that generalizes. Reject a model that only shrinks predictions toward the label median, exploits recording identifiers, or improves only its training score. Learned temporal weights are a predictive mapping, not proof of how the organizers measured GT.

## Experiment 5 — Small temporal model, if classical extraction plus readout remains insufficient

Use a compact representation: time × skin patch × RGB, or time × patch × frequency evidence. Preserve real sampling time and duration. A small temporal convolutional model with masked pooling can produce one HR per recording without retaining full video frames.

Train with the supplied SRMC scalar label applied only to the final recording prediction. If processing a clip in chunks, aggregate chunk representations before applying the loss. Do not assign the same GT independently to every short crop, particularly for recovery clips. Do not time-warp a video while keeping its HR label unchanged.

Use grouped splits, low model capacity, early stopping, a fixed small search budget, and multiple training seeds. Data are limited; thousands of overlapping windows do not create thousands of independent labeled subjects.

If synchronized external training data are already permitted, waveform pretraining followed by clip-level adaptation is another candidate. Expanding datasets or obtaining a reference waveform is not a prerequisite for the scalar-label route. EfficientPhys-style waveform learning requires its appropriate supervision; a clip-level architecture inspired by spatial-temporal HR regression [7] is a different option, not a drop-in claim of compatibility.

**Decision:** compare against Experiment 4 on the same subjects and coverage, then measure Pi runtime. Keep the classical estimator as the deployable candidate if the neural approach does not justify its cost. Do not prioritize STVEN-style enhancement without new evidence of a compression-specific benefit.

## Experiment 6 — Recalibrate confidence and freeze the final candidate

Revisit confidence once the estimator changes. Fit quality thresholds on training data and select them on validation. Report both retained clips and retained time, including whether rejected windows disproportionately occur at the beginning or end of task videos.

For an intended whole-video average, quality weighting changes the temporal quantity being estimated. Prefer improving pulse selection and reporting time coverage before aggressively dropping intervals. Do not silently fill unsupported periods with a default or stale HR.

Measure paired MAE/r, within ±5 bpm, bias, and coverage on SRMC overall and its predefined strata. Keep the constant baseline in every result table. Check raw UBFC and fixed stress conditions; CHILL is a later optional robustness dataset, not a prerequisite.

Profile the complete pipeline on the actual Raspberry Pi: frame processing, extraction, readout, memory, and latency. A complete-video estimate is available after recording ends; distinguish that delay from rolling live HR latency. Offline retrospective tracking must not be presented as a zero-look-ahead live estimator.

Stream frames and retain bounded RGB/features or rolling statistics, not unbounded frame history. Set explicit duration limits or chunk processing for full-recording methods. Preserve identity resets and gap handling.

Freeze the final model, configuration, thresholds, and protocol, then evaluate the untouched held-out subjects once. Existing validation results are not a substitute for this final evaluation.

## Execution order and first deliverable

1. Freeze the current baseline and evaluation populations.
2. Run Experiment 1 on existing cached data: median versus temporal mean versus robust mean versus whole-record spectrum.
3. Run Experiment 2's spatial ablations using the selected temporal readout.
4. Test Experiment 3's frequency trajectory and clustering only where evidence justifies them.
5. Fit Experiment 4's small clip-level readout using the supplied GT.
6. Test Experiment 5's small temporal model if necessary.
7. Recalibrate confidence and complete Experiment 6's Pi and held-out evaluation.

The first deliverable should be one paired comparison table for Experiment 1 on SRMC train/validation, with identical clips, the constant baseline, HR-range and Resting/task breakdowns, clip/time coverage, and subject-bootstrap confidence intervals. No new dataset, organizer reply, or large model is required to begin.

Candidate architecture: entire RGB recording → tracked skin RGB traces → pulse/frequency evidence over time → temporal or learned recording-level aggregation → one HR with coverage and confidence. A rolling live estimate is an additional output with its own time interval.

The experiment sequence targets the supplied clip-level labels directly while preserving a testable connection to pulse information. It does not promise a particular MAE or correlation before measurement.

## Reference papers

### Local sources

- [Official FaceVitals competition document](<../../references/SP Cup 2027 - Official Document.pdf>): scope, constraints, evaluation, and submission requirements.
- [de Haan and Jeanne, 2013](<../../references/Classic - CHROM, de Haan (2013).pdf>): original CHROM method.
- [Wang et al., 2017](<../../references/Classic - POS, Wang (2017).pdf>): POS and the skin reflection model.
- [Verkruysse et al., 2008](<../../references/Classic - GREEN, Verkruysse (2008).pdf>): ambient-light remote plethysmography and GREEN foundation.
- [Altman and Bland, 1983](<../../references/Statistics - Method Comparison, Altman-Bland (1983).pdf>): agreement and measurement comparison; correlation alone does not establish agreement.
- [Local reference index](../../references/README.md): additional supplied papers and locally missing neural references.

### Additional primary research

1. Álvarez Casado and Bordallo López. **Face2PPG: An Unsupervised Pipeline for Blood Volume Pulse Extraction From Faces.** IEEE JBHI, 2023. [Author-hosted full text](https://oulurepo.oulu.fi/bitstream/handle/10024/46649/nbnfioulu-202312123660.pdf?isAllowed=y&sequence=1).
2. Li et al. **Lighting effects on optimal facial regions for remote heart rate measurement.** npj Cardiovascular Health, 2026. [Article](https://www.nature.com/articles/s44325-026-00140-7).
3. Boccignone et al. **Enhancing rPPG pulse-signal recovery by facial sampling and PSD Clustering.** Biomedical Signal Processing and Control, 2025. [Full text](https://iris.unimore.it/retrieve/handle/11380/1363726/714044/1-s2.0-S1746809424012163-main.pdf).
4. Acharya et al. **The reliability of remote photoplethysmography under low illumination and elevated heart rates.** npj Digital Medicine, 2025. [Full text and data availability](https://pmc.ncbi.nlm.nih.gov/articles/PMC12678791/).
5. Yu et al. **Remote Heart Rate Measurement From Highly Compressed Facial Videos: An End-to-End Deep Learning Solution With Video Enhancement.** ICCV, 2019. [Full text](https://openaccess.thecvf.com/content_ICCV_2019/papers/Yu_Remote_Heart_Rate_Measurement_From_Highly_Compressed_Facial_Videos_An_ICCV_2019_paper.pdf).
6. Liu et al. **EfficientPhys: Enabling Simple, Fast and Accurate Camera-Based Cardiac Measurement.** WACV, 2023. [Full text](https://openaccess.thecvf.com/content/WACV2023/papers/Liu_EfficientPhys_Enabling_Simple_Fast_and_Accurate_Camera-Based_Cardiac_Measurement_WACV_2023_paper.pdf).

7. Niu et al. **RhythmNet: End-to-End Heart Rate Estimation From Face via Spatial-Temporal Representation.** [Author preprint](https://arxiv.org/abs/1910.11515). Supports spatial-temporal representations and temporal HR aggregation as research directions; the proposed clip-only supervision above is an adaptation, not a claim about the original training protocol.

The proposed experiment sequence is a synthesis for FaceVitals. Results from these papers were obtained under their own datasets and protocols and should not be treated as expected improvements over the baseline above.
