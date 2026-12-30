# Teammate branch review

## Which branch ideas are genuinely useful?

### Takeaway
Borrow the full-face mask and background-reference concept as isolated experimental components. Do not merge either branch wholesale. Their estimators, populations, temporal behaviour and C5 simulations differ from the evaluated working-tree baseline.

### Cited Findings
- Reviewed remote tips `origin/round1-preprocessing` = `b31ea6ed` (displayed abbreviated `b31ea6e`) and `origin/base_architecture` = `c8c6b7d`, using read-only git show/log. No checkout, merge, private image or test-data inspection was performed. Current working-tree project plan, dataset design and architecture README were read; current extraction was inspected directly rather than assuming HEAD represents the user's work.
- The preprocessing branch defines an actual MediaPipe face-oval mask minus eyes/brows/lips, with 2% erosion. Current working-tree V4 uses 21 anchor-template patches and invalidates a pool if any component is invalid. This is a different area/mask hypothesis from adding more patches. Sources: `b31ea6e:src/facevitals/roi/regions.py:46–104`; current `src/facevitals/roi/extract.py:110–125`; current `src/facevitals/vision/landmarks.py:85`.
- The branch fits a chromaticity Mahalanobis ellipsoid from warm-up cheek pixels. Model parameters are frozen, but pixel membership is recomputed each frame; freezing the classifier does not freeze the sampled pixel set. Sources: `b31ea6e:src/facevitals/roi/skin_model.py:33–112`; `b31ea6e:src/facevitals/roi/face_regions.py` `_measured`; `b31ea6e:tools/evaluate_hr.py:126–145`.
- Background patches are positioned outside face boxes and invalidated on overlap with detected faces. If both fail, the implementation uses a whole-frame mean that includes the face, so it is not guaranteed pulse-free. Source: `b31ea6e:src/facevitals/roi/reference.py` `pooled_mean_rgb`, `extract` (approximately lines 86 and 165 onward).
- The base branch already implements projected background/motion regression, geometric spectral fusion and Viterbi tracking. Its docs claim useful regression effects, but these are branch-reported results, not rerun here. Source: `c8c6b7d:facevitals/hr.py:180–300`; `c8c6b7d:docs/14_architecture.md:143–153`.

### Inferences
- First ablation: transplant only the geometric full-face mask into the current acquisition/identity/validity path, without the fitted colour classifier, new readout or prior. Keep CHROM, filters and aggregation fixed. Compare against R0 and V4 on current development clips and externally referenced clean/compressed clips. This isolates additional area and mask geometry; it may also avoid QVGA's all-small-patches-valid requirement, but that improvement needs measurement.
- Second, only if useful: frozen per-track skin classifier as a separate add-on. Measure membership turnover, retained area, temporal RGB distortion and actual HR. Per-clip warm-up fitting must use only past video, reset on identity changes and be described as video-only adaptation. Do not reuse one person's fitted colour model for a new track.
- A complementary bounded experiment should use explicitly non-face nuisance reference RGB to test whether background predicts chromatic codec/illumination artefacts before subtracting anything. Record red and blue, not only green. Keep unavailable references invalid; avoid whole-frame fallback. Compare actual pulse preservation against synchronised external PPG, including true HR near 150 bpm, before declaring an artefact-removal success.
- Slow-background subtraction (<0.5 Hz) can remove drift but is not a direct solution to the measured 2.5-Hz C5 artefact. In-band nuisance regression is a new hypothesis and risks removing true pulse when reference contamination/coincidence occurs.
- The full mask can also supply the 3×3 second moments needed for a single 2SR experiment, with per-frame raw means retained. Stable spatial sampling is more valuable than importing a whole alternative pipeline.

### Gaps
- The preprocessing docs' jitter reductions are small-clip proxies, not demonstrated HR improvement. The statement that noise averages as sqrt(pixel count) assumes sufficiently independent noise and need not hold for coherent compression artefacts. Sources: `b31ea6e:docs/preprocessing.md` “Region size” and “What is not established”.
- No tests from either branch were executed during this read-only research. The preprocessing branch has many synthetic unit tests; the reviewed base branch tree did not show a corresponding unit-test suite. Treat reported results as claims pending reproduction on common inputs.

## What prevents direct adoption or comparison?

### Takeaway
There are concrete evaluation and runtime differences to correct in any port. The team's promising headline scores do not establish superiority to current R0 on the same population and degradation.

### Cited Findings
- Base-architecture frozen metadata reports 238 training videos/161 groups. Its docs report a different 55-video/40-group test, versus the current 192-clip development comparison and 52-clip/29-group test. Exact overlap was not inspected. Sources: `c8c6b7d:config/round1_frozen.json` `trained_on`; `c8c6b7d:docs/14_architecture.md:80–91`. Do not call either branch's existing held-out set fresh evidence for the combined research programme without checking development exposure by both teammates.
- Its C5 sender downsizes, temporally averages and disables B-frames. An “on-device traces” variant bypasses video compression entirely. These are different conditions from current plain frame skipping plus original codec-pattern C5. Source: `c8c6b7d:docs/14_architecture.md` §3; `facevitals/constraints.py`.
- Despite backend `prior_gamma=0`, `pipeline.finalise` applies `gamma_max*(1-confidence)` to the clip spectrum; frozen gamma_max is .75. Thus “final” is prior-shrunk and must be separated from raw extraction in any comparison. Sources: `c8c6b7d:facevitals/pipeline.py:38–51`; `config/round1_frozen.json`.
- Missing per-ROI samples may be interpolated across long intervals, remaining nonfinite traces filled by column means, and if no window reaches 70% validity all windows are used anyway. Those behaviours conflict with the current failure-state intent. Source: `c8c6b7d:facevitals/hr.py:105–129,302–305`.
- Global Viterbi backtracking uses future windows. The frontend buffers frames until the next landmark keyframe. These need honest latency/causality treatment if ported, not a claim of instantaneous per-second updates. Sources: `c8c6b7d:facevitals/hr.py` `_viterbi`; `facevitals/extract.py` `_Branch.push`.
- The optional codec detector inspects frame-mean green and constructs green reference columns, whereas this project's measured C5 artefact is strongest in red/blue. It is frozen off in the branch's config. Source: `c8c6b7d:facevitals/hr.py:141–154`; `config/round1_frozen.json`.
- Preprocessing evaluation chooses a calmest window, then aligns background by taking the last N background samples. If the selected window is earlier, this is the wrong interval; its next check compares lengths, not timestamps after resampling. Source: `b31ea6e:tools/evaluate_hr.py:164–195`.
- That evaluator's constant is a leave-one-clip-out mean computed from the same evaluated reference array, not a fixed training-derived constant, and repeated-person labels can contribute. Source: `b31ea6e:tools/evaluate_hr.py:204–213`; `src/facevitals/evaluation/metrics.py:138–159`.
- Its spectral SNR includes fundamental and harmonic windows only within 0.7–3 Hz; higher fundamentals lose the harmonic contribution. This repeats the frequency-comparability issue already corrected in current D30. Source: `b31ea6e:src/facevitals/vitals/heart_rate.py:99–109`.

### Inferences
- Use branch code as a source of small components and hypotheses, preserving current timestamp, target-ID, bounded-buffer and failure-state contracts. Do not import its final prior, validity fallback or reporting baseline.
- Reproduce common development clips with identical GT joins and identity groups before comparing scores. This is internal exploration, not a new independent test. Freeze a separate external dataset before selecting new methods.
- Start with full-mask versus current-mask CHROM, then one RGB nuisance-reference test; defer fusion/tracking because their value depends on improved pulse evidence. A large combined branch transplant would make attribution impossible.

### Gaps
- Branch population overlap, duplicate exclusions, confidence-training leakage and result reproducibility need a future targeted audit before numerical comparisons. This review did not open private records or test predictions to infer overlap.
- Existing branch notes sometimes overstate causality (“pulse rather than label distribution,” “unknown label timing not dominant”) from association or failed timing comparisons. Those interpretations should not be imported as established findings.
