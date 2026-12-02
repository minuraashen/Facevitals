# Local audit: pigmentation, normalisation, and forehead markings

## Is channel DC already handled?

### Takeaway
Yes: CHROM and POS already divide each RGB channel by its own temporal mean in their short extraction windows. This is DC normalisation, not proof that low photon signal, colour-dependent noise, occlusion, or demographic disparities are solved.

### Cited Findings
- CHROM uses `mean = seg.mean(axis=0)` then `rn, gn, bn = (seg / mean).T`, before the 3R−2G and 1.5R+G−1.5B projections. It bandpasses the projected components and combines their standard deviations. — [chrom.py](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/rppg/classical/chrom.py:46)
- POS similarly computes means per channel/window then divides before projection; its output is mean-centred. — [pos.py](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/rppg/classical/pos.py:36)
- Raw 0–255 RGB is preserved in the extractor and normalisation belongs to the estimator. — [extract.py](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/roi/extract.py:12); [PROJECT_PLAN.md](/Users/lahirujayaweera/projects/Facevitals/docs/PROJECT_PLAN.md:45)
- The deployed V4 config excludes any pixel whose minimum channel is ≤5 or maximum channel ≥250. Each of all 21 constituent patches must have ≥50 retained pixels and adequate frame visibility. — [config](/Users/lahirujayaweera/projects/Facevitals/configs/deployment/round1_classical_v4.yaml:35); [extract.py](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/roi/extract.py:101)

### Inferences
- For I(t)=D+A(t)+N(t), division by the channel mean gives approximately 1+A/D+N/D. Adding another identical DC normalisation is not a targeted missing correction. The effect on noise needs measurement.
- The fixed pixel thresholds could interact with genuinely low digital channel values, lighting and quantisation. They do not establish a skin-tone bias by themselves. Count exclusions separately by R/G/B and reason before changing thresholds.

### Gaps
- No current direct measured sensor-linear photon level, reflectance calibration or independently established pulsatile AC amplitude by tone was found. Image brightness is not a direct pigmentation measurement.

## Are skin-tone disparities and forehead markings already addressed?

### Takeaway
The dataset has genuine supplied coarse skin-tone labels and one earlier diagnostic reported no subgroup difference, but neither establishes equal performance. There is no explicit bindi/pottu or cosmetic-mark exclusion in the current extractor.

### Cited Findings
- SRMC metadata supplies Dark / Medium Fair / Fair; the adapter identifies this as the SRMC three-level scheme. Some inconsistent within-subject labels are majority-resolved and flagged. These are not Fitzpatrick labels. — [DATASET_DESIGN.md](/Users/lahirujayaweera/projects/Facevitals/docs/DATASET_DESIGN.md:44); [srmc.py](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/datasets/srmc.py:34)
- A prior HR diagnostic states lighting, task and skin-tone groups showed no difference; it is an old R0 signal diagnostic, not a new V4 fairness analysis with independent validation. — [ROUND1_WORKPLAN.md](/Users/lahirujayaweera/projects/Facevitals/docs/ROUND1_WORKPLAN.md:69)
- The extractor's pixel mask is polygon inclusion plus channel clipping exclusions. There is no semantic skin, cosmetics, bindi, eyebrow or hair detector in this path. — [extract.py](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/roi/extract.py:79)
- V4 patches 00–05 are a 3×2 forehead grid; 06–17 cheeks; 18 glabella; 19–20 nasal dorsum. Patch 18 is between eyebrows. Actual marking overlap must be observed; anatomy alone cannot establish it. — [landmarks.py](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/vision/landmarks.py:85)
- D35 removed the TOP forehead row 00–02. It retained patch 18 and the other forehead row. This tested the hairline geometry concern, not explicit central forehead markings. — [DECISIONS.md](/Users/lahirujayaweera/projects/Facevitals/docs/DECISIONS.md:31)
- D33's previous geometry/colour audit found top-row outside-oval issues and possible hair; it did not visually verify bindi overlap. — [DECISIONS.md](/Users/lahirujayaweera/projects/Facevitals/docs/DECISIONS.md:37)
- Project plan explicitly says dark skin alone must not be a rejection criterion. Dataset design forbids inferring demographic categories from appearance. — [PROJECT_PLAN.md](/Users/lahirujayaweera/projects/Facevitals/docs/PROJECT_PLAN.md:47); [DATASET_DESIGN.md](/Users/lahirujayaweera/projects/Facevitals/docs/DATASET_DESIGN.md)

### Inferences
- A marking that is not clipped can enter the pooled signal; magnitude depends on its area, its colour and movement relative to the ROI. Static DC normalisation does not guarantee removal of its effects. A tiny mark outside all sampled patches may have no effect at all.
- Do not label all UBFC participants light-skinned or infer ethnicity from either dataset. Use documented tone annotations, counts, and exposure-related variables. Current source comparisons confound skin properties with camera, compression, task and reference quality.

### Gaps
- No existing annotation of marking presence, size or patch overlap was found. No images were inspected in this audit. Do not claim these marks actually contaminated a particular clip yet.
- The workplan's coarse negative tone result needs per-group counts and uncertainty; absence of detected difference is not equivalence.

## What bounded next step is justified before D39?

### Takeaway
Defer D39 briefly for one development-only audit of the concrete untested marking/pixel-exclusion hypothesis; do not reopen neural searches or add ethnicity-specific correction. Run a method ablation only if that audit establishes actual input contamination or unequal exclusions.

### Cited Findings
- D38 freezes V4; D39 is registered but still awaiting go-ahead; D40 documents 72% V4 QVGA coverage and the catastrophic C5 failure. — [DECISIONS.md](/Users/lahirujayaweera/projects/Facevitals/docs/DECISIONS.md:9)
- D41 provides strong evidence for B-frame pattern × frame-rate interaction in simulated C5. The no-B-frame condition restores accuracy but remains supplementary, and the text explicitly acknowledges reconstruction-error confounding. This does not explain original baseline SRMC errors. — [DECISIONS.md](/Users/lahirujayaweera/projects/Facevitals/docs/DECISIONS.md:12)
- SRMC has one HR reading per clip and uncertain temporal interval, whereas UBFC provides synchronised time series. — [DATASET_DESIGN.md](/Users/lahirujayaweera/projects/Facevitals/docs/DATASET_DESIGN.md:44); [DATASET_DESIGN.md](/Users/lahirujayaweera/projects/Facevitals/docs/DATASET_DESIGN.md)

### Inferences
1. Freeze a short audit protocol first. On SRMC train only, obtain counts/groups and MAE, r, bias, within-5, clip/update coverage by supplied tone, with group uncertainty. Inspect lighting, codec/resolution, HR range and ROI size as confounders; avoid overfitting a multi-factor statistical model with tiny cells.
2. Select a bounded training subset independent of HR error, balanced across supplied tones and recording/lighting conditions. With appropriate privacy/consent handling, locally inspect sparse frames with ROI overlays, recording only marking presence, actual pixel/patch overlap, hair, and exclusion fractions. Do not show/export identifying frames. Annotation is visible occlusion, not demographic inference. Existing mean-RGB caches cannot identify where a dot was inside a patch.
3. Measure raw per-channel DC, temporal variation/DC (label it variation, not pure pulse AC), clipping fractions, valid pixel count and noise proxies. For SRMC any label-assisted spectral evidence needs decoy labels; synchronised UBFC can support real pulse-reference measures.
4. If a marking actually overlaps patch 18 (or other known patches), pre-register ONE fixed exclusion layout based on geometry/overlap, then replay existing per-patch caches. Include a matched-area unaffected-region exclusion control where feasible to distinguish specific contamination removal from generic area/composition effects. Apply same layout to marked and unmarked clips, never choose patches by GT. Compare common clips, coverage and per-tone results vs frozen V4/R0 and constant. Avoid an unrestricted patch search.
5. If clipping is implicated instead, use ONE justified alternative pixel rule as its own ablation, not combined with layout changes. Dynamic masks can create temporal RGB jumps; any new rule needs validity/stability checks and low-resolution coverage assessment.
6. If neither input issue is supported, close the audit and proceed with unchanged D39. If one change wins predeclared development criteria, version the candidate, repeat runtime parity and baseline/C4/C5 checks, amend D38/D39 before opening test. Existing validation is already explored; do not call it fresh confirmation. Keep C5 failure attached unless specifically solved by new evidence.

### Gaps
- No guarantee that addressing pigmentation-related noise or markings will improve SRMC MAE. This audit resolves a plausible untested extraction issue; it is not grounds to abandon stopping rules or reopen broad optimisation.
