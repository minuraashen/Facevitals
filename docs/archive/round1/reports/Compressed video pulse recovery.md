# Compressed video pulse recovery

Research review and proposed experiments, 2026-12-02. No new estimator was implemented or evaluated during this review. Existing source, configurations and evaluated test results remain unchanged. The teammate branches were fetched and inspected without checking them out or merging them.

## Recommendation

Further research is justified because several materially different approaches remain untested: compression-specific decomposition of GREEN, geometrically defined full-face sampling, RGB spatial second moments, and externally waveform-supervised image models. The previous small CNN learned a scalar HR from pooled RGB on SRMC; its failure does not evaluate these representations or external supervision. Keep its stopping rule for further scratch scalar-label neural searches.

Use R0-CHROM as the fixed current baseline and V4-CHROM as a secondary comparator. Begin with the inexpensive GREEN+SSA reproduction, followed by one isolated full-face geometry change from the teammate's preprocessing branch. Test 2SR on that geometry only after verifying the extraction. Finally admit one frozen external waveform model if checkpoint provenance and runtime feasibility checks pass. Background regression and learned enhancement are conditional follow-ups, not simultaneous additions.

This is a new development phase. The completed SRMC test remains an historical evaluation of the old candidates. Do not tune against it, rename it, repartition it or present another score on it as fresh confirmation. Also check what subjects each teammate has already used before designating any branch-specific split as untouched. New independent generalisation evidence requires genuinely unused groups or a suitable external dataset that was not used to train or select the new method.

## What the research actually demonstrates

### GREEN with singular spectrum analysis: first reproduction

Zhao et al. specifically studied pulse extraction from compressed videos. Their framework uses GREEN, filtering, singular spectrum analysis (SSA), component reconstruction and spectral refinement. It differs from the plain GREEN already tested here. The experiments covered 55 videos from 18 adults, 640×480 at 30 fps, four codecs and bitrates from 100 to 20,000 kbps. Their reported “precision” averages proportions within several small HR-error tolerances; it is not MAE. Performance at low bitrates in stationary recordings does not establish success at 10 fps or on SRMC. Component and spectral selection must use the method's own signal, never the supplied HR label. [Original CVPR Workshops 2018 paper](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w27/Zhao_A_Novel_Framework_CVPR_2018_paper.pdf)

This deserves an early test because current trace caches can support it, and D41 found the troublesome codec offset primarily in red and blue. That mechanism motivates testing a stronger single-channel method, but does not establish that native SRMC has the same artefact or that GREEN contains recoverable pulse everywhere. SSA also has a failure mode: reconstruction can strengthen a periodic artefact. Null and reference-aligned checks are essential.

### Spatial subspace rotation: retain information pooling loses

2SR estimates temporal rotation of the spatial RGB subspace. It uses a per-frame uncentred second-moment matrix rather than only three channel means. Its original study used 54 uncompressed videos and depended on a suitable skin mask; it is not direct proof of compression robustness. [Original 2SR paper](https://sstuijk.estue.nl/publications/tbme15-2SR.pdf)

An implementation can accumulate the six distinct entries of the symmetric 3×3 matrix, together with pixel counts and means. This needs another frontend extraction because means cannot reconstruct second moments. It need not retain full video history. Small matrices suggest a feasible CPU experiment, but total pixel-processing cost and numerical stability require measurement. Compression and changing masks may corrupt the spatial subspace, so this is a new representation hypothesis, not an assumed upgrade.

### External waveform models: a different learning problem

EfficientPhys-C retains image structure and learns temporal pulse information using image differences and temporal shifts. The official toolbox supplies a PURE-trained inference configuration referencing a checkpoint, 72×72 crops, 30 Hz input and 180-frame chunks. Reproduce those settings before adaptation; a pooled RGB trace is not a substitute for that input. Weight download, detailed training provenance and execution were not verified in this review. [WACV 2023 paper](https://openaccess.thecvf.com/content/WACV2023/papers/Liu_EfficientPhys_Enabling_Simple_Fast_and_Accurate_Camera-Based_Cardiac_Measurement_WACV_2023_paper.pdf), [official inference configuration](https://github.com/ubicomplab/rPPG-Toolbox/blob/main/configs/infer_configs/PURE_UBFC-rPPG_EFFICIENTPHYS.yaml)

TS-CAN is a possible substitute if the first checkpoint fails admission checks, rather than another unrestricted model search. Its paper reports 12 ms/frame on a Firefly-RK3399 CPU with TVM compilation. That is not Raspberry Pi performance or evidence for the project's Python implementation. [TS-CAN paper](https://proceedings.neurips.cc/paper/2020/file/e1228be46de6a0234ac22ded31417bc7-Paper.pdf)

External pretraining is no guarantee: MMPD's official results report PURE-trained TS-CAN at approximately 13.94 bpm MAE/r 0.20 and EfficientPhys at 14.03/r 0.17 on its full dataset. Those figures illustrate domain-shift risk; they are not predictions for SRMC. [Official MMPD results](https://github.com/McJackTang/MMPD_rPPG_dataset)

### Pulse-specific enhancement: promising, later and more expensive

STVEN+rPPGNet trains video enhancement for the pulse task. Its MAHNOB-HCI comparison improves MAE from 5.51 to 4.03 bpm and r from 0.78 to 0.88, but includes target-dataset training. It is not a frozen transfer result. The author repository leaves data loading and preprocessing work to users, and its research-use README language needs reconciling with its displayed licence before reuse. [ICCV 2019 paper](https://arxiv.org/pdf/1907.11921), [author code](https://github.com/ZitongYu/STVEN_rPPGNet)

Comas et al.'s pulse-signal magnification work is directly relevant, but its COHFACE MAE of 0.70/r 0.98 follows within-dataset adaptation using PPG. The cross-database result in the same report is 10.42/r −0.07. SRMC lacks that waveform supervision, so the headline figure is not a realistic promised outcome. An official ready-to-run checkpoint was not verified. [Full paper with transfer and adaptation tables](https://arxiv.org/html/2405.02652v1)

Compression augmentation should also be tested, not assumed effective: a 2024 RPNet/TS-CAN study found no particular benefit from identical training/testing compression levels in its experiments. [Primary study](https://library.imaging.org/admin/apis/public/api/ist/website/downloadArticle/ei/36/10/IPAS-248)

## Findings from the teammate branches

Reviewed tips: `origin/round1-preprocessing` at `b31ea6ed32f989a00308837fa44ba62546d22c2f` and `origin/base_architecture` at `c8c6b7d64d81464b64d1f40d628dd9910d836caa`. References below identify files on those revisions, not necessarily files in the current working tree. Their tests and experiments were not rerun.

| Component | Potential contribution | What must be isolated or corrected |
|---|---|---|
| Geometric full-face skin region | Face oval excluding eyes, brows and lips, with erosion; genuinely different from V4's small patches | Port geometry alone first, retaining current timestamps, identity and failure handling |
| Warm-up skin-colour model | Per-track chromaticity Mahalanobis classifier | Frozen classifier parameters still give changing pixel membership; measure turnover and reset correctly |
| Background RGB and motion references | Candidate measurements of illumination and codec interference | Align timestamps; reject face-contaminated or missing references; verify pulse preservation |
| Fusion, Viterbi and final prior | Alternative estimator structure | They change more than extraction and can obscure the source of gains; defer |

The geometric mask is in `round1-preprocessing:src/facevitals/roi/regions.py:46–104`; the fitted colour model is in `roi/skin_model.py:33–112`. Its background fallback can use a whole-frame mean containing the face (`roi/reference.py`), so it is not guaranteed to be a pulse-free nuisance measurement.

Several differences prevent comparing headline scores directly:

- The base branch's frozen metadata reports 238 training videos/161 groups and its documentation describes a different test population. Exact overlap with the current study has not been audited.
- Its C5 sender uses resizing, temporal averaging and disabled B-frames; an on-device-traces variant bypasses video compression. These differ from the already evaluated frame-skip-plus-compression C5. See `base_architecture:docs/14_architecture.md` and `facevitals/constraints.py`.
- `base_architecture:facevitals/pipeline.py:38–51` applies a confidence-dependent final prior even when backend `prior_gamma=0`; frozen `gamma_max` is 0.75. Compare raw extraction separately from prior-adjusted output.
- `base_architecture:facevitals/hr.py` interpolates missing samples, fills remaining gaps, and uses all windows if none passes its validity threshold. Such fallbacks must not be imported into the current valid/invalid contract. Global Viterbi also uses future windows and needs explicit latency treatment.
- `round1-preprocessing:tools/evaluate_hr.py:164–195` selects a calm segment but then takes the last N background samples; an earlier selected segment can therefore receive the wrong reference interval. Its constant is calculated from evaluated labels rather than fixed training labels. Its harmonic SNR scoring also has the frequency-comparability issue already addressed in the current D30.

These are reasons to borrow individual components through the established benchmark, not reasons to dismiss the branch work. The full-face geometry and correctly aligned nuisance measurements are the strongest reusable ideas found.

## Bounded experiment order

Before running anything, register the candidates, common clips/groups, preprocessing, readout, practical improvement margin, allowed clean-data degradation, coverage requirement and CPU budget. Use supplied SRMC train/validation for explicitly exploratory target-domain work. Keep every version of a source subject together when producing compressed variants. Measure native SRMC separately from controlled stress data.

**1. Reproduce GREEN+SSA from existing traces.** Compare plain GREEN, the paper's SSA reconstruction/refinement and fixed R0-CHROM; V4 remains a secondary baseline. First establish behaviour on real externally referenced clean/compressed recordings and synthetic mathematical controls. Test the original C5 plus no-B-frame diagnostic encodes, without replacing the original recipe. Use real high-HR examples where available and synthetic frequencies around 150 bpm to check that the method does not merely remove legitimate high pulse rates. Stop this family if it fails to beat plain GREEN and show useful pulse recovery under stress, or merely produces narrow periodic output under null inputs. An external gain alone does not justify replacing R0 on SRMC.

**2. Test full-face geometry with CHROM unchanged.** Port only the teammate's eroded geometric mask. Keep the current channel processing, window, validity semantics and clip aggregation. Compare against R0 and V4 with paired group metrics, coverage, retained area and runtime. Do not add the colour classifier, calm-segment selection, regression, fusion or population prior in the same experiment. This can test whether larger consistently placed skin regions help, including at QVGA; independent-pixel noise averaging is not guaranteed for coherent codec noise.

**3. Test 2SR on the same verified mask.** Cache raw means and spatial second moments together, then compare mask+CHROM versus mask+2SR. This separates changing the representation/estimator from changing skin geometry. Check near-degenerate eigenspaces and mask changes. If the geometry experiment fails on accuracy but still provides valid measurements, 2SR remains a distinct hypothesis; do not conceal the failed geometry result. Stop after one documented implementation/configuration rather than sweeping many decomposition families.

**4. Admit one externally pretrained EfficientPhys-C waveform model.** First verify accessible weights, licences, training provenance and absence of evaluation-subject overlap. Reproduce its published preprocessing and an external reference check. Evaluate frozen weights on SRMC development videos, without SRMC fine-tuning or treating the clip label as every window's true HR. For native 10-fps input, any resampling to a checkpoint's 30-Hz interface must be recorded; it cannot restore missing temporal information. Report finite-window latency and whole-pipeline CPU/RAM, not only neural inference. Only a promising waveform-transfer result would justify a separately registered compression-adaptation study.

**Conditional follow-up: background RGB nuisance regression.** Proceed only if label-free diagnostics show measured coherence between a genuinely non-face reference and the interfering signal. Use red and blue as well as green. Compare aligned-reference removal against a sham-reference control and verify real pulse preservation, especially near the codec frequency. A whole-frame mean or a blind 2.5-Hz notch can remove physiology. This experiment might address simulated C5 without solving native SRMC.

For every comparison report MAE, RMSE, r, bias, within-5 accuracy, clip/update coverage, paired group intervals and a training-derived constant on identical clips. Pulse-specific external checks need synchronised references; SRMC reference-assisted diagnostics need decoys. Never select components or ROIs by closeness to the supplied HR during inference. Count patient groups rather than augmented clips as independent observations.

## Practical limits and deliverables

Re-encoding an already damaged SRMC video with a better codec cannot restore information previously discarded. Generic denoising or magnification is not automatically pulse-preserving. Likewise, a convincing waveform or improved MAE from a population prior does not establish recovery of a physiological signal.

The immediate deliverable should be one small, reproducible GREEN+SSA comparison and one geometry-only branch comparison, with shared evaluation and measured cost. Later steps depend on those results and implementation feasibility. No examined method has verified Raspberry Pi performance in this project, and no publication establishes a low SRMC MAE for these candidates. Preserve the current engineering fallback while investigating them; any new success is development evidence until evaluated on genuinely unused data.
