# Efficient alternative pulse extractors

## Which genuinely different representations deserve another experiment?

### Takeaway
The failed pooled-RGB CNN does not test pixel-level waveform extraction. Two bounded alternatives are spatial second moments (2SR) and an externally pretrained, frozen image-based waveform extractor. These are research hypotheses, not demonstrated SRMC improvements.

### Cited Findings
- 2SR estimates temporal rotation of the RGB spatial subspace using a per-frame uncentred second-moment matrix, rather than average RGB traces. Its original evaluation used 54 uncompressed videos and depended on a well-defined skin mask. Algorithm 1 and the acquisition protocol are available in the authors' manuscript. It is not a demonstrated compressed-video solution. [2SR original paper](https://sstuijk.estue.nl/publications/tbme15-2SR.pdf)
- EfficientPhys-C uses image differences, normalisation, 2D convolutions, attention and temporal shifts to estimate a pulse derivative. This retains spatial information absent from pooled RGB. [WACV 2023 paper](https://openaccess.thecvf.com/content/WACV2023/papers/Liu_EfficientPhys_Enabling_Simple_Fast_and_Accurate_Camera-Based_Cardiac_Measurement_WACV_2023_paper.pdf)
- The official Toolbox's PURE-trained EfficientPhys inference config specifies 72×72 face crops, 30 Hz, 180-frame chunks, frame-depth 10, and `PURE_EfficientPhys.pth`. Reproduce that preprocessing before adapting it. Do not replace the crop with 1×1 RGB or silently assume the paper's claimed absence of preprocessing describes this released checkpoint. [Official inference config](https://raw.githubusercontent.com/ubicomplab/rPPG-Toolbox/main/configs/infer_configs/PURE_UBFC-rPPG_EFFICIENTPHYS.yaml)
- TS-CAN is an optional second frozen model, with appearance/motion branches. Its authors measured TS-CAN at 12 ms/frame on Firefly-RK3399 CPU using TVM compilation; that is not a Raspberry Pi or Python-runtime promise. [NeurIPS paper](https://proceedings.neurips.cc/paper/2020/file/e1228be46de6a0234ac22ded31417bc7-Paper.pdf)
- A matching PURE-trained TS-CAN configuration specifies 72×72 images and both difference-normalised and standardised inputs. [Official config](https://raw.githubusercontent.com/ubicomplab/rPPG-Toolbox/main/configs/infer_configs/PURE_UBFC-rPPG_TSCAN_BASIC.yaml)
- Failure on realistic domains remains plausible: the MMPD authors report PURE-trained TS-CAN MAE 13.94/r .20 and EfficientPhys 14.03/r .17 on their full dataset. Their results cannot be transplanted to SRMC. [Official MMPD results](https://github.com/McJackTang/MMPD_rPPG_dataset)

### Inferences
- Ranking: first a single 2SR reproduction if the team can produce stable masks and per-frame second moments; concurrently or next one frozen PURE-trained EfficientPhys-C benchmark. TS-CAN only as the second and final preregistered external model, not a model zoo sweep.
- 2SR needs no full-frame history: accumulate six unique entries of the symmetric RGB second-moment matrix per frame, plus counts, then retain a bounded history of eigensystems. Preserve the existing raw means too. Matrix normalisation, near-degenerate eigenspaces and mask changes require explicit numerical checks. This is a mathematical implementation deduction, not a measured Pi cost.
- Existing averaged RGB cannot reconstruct those second moments. Re-extraction is needed for 2SR; neural image inference likewise requires a bounded crop stream.
- Reproduce published inference first on an external dataset not used to train that checkpoint. Then use paired clean/compressed versions with exact PPG timing, holding compression settings and readout fixed. Include SRMC development performance as target-domain evidence; its used test cannot become a fresh test by renaming folds.
- D37's stopping rule should remain on scratch scalar-HR neural search. A new explicitly documented study may test externally waveform-supervised frozen weights. No SRMC fine-tuning, architecture sweep, pseudo-waveform labels, or test-time adaptation in the initial comparison.
- Pin checkpoint/code hashes and verify training datasets, subjects, licences and duplicates. A UBFC-trained checkpoint evaluated on UBFC is not independent evidence. Record finite-window latency; temporal shifts may use frames on both sides inside a chunk.

### Gaps
- No examined source establishes good EfficientPhys-C or 2SR performance on SRMC, its camera processing, or the exact C5 B-frame artefact. Pi throughput remains unmeasured.
- Pretrained checkpoint availability is documented, but no weight file was downloaded or executed during this review. A checkpoint's detailed training subjects and preprocessing provenance need verification before experiment admission.

## Are new patch or self-supervised methods ready to prioritise?

### Takeaway
A 2026 PatchPCA preprint is directly relevant but should be treated as a low-cost exploratory reproduction, not established proof of a universal compression fix. Self-supervised learning is a later option because codec periodicity is a competing signal.

### Cited Findings
- The June 2026 PatchPCA/SAC preprint studies four-patch covariance and codec-dependent behaviour. Its P-Hybrid combines forehead CHROM with half-weighted PCA residuals; the 0.5 weight was chosen after qualitative inspection. It reports limits under MPEG-4, motion and source-codec changes, and says the SAC statistic mostly separates codec families rather than predicting subjects. [Full preprint](https://arxiv.org/html/2606.04198v1)
- Author code is publicly linked, enabling an audit before reproduction. [Author repository](https://github.com/baachraf/patchpca-codec-rppg)
- Contrast-Phys uses same-video spatiotemporal spectral similarity and cross-video dissimilarity without waveform labels; its published implementation is available. [ECCV paper page](https://www.ecva.net/papers/eccv_2022/papers_ECCV/html/205_ECCV_2022_paper.php), [author code](https://github.com/zhaodongsun/contrast-phys)
- Contrast-Phys+ extends to partial or misaligned waveform supervision. This is not equivalent to possessing one scalar SRMC HR label per clip. [TPAMI paper](https://doi.org/10.1109/TPAMI.2024.3367910)

### Inferences
- PatchPCA's retained patch matrix offers a different hypothesis from median patch HR or pooled RGB; audit component selection for GT use before adoption. Do not copy its 150-bpm upper band into FaceVitals: that could artificially hide C5's 150-bpm artefact while excluding genuine high HR.
- Codec artefacts can be temporally periodic and spatially shared. Consequently a self-supervised consistency objective needs null controls and cross-codec validation; consistency alone does not identify blood pulsation. This is a risk inferred from the loss and the project's measured C5 failure, not a claim that Contrast-Phys necessarily fails.
- Generic ICA/PBV/LGI sweeps on the same pooled traces rank below representation changes: they do not recover discarded spatial information. They may serve as fixed baselines, not an open search for a winning combination.

### Gaps
- PatchPCA is a single preprint with no independent replication found here. Its author claims should not be presented as established causal laws or as SRMC-specific findings.
- Neural enhancement/magnification is covered by the companion compression literature review; merely making a waveform look stronger cannot validate it.
