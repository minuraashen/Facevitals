# Compression-aware pulse recovery: literature and bounded experiments

## Which published methods address already-compressed video?

### Takeaway
There are materially different approaches left to test: single-channel structured denoising and externally supervised video-to-waveform recovery. Neither is equivalent to fitting a small scalar-HR network to pooled SRMC RGB. Published low errors on compressed datasets often depend on target-dataset waveform training and must not be presented as expected SRMC results.

### Cited Findings
- **Zhao et al., CVPR Workshops 2018, “A Novel Framework for Remote Photoplethysmography Pulse Extraction on Compressed Videos.”** GREEN bandpass → singular spectrum analysis (SSA), reconstructed-component selection → spectral masking, overlap-add. Authors deliberately avoid R/B because compression contaminates those channels. Evaluation: 18 adults, 55 one-minute videos, 640×480 at 30 fps, four codecs (x264/x265/vp8/vp9), target bitrates 100–20,000 kbps. Their “Precision” averages fractions within 0, 1, 2, and 3 bpm, not MAE. Stationary-case precision was maintained to about 320 kbps for three codecs; this is not a 10-fps C5 guarantee. Mask frequency comes from the method’s own preliminary HR, not supplied GT. [Primary paper](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w27/Zhao_A_Novel_Framework_CVPR_2018_paper.pdf)
- **Yu et al., ICCV 2019, STVEN+rPPGNet.** Task-aware spatiotemporal video enhancement feeds a waveform estimator. OBF has 100 subjects, 200 five-minute videos; experiments use 250/500/1000 kbps and subject-independent 10-fold evaluation. MAHNOB-HCI uses nine subject-independent folds: rPPGNet MAE 5.51, STVEN+rPPGNet 4.03 bpm, r 0.78→0.88. Enhancement was pretrained on OBF, but rPPGNet was trained on MAHNOB-HCI; these are not zero-shot target results. STVEN helps while the generic DnCNN denoiser hurts in their tests. Training uses P100; inputs include 128×128 video and 3D convolutions. [Primary paper](https://arxiv.org/pdf/1907.11921)
- **Comas et al., “Deep pulse-signal magnification…”**, 2024 preprint / ESWA 2026: train waveform estimator on clean external data, freeze it, then train pulse-focused video transformation. Uses 96×96 inputs, 300-frame sequences, waveform and spectral losses. Tested H.264 CRF 0–25 and naturally compressed COHFACE/MAHNOB. Crucial COHFACE distinction: cross-database MAE **10.42**, r **−0.07**; within-dataset adaptation with PPG MAE **0.70**, r **0.98**. MAHNOB cross-database 3.66/r0.91; adapted 2.40/r0.94. MAHNOB adaptation uses spectral HR loss, supporting possible clip-label adaptation after external waveform pretraining. UCLA split is described as 80/10/10; subject-disjointness should be verified before treating its in-dataset results as leakage-proof. [Full preprint, Tables IV–VI](https://arxiv.org/html/2405.02652v1), [published article](https://doi.org/10.1016/j.eswa.2026.131702)
- **Sporrer et al., Electronic Imaging 2024.** RPNet/TS-CAN tests on DDPM/PURE with H.264/H.265/VP9 found no particular advantage to identical train/test compression levels, unlike earlier work. Models trained on clean videos failed at sufficient compression; matched augmentation is a hypothesis to test, not an established universal solution. [Primary paper](https://library.imaging.org/admin/apis/public/api/ist/website/downloadArticle/ei/36/10/IPAS-248)
- **Wang et al., JBHI 2025, “Physiological Information Preserving Video Compression for rPPG.”** This is a codec-side preservation direction. Published metadata verified, but full methodological text/code was not accessible in this bounded search. Do not portray this as a decoder-side fix for existing SRMC recordings. [Publication record](https://pubmed.ncbi.nlm.nih.gov/40030966/)

### Inferences
- Single-channel SSA is a defensible inexpensive candidate because it changes separation of structured noise, even though plain GREEN performed poorly previously. It must earn improvement against both plain GREEN and the selected R0 baseline.
- External waveform supervision changes the learning problem materially: a model learns temporal pulse structure before seeing SRMC scalar labels. D37's negative result does not rule that out.
- Re-encoding existing SRMC with a better codec cannot restore previously discarded information. Encoder preservation methods address future acquisition or a controlled stress experiment.
- C5's established codec mechanism is a useful instrumented stress case, but solving C5 does not establish that native SRMC failure is caused by the same mechanism.

### Gaps
- No verified Raspberry Pi end-to-end throughput for these methods was found. Parameter counts, GPU speed, or the word “lightweight” are insufficient evidence.
- No exact 10-fps, 500-kbps BBBP four-frame stress replication was located in these papers.
- No public official SSA implementation or ready-to-run PSMN checkpoint was verified; implementation/reproduction effort is a real cost.
- Public benchmark demographics, camera processing and reference timing differ from SRMC; headline errors are not directly comparable.

## What is reproducible now, and what is the engineering risk?

### Takeaway
SSA can be evaluated from preserved trace caches; STVEN requires substantial integration; PSMN is the strongest directly relevant newer research concept but cannot be assumed to be a Pi-ready package.

### Cited Findings
- The official STVEN repository includes model/training code but explicitly leaves loaders, preprocessing and postprocessing to users. Its README says research only/no commercial use, while GitHub labels its license MIT: resolve that discrepancy before reuse beyond research. No pretrained checkpoint was verified in the root listing. [Author repository](https://github.com/ZitongYu/STVEN_rPPGNet)
- TDM is a published efficient temporal-derivative waveform architecture with time-shift tolerant supervision, evaluated on PURE/UBFC; its abstract does not establish Pi performance. [Original TDM paper](https://arxiv.org/abs/2203.10882)

### Inferences
- For a practical learning experiment, use one maintained compact waveform extractor with an accessible checkpoint first, followed by a single compression adaptation contrast. Another agent is reviewing compact model candidates; do not pick a heavy enhancer just because its paper is compression-specific.
- Preserve raw traces and use transformed copies. Enforce subject splits before synthetic encodes; all encodes and windows from an identity belong to its original fold.
- Apply experimental compression to full frames before the production crop to reproduce codec behaviour. Cropping/resizing first changes bitrate-per-pixel, motion compensation and quantisation, so it is a different experiment.
- Profile end-to-end decode, crop/landmarks, extraction, buffer, estimator and memory on available CPU; Pi throughput remains unknown until actual hardware measurements.

### Gaps
- Neither official PSMN/TDM code nor exact licensing/checkpoint provenance was confirmed by targeted searches. Search links labelled “View Code” on aggregators were not accepted as proof.
- The preserved-video-compression JBHI paper's exact encoder requirements and quantitative benchmarks remain unverified; deprioritise for fixed SRMC input.

## What three experiments best distinguish remaining hypotheses?

### Takeaway
Start with one cache-based classical comparator, then one external waveform-supervised transfer experiment. A codec-aware interference cancellation experiment is reasonable only as a clearly labelled new hypothesis, with high-HR preservation tests; it is not a published cure.

### Cited Findings
- SSA/component reconstruction and pulse-focused enhancement are grounded in the [Zhao framework](https://openaccess.thecvf.com/content_cvpr_2018_workshops/papers/w27/Zhao_A_Novel_Framework_CVPR_2018_paper.pdf) and [Comas study](https://arxiv.org/html/2405.02652v1). The protocol below is our proposed study, not a claim from either publication.

### Inferences
1. **GREEN+SSA bounded reproduction.** Freeze frontend, RGB cache, timing and clip readout; implement paper-faithful selection with no label-assisted component choice. Compare plain GREEN, GREEN+SSA, full paper refinement, and R0-CHROM on external clean/paired-compressed reference data first. Keep this one decomposition family, not an SSA/EMD/VMD/ICA search. Use real waveform references to distinguish pulse recovery from merely narrower spectra. Repeat native SRMC development scoring only if external stressed MAE improves with no material clean/high-HR harm. Stop if gain relies on excluding failures, pulse-presence decoy gains disappear, or improvement occurs only at the codec peak. Paper's spectral selection/refinement may itself lock onto a strong nuisance peak; zero/flat-video and known-frequency tests are necessary. Computational overhead of bounded SSA needs measurement.
2. **External waveform transfer with one compression-adaptation contrast.** Obtain permitted external subject-disjoint waveform data/checkpoint. Train/freeze a compact video-to-waveform model externally; compare it against the same model with controlled codec/fps/GOP augmentation or a small task-trained enhancer. Keep raw waveform labels for external data. Never assign an SRMC clip label as every window's true HR. Initial SRMC comparison should be frozen zero-shot development evaluation; only later consider a single preregistered clip-level adaptation if transfer actually carries pulse information. Stop if the waveform is implausibly periodic under null controls, test-set identity overlaps pretraining, or it does not exceed R0/constant on development endpoints. Benchmark external test only once per frozen design, with trial history transparent. SRMC's already-opened final test cannot become fresh evidence by reshuffling it.
3. **Optional codec-conditioned interference cancellation.** This is an original engineering hypothesis motivated by D41, not established literature performance. Existing-video frame-type metadata can describe a nuisance process without GT. Estimate small channel offsets tied to frame class using bounded data, preserve DC, then compare CHROM before/after. Include sham phase/frame labels; original/no-B encodes; several GOP phases/rates; clean real pulse near 150 bpm; synthetic pulses at and around the codec frequency. Never simply notch 2.5 Hz or regress out its whole sinusoid. Physiological signal and frame-type effects can be non-identifiable when exactly phase-locked, so a safe invalid state may be preferable to a fabricated HR. Reject if true high-HR amplitude/accuracy is degraded or changes occur without measured codec coherence. This may fix C5 while leaving native SRMC unchanged; keep those conclusions separate.

### Gaps
- These proposals are not measured improvements. A practical effect size, non-inferiority margin for clean/high-HR data, coverage requirement and CPU budget must be fixed before runs.
- The user’s request authorises a new research phase despite the previous bounded neural-search stop; it does not make the consumed SRMC test independent again. New genuine generalisation evidence requires new groups/external evaluation data, while existing SRMC train/validation can still guide explicitly exploratory development.
