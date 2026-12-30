# New heart-rate papers (searched 2026-12-30)

Titles, dates and claims were checked on the paper's own page. Results are the authors' own; none were reproduced here.
"Preprint" = no peer-reviewed venue confirmed. Papers marked (read) were read in part, the others by abstract only.

## Read first
- [Fail-Visible Real-Time Heart Rate From Facial Video](https://arxiv.org/abs/2612.00063) (Twombly, Nov 2026, preprint, read): MCD-rPPG, 339 test people, 30 s windows, front camera MAE: small network (75k parameters) 1.34, twelve pooled 1.17, POS 5.73, CHROM 7.48. Adds an OK / warning flag. Code and weights not released.
- [The reliability of rPPG under low illumination and elevated heart rates](https://www.ncbi.nlm.nih.gov/pmc/articles/PMC12678791/) (npj Digital Medicine, Dec 2025): 5 of 8 methods get significantly worse at high HR; low light matters less.
- [Passive heart-rate monitoring during smartphone use](https://www.nature.com/articles/s41586-026-10507-6) (Nature, 2026): front phone camera, 211 validation people, MAPE < 10 % in three skin-tone groups. Data by application (ethics approval needed): [instructions](https://github.com/Google-Health/consumer-health-research/tree/main/rppg).
- [Gaze into the Heart: MCD-rPPG](https://arxiv.org/abs/2508.17924) (ACM MM 2025, read): the dataset we use. Front-camera HR MAE on 10 s segments: RhythmFormer 2.82, POS 3.80, PhysFormer 4.08.

## High heart rate and wrong readings
- [Adaptive physiology-informed correction](https://www.nature.com/articles/s41746-026-02386-y) (npj Digital Medicine, Feb 2026): light correction step using limits on how fast HR can change.
- [Principled rPPG pulse-rate tracking for fitness activities](https://par.nsf.gov/servlets/purl/10630048) (IEEE TBME, Jan 2025): which classical modules help under exercise motion.
- [rPPG-VQA](https://arxiv.org/abs/2604.11156) (CVPR 2026): scores whether a video is good enough, using agreement between several methods.

## Movement
- [Angle-guided ROI Optimization and Graph Signal Denoising](https://arxiv.org/abs/2604.11395) (ICASSP 2026): add-ons for reflection-model methods; average MAE about 20 % lower.
- [SKIA](https://arxiv.org/abs/2611.29330) (Nov 2026, preprint): masking the lower face reduces talking artefacts, also with CHROM.
- [MMPD](https://arxiv.org/abs/2302.03840) (2023): phone-video dataset with movement, 33 people.
- [M3PD](https://arxiv.org/abs/2511.02349) (Nov 2025, preprint): front and rear phone cameras, 60 people, 47 of them heart patients.

## Compression
- [Spatial Artifact Coherence and codec robustness](https://arxiv.org/abs/2606.04198) (Jun 2026, preprint, read in part): 13 classical methods, 11 compression types, includes MCD-rPPG; MPEG-4 (MCD's codec) is the hard case. [Code](https://github.com/baachraf/patchpca-codec-rppg).
- [Deep Pulse-Signal Magnification](https://arxiv.org/abs/2405.02652) (2024, preprint): HR from compressed video.

## Small models for phones
- [ME-rPPG](https://arxiv.org/abs/2504.01774) (Apr 2025, preprint): 3.6 MB memory, 9.5 ms; cross-dataset MAE 5.38 on MMPD. [Demo](https://github.com/Health-HCI-Group/ME-rPPG-demo).
- [RhythmMamba](https://arxiv.org/abs/2404.06483) (2024): [code](https://github.com/zizheng-guo/RhythmMamba).

## Training without labels, lighting
- [RhythmJEPA](https://arxiv.org/abs/2606.31736) (Jun 2026, preprint) and [FCUS-rPPG](https://arxiv.org/abs/2606.03050) (Jun 2026, preprint).
- [rPPG in Real-World and Extreme Lighting](https://arxiv.org/abs/2503.11465) (CVPR 2025).

## Overview and tools
- [Review of HR measurement using rPPG and deep learning](https://doi.org/10.1186/s12938-025-01405-5) (BioMedical Engineering OnLine, Jun 2025).
- [rPPG-Toolbox](https://arxiv.org/abs/2210.00716): [code](https://github.com/ubicomplab/rPPG-Toolbox) for the common methods.
