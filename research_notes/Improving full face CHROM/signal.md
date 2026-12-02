# Improving F1 signal construction

## Which new preprocessor fits F1-CHROM?

### Takeaway
Amplitude-selective filtering (ASF) is a distinct, inexpensive candidate before unchanged CHROM. First determine whether its amplitude assumption applies to the observed interference.

### Cited Findings
- Wang et al. use normalised red spectral amplitude to weight all RGB spectra before pulse extraction; defaults are 0.002 and 0.0001. Their study uses 23 uncompressed 20-fps treadmill videos and includes CHROM. This is not compressed-hospital evidence. [Original paper](https://pmc.ncbi.nlm.nih.gov/articles/PMC5480591/)
- The published FFT divides by length; its printed inverse does not explicitly undo that factor. [Algorithm 1](https://pmc.ncbi.nlm.nih.gov/articles/PMC5480591/)

### Inferences
- Require identity when weights equal one; retain channel DC and AC scale. Clarify the transform convention before any HR scoring.
- Inspect the frozen filter's activity on existing F1 RGB caches. Low-amplitude codec interference can pass unchanged; genuine pulse sharing a rejected frequency can also be attenuated.
- This is not SSA, a frequency notch, background regression or model training. It must not use reference HR to select spectral bins.

### Gaps
- No verified SRMC effectiveness; threshold transfer is unestablished. No guaranteed separation of pulse and interference at the same frequency.

## Can more consistent skin sampling improve F1?

### Takeaway
Stable anatomical sampling is a distinct hypothesis from additional patches or a new pulse estimator. It merits a small mechanism test before a full frontend rerun.

### Cited Findings
- Face2PPG proposes rigid mesh normalization to measure consistent face locations, as one component of a broader pipeline. [Author paper](https://arxiv.org/abs/2202.04101)
- Wang et al. combine motion compensation, spatial pruning and temporal filtering; their combined system improves SNR from 3.34 to 6.76 dB on 36 motion videos. This does not isolate the contribution of stabilization. [Author institution](https://research.tue.nl/en/publications/exploiting-spatial-redundancy-of-image-sensor-for-motion-robust-r/)
- F1 reconstructs the oval, eye/brow/lip exclusions and two-percent erosion per frame. [Current implementation](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/roi/full_skin.py)
- D19 addresses target association; D53 rejects background reference cancellation. Neither is a test of anatomical sampling stability. [Decisions](/Users/lahirujayaweera/projects/Facevitals/docs/DECISIONS.md)

### Inferences
- A fixed reference mesh and consistent weights can reduce composition changes under motion. Warp interpolation and visibility changes can introduce noise, so count support and isolate this from ROI size changes.
- Begin with synthetic translated/rotated face textures carrying known small RGB pulses. If F1 does not introduce relevant modulation, deprioritise stabilization rather than implement a large new module.
- Do not repeat per-frame skin-colour gating or marking exclusion: these were already examined and change composition for different reasons.

### Gaps
- Neither source proves benefits on compressed SRMC. No Pi cost has been measured.

## Does current CHROM construction merit a bounded audit?

### Takeaway
Inspect boundary behaviour, but do not declare a bug or launch another window sweep.

### Cited Findings
- CHROM uses 1.6-second intervals, independent band-pass filtering, local standard-deviation ratios and half-window Hann overlap-add. Only full intervals are processed; trailing samples remain zero. [Current code](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/rppg/classical/chrom.py)
- The outer extractor then detrends and band-passes the reconstructed waveform; short internal filters reduce their padding to fit. [Extractor](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/rppg/classical/extract.py), [filters](/Users/lahirujayaweera/projects/Facevitals/src/facevitals/signal/filters.py)

### Inferences
- Test sensitivity to segment alignment and partial last intervals using fixed synthetic signals plus externally referenced data. Normalising tiny edge weights can amplify noise; complete-supported-interval handling is preferable to blind division.
- The method is causal in output time when it uses only the available trailing analysis window; zero-phase filtering inside that window does not itself access future frames.
- UBFC success and earlier synthetic gates mean any large SRMC gain is speculative. Only pursue a construction change if the diagnostic demonstrates an error mechanism.

### Gaps
- No observed effect size attributable to boundaries. Do not claim that double filtering is intrinsically incorrect.
