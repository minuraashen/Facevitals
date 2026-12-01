# Decision log

Newest first. Each entry: date, decision, reason, status. Revisit by adding a new entry rather than editing old ones.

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
