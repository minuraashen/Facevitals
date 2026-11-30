# Decision log

Newest first. Each entry: date, decision, reason, status. Revisit by adding a new entry rather than editing old ones.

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
