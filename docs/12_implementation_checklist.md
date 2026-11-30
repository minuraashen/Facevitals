# 12 — Implementation Checklist

## Admin / compliance
- [ ] Team registered on SPS platform; all members signed SP/VIP Cup T&Cs; supervisor signed COI form
- [ ] ≥ 3 undergrads are IEEE SPS members (until competition end)
- [ ] Complimentary MATLAB licence requested (even if pipeline is Python — useful for `.mat`, constraint sims, Simulink/RPi)
- [x] Dataset route chosen: **organizer dataset and/or public open-access datasets; no own recordings** (so no IRB needed)
- [ ] Document the route: organizer agreement + self-attestation form; public licences + citations + screen recording of the full process
- [ ] Request organizer dataset early (only listed source with **BP** ground truth)

## Round 1 — HR (deadline 6 Dec 2026 — extended from 30 Nov)
- [ ] Baseline HR pipeline: detection → landmark ROI (forehead + both cheeks) → RGB traces → POS/CHROM (+ GREEN baseline) → band-pass 0.7–3 Hz → spectral HR
- [ ] Literature-backed defaults ([13](13_literature_review.md)): POS primary + CHROM/GREEN comparisons; ROI = forehead + both malar (cheek) regions + glabella from MediaPipe mesh, landmarks smoothed; fixed exposure; enhancement for face detection only (never the signal path); SNR quality index (HR±6 bpm + harmonic, harmonic clipped below Nyquist at 10 fps)
- [ ] C1/C4/C5 degradation curves, not just single points (e.g. 50/25/10/5 lux; 640×480/320×240; 500/250/150 kbps at 10 fps)
- [ ] Handles no-face frames gracefully
- [ ] Runs end-to-end on unseen ~30 s videos (organizers test on a **private** set): no hard-coded paths, no per-subject tuning
- [ ] Submitted videos are raw & unmasked; constraint simulations applied in code (keep the simulation script)
- [ ] Controlled **and** uncontrolled data evaluated
- [ ] Constraints **C1 (low light), C4 (low res), C5 (low bandwidth)** addressed, simulated per spec, and **justified**; techniques explained per constraint (decision in [02](02_constraints_C1_C7.md#-team-decision-30-nov-2026-c1--c4--c5))
- [ ] Output files: `Round1_LowLight_C1.mat`, `Round1_LowResolution_C4.mat`, `Round1_LowBandwidth_C5.mat` (+ `Round1_Baseline_None.mat`); check the constraint-tag format against [04](04_submission_format.md)
- [ ] Metrics: MAE, RMSE, Pearson r, Bland–Altman (plot + LoA) — per subject, per condition, per stratum
- [ ] Separate validation and test results; subject-independent splits
- [ ] Complexity: runtime per frame / fps, model size
- [ ] One **main function** that runs baseline + all constraints
- [ ] Each subject produces its own output
- [ ] Files: `Round1_Baseline_None.mat` (+ one per condition), `process_round1`, `target_video.mp4`, `reference_signal.csv`, `processed_output.csv`
- [ ] `.mat` variables: `facial_video`, `roi_data`, `reference_signal`, `processed_signal`, `metrics`, `params` (resolution, fps, lux, distance, Fitzpatrick type, age, constraints applied)
- [ ] Video file names/IDs match `.mat` subject IDs
- [ ] Report (IEEE conference format), PPT, demo video (show: face box locked, ROI on forehead/cheeks, raw vs filtered trace, spectral peak, HR vs reference, CSV written)
- [ ] Everything zipped into one submission file following naming exactly

## Round 2 — HR + SpO₂ (deadline 16 Jan 2027)
- [ ] Temporal ratio-of-ratios features (red/blue/green AC/DC) + calibrated regressor
- [ ] Compare against pulse oximeter ground truth (UBFC Set 1 / organizer data)
- [ ] Keep all Round 1 constraints; optionally add more
- [ ] `Round2_[Condition]_[Constraint].mat`, `process_round2`, CSVs extended with SpO₂ channels
- [ ] Report, code, PPT, demo video

## Round 3 / Final — HR + SpO₂ + BP (ICASSP 16–21 May 2027)
- [ ] BP estimator (morphology / PTT / ML) validated vs cuff
- [ ] Real-time streaming implementation (sliding window, state, latency)
- [ ] Edge hardware (Raspberry Pi recommended) — measure fps, latency, memory, load
- [ ] Live demo under ≥ 2 constraints
- [ ] `reference_signal.csv`, `processed_output.csv`, `benchmark_comparison.csv`, live-stream log
- [ ] Clinical validation vs standard dataset and/or clinical devices
- [ ] ≥ 1 undergrad attends in person; visa letter via conference site; travel receipts kept
