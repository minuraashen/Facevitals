# Session log: 2026-12-04

Continues from `reports/session_log_2026-12-02.md`. The details are in `docs/DECISIONS.md` (D70–D83) and `docs/ROUND1_WORKPLAN.md`; if anything here disagrees with `DECISIONS.md`, `DECISIONS.md` is the source of truth.

All results are **development / validation evidence only**. The spent SRMC test split was not used. The webcam app and the C1 work are committed (`aad809a`, `9bff7bb`, `4a0dfe4`); **the evening's experiment code (D76–D83) is not committed** (see section 7).

---

## 1. Where we stand

| Item | Status |
|---|---|
| Deployment default | **R0-CHROM**, frozen config unchanged |
| Best method on original SRMC video | **F1-CHROM**: train 10.84 / r 0.47, val 11.30 / r 0.32 (unchanged after four more experiments, D76–D83) |
| C4 (low resolution) | Addressed (D69) |
| **C1 (low light, simulated 50 lux)** | **Met on train, not confirmed on val (D75)** |
| C5 (low bandwidth) | Evaluated, failing (D41/D52/D69) |
| C3 (multi-person tracking) | Built, not demonstrated |

The official Round 1 requirement is **at least two** of C1–C7, "addressed and justified" (checked in the official PDF). More addressed constraints count in grading.

---

## 2. Repository: teammate's work merged into `main`

- The user merged PR #1 (`base_architecture` → `main`) and removed the old project skeleton from `main`.
- Our branch `round1-setup-lahiru` is unaffected.
- **Do not merge `main` into `round1-setup-lahiru`** (or rebase onto it): the skeleton deletion would remove our files here. Combining the two structures needs a deliberate team decision.

### Comparison with the teammate's results (`docs/15_final_results.md` on main)

| | Theirs, v2 raw | Ours, F1-CHROM |
|---|---|---|
| Train | 11.7 / r 0.51 (5-fold, 238 recordings) | 10.84 / r 0.47 (192 clips) |
| Test / val | Test 12.7 / r 0.59 (55 recordings) | Val 11.30 / r 0.32; R0 on our test 13.86 / r 0.40 |
| Margin over the mean predictor | about −0.8 bpm | about −1.1 to −1.2 bpm |

- The splits differ by subject: their test contains 28 of our train subjects and 9 of our val subjects, so the MAEs are **not directly comparable**.
- Their r is higher, and their pipeline is more complete (artefact regression, a C5 on-device mode, full constraint tables).
- A fair paired comparison would need their saved per-clip predictions (`outputs/eval/…`, not in Git).

### Rule adopted today

Competition details must be checked against the two official PDFs in `docs/references/`, **never taken from the teammate's docs**:
- `2027-SP-Cup-Official-Document-FaceVitals.pdf`
- `IEEE SP Cup 2027 - FaceVitals Engineering Workflow with MATLAB and Simulink.pdf`

The official documents state baseline illuminance **≥ 300 lux** and C1 **≤ 50 lux**. They give **no gain value and no 2000 lux figure**; the 2000 lux comes from the teammate's notes on the organizer training session.

---

## 3. C1 low light: what was done (D70 → D75)

1. **Gain changed to 50/2000** (user decision; same reference as the teammate). Applied the literal official way (gain on stored pixel values), the plain pipeline found **no face in any frame** on UBFC (0 % coverage).
2. **D71 low-light frontend mode** (new code, off by default; the frozen R0 config is untouched):
   - a gate on frame brightness;
   - a detection-only enhancement (blur, stretch, CLAHE), with the pulse still measured on raw pixels;
   - the dark-pixel rule switched off in this mode;
   - a reset on mode switch.

   Faces were then found in 98 % of frames, but with the literal recipe only 63 % of UBFC clips gave an estimate (MAE 14.6), because the pulse was at the noise floor (skin about 4 DN). The feasibility gate failed, so the work stopped there (D72).
3. **C1 redefined in linear light** (D73; user decision, the teammate's model):
   - sRGB → linear, × 50/2000, shot noise plus read noise, fixed exposure;
   - parameters identical to the teammate's `C1Config`;
   - native resolution kept (no 1280 px downscale).

   The UBFC gate passed: F1 1.95 → 1.92, coverage 100 %.
4. **D74 amendment, made before any SRMC C1 result:**
   - Low-light gate thresholds changed from 40/60 to **100/140**. Under the D73 model C1 frames peak at about 44 DN and sat right on the old threshold.
   - The C1 noise now runs on the **Mac GPU** (PyTorch MPS); device steps stay on the CPU.
   - The unused 2SR statistics are skipped.
   - Checks:
     - GPU noise matches the CPU model (mean within 0.08 DN, SD within 0.06 DN);
     - on 2 SRMC clips, CPU-vs-GPU HR differences are within ordinary seed-to-seed variation;
     - UBFC was rerun and passes.
5. **D75, SRMC result** (`outputs/benchmarks/c1_lowlight/20261204-191853-srmc-train`, `…193902-srmc-val`):

| | Normal light | C1 (simulated 50 lux) | Change [95 % CI] | Constant |
|---|---|---|---|---|
| **F1-CHROM, train** (195) | 10.84 / r 0.47 | **11.63 / r 0.41** | +0.92 [−0.18, +2.07], inconclusive | 12.07 |
| R0, train | 12.45 / r 0.23 | 12.16 / r 0.28 | −0.06 [−1.05, +0.93] | 12.07 |
| **F1-CHROM, val** (38) | 11.30 / r 0.32 | **15.12 / r −0.10** | **+3.70 [+0.33, +7.88], significantly worse** | 12.54 |
| R0, val | 13.61 / r 0.27 | 13.58 / r 0.08 | −0.31 [−2.54, +1.99] | 12.54 |

   - **Coverage:** train 98.5 → 97.4 %, val 94.7 → 92.1 %.
   - **F1-CHROM meets the D70 criteria on train** (coverage, MAE increase ≤ 2 bpm, below the constant, though only by about 0.4 bpm). **Val does not confirm it.**
   - **R0** fails the "below the constant" criterion on both splits.
   - **Claim allowed:** "F1-CHROM degrades gracefully under simulated 50 lux on SRMC development data; not confirmed on the validation split." **Do not claim C1 addressed outright.**
   - **Caveats:**
     - C1 results carry noise-seed variance (per-clip HR can move by several bpm between seeds, more for R0);
     - val is only 35 paired clips;
     - the condition is simulated, and the 2000 lux reference is not from the official documents.

### Superseded runs (kept for reference only, recorded in D70/D72)

- `outputs/benchmarks/c1_lowlight/20261202-225706-ubfc`: old gain 50/300.
- `outputs/benchmarks/c1_lowlight/20261204-095114-ubfc`: 50/2000 literal recipe, 0 % coverage.
- `outputs/benchmarks/c1_lowlight/20261204-100133-ubfc`: plus the D71 mode, 63 % coverage.
- Their caches use the old `@c1` name (38 files in each of two cache folders) and can be deleted; the runner now uses `@c1lin`.

---

## 4. Speed notes (Mac M5 Pro: 15 CPU cores, 16-core GPU, 24 GB)

- The full SRMC C1 run (233 clips, about 190,000 frames) took about **3½ h of running time**, including one pause.
- The GPU only replaced the noise step (42 → 4 ms per 1080p frame). These steps remain on the CPU:
  - enhancement, 50–65 ms per frame;
  - decode, about 10 ms;
  - detector, landmarks and masks, 20–40 ms.
- **To make future simulation runs about 2–3× faster** (each needs pre-registration and a CPU-vs-GPU check):
  - move the enhancement's blur and stretch to the GPU;
  - enhance a reduced copy, because the detector only uses 320 px.
- Mac timings (CPU or GPU) are **not** Raspberry Pi numbers. The Pi runs only the inference path (camera → face → regions → CHROM → HR), and its latency must be measured on the device.

**Pausing and resuming a run:**
```bash
# pause
for p in $(pgrep -f "myenv/bin/python .*(facevitals.benchmarks.c1_lowlight|multiprocessing)"); do kill -STOP $p; done
# resume
for p in $(pgrep -f "myenv/bin/python .*(facevitals.benchmarks.c1_lowlight|multiprocessing)"); do kill -CONT $p; done
```
A stopped run can be rerun: finished clips are skipped, and workers only save complete clips.

---

## 5. Webcam app (committed in `4a0dfe4 UI`)

A live heart-rate viewer for testing F1-CHROM with the Mac webcam:

```bash
cd /Users/lahirujayaweera/projects/Facevitals
/Users/lahirujayaweera/miniforge3/envs/myenv/bin/python -m facevitals.apps.live_hr
```

- Uses the frozen R0 runtime config with the full-face mask (`roi.ids=['full_skin']`), through the same `HrPipeline` as the offline evaluation.
- Shows the camera view with the face box and the skin area used, the HR (only when the pipeline marks it valid; otherwise the reason, e.g. "Warming up", "No face"), the warm-up bar, the pulse waveform, a 2-minute trend, the session median and the frame rate.
- Keys: Space start/pause, R reset, M mirror, Q quit. `--log session.csv` saves numbers only (no video).
- Tested headless on a recorded UBFC clip (median 114.8 bpm vs reference 111.0); the webcam itself was not opened by the assistant.
- Research prototype, not a medical device.

---

## 6. Accuracy experiments after C1 (D76–D83): none beat F1-CHROM

From now on, experiments are **SRMC only** (user decision; no UBFC runs). Each was pre-registered before any code or data; SRMC train decides, val confirms.

| Exp. | Idea (source) | SRMC train result vs F1-CHROM (10.84 / r 0.47) | Decision |
|---|---|---|---|
| **P4-1, D76–D77** | Artefact regression: background patches + head motion regressed out, ridge 0.05 (teammate's method) | Train not scored (frontend parity failed in 4 of 195 clips, max 0.35 DN). **Val:** 13.88 / r 0.04 vs 11.30 / 0.32, r significantly lower | Rejected |
| **P4-2, D78–D79** | Peak selection: CHROM+POS spectral fusion, live Viterbi tracker, both (teammate's v2 readout) | 11.53 / 0.46; 11.15 / **0.52**; 11.61 / 0.51; none ≥ 0.5 bpm better | Stopped, val not run |
| **P4-3, D80–D81** | High-HR underestimation: quality-weighted median; harmonic support | 11.12 / 0.49 (no fast-HR change); 22.23 / −0.09 (locks on half rate) | Stopped, val not run |
| **P5-1, D82–D83** | Small learned model (PatchNet: 21 patches + F1, 25 k parameters, spectral loss on per-clip HR, 5-fold group CV inside train) | 13.62 / r 0.08, significantly worse | Stopped, val not run; no model kept |

**Main diagnosis (D80, train only):**
- Errors regress toward the middle: bias +7 bpm below 70, −17 at 100–115, −34 above 115 bpm. They are not half-rate errors.
- In fast-HR windows the pulse is often **absent** from the signal (no peak at the true HR in 38–47 % of windows), so the remaining error is signal-limited, not a peak-picking problem.
- SRMC labels are **one HR reading per clip** (no waveform), which limits what a learned model can learn: PatchNet mostly learned the training HR distribution.

**Other notes:**
- The teammate's artefact regression and v2 readout do not transfer to our pipeline (different detrend and readout). This doesn't contradict their own ablation.
- Descriptive only, not a result: PatchNet + F1-CHROM spectral fusion 10.49 / r 0.46 (inconclusive vs F1-CHROM).
- Two implementation issues were found and fixed before scoring:
  - P4-1 crashed on missing background columns; fixed to the pre-registered rule.
  - A launch-command quoting bug meant the first P4-1 launch ran nothing.
- One synthetic-check gap was recorded rather than changed after the fact: the D80 harmonic test didn't cover the half-rate case.
- **Run folders:**
  - `outputs/benchmarks/hr_artefact/20261204-210315-ubfc`, `…212825-srmc-train` (not scored), `…212841-srmc-val`
  - `outputs/benchmarks/hr_readout/20261204-213552-srmc-train`
  - `outputs/benchmarks/hr_highhr/20261204-214232-srmc-train`
  - `outputs/benchmarks/hr_patchnet/20261204-215523-srmc-train`
- **Leftover data:** `outputs/artefact_refs/` (252 files, 25 MB, numbers only, no images) holds the P4-1 reference traces. It can be deleted, since P4-1 is rejected.

**Recommendation:** freeze F1-CHROM as the method and move to the open Round 1 requirements (Pi profiling, constraint claims, packaging).

---

## 7. Uncommitted work (commit only when the user says so)

- **Modified:** `docs/DECISIONS.md` (D76–D83), `docs/ROUND1_WORKPLAN.md` (rows for P4-1, P4-2, P4-3, P5-1).
- **New:**
  - `src/facevitals/rppg/classical/artefact.py`, `src/facevitals/benchmarks/hr_artefact.py`, `tests/unit/test_artefact.py` (P4-1)
  - `src/facevitals/rppg/classical/readout.py`, `src/facevitals/benchmarks/hr_readout.py`, `tests/unit/test_readout.py` (P4-2)
  - `src/facevitals/benchmarks/hr_highhr.py`, `tests/unit/test_readout_harmonic.py` (P4-3; functions added to `readout.py`)
  - `src/facevitals/rppg/neural/patchnet.py`, `src/facevitals/benchmarks/hr_patchnet.py`, `tests/unit/test_patchnet.py` (P5-1)
- All are rejected-method code kept so the results can be reproduced; none touches the runtime or the frozen config.
- **Last unit run:** 481 passed, 2 xfailed; ruff clean.

---

## 8. Next options

1. **Freeze F1-CHROM** as the Round 1 method (team decision; R0-CHROM is still the frozen deployment default).
2. **Raspberry Pi CPU profiling** when hardware is available (an open requirement).
3. **Decide the Round 1 constraint claims with the team:**
   - C4 (ours);
   - C1 (ours: train only, so wording matters; the teammate's C1 results also exist);
   - C5 (the teammate's on-device mode works; ours fails);
   - optionally a short C3 two-face demo.
4. **Fair head-to-head with the teammate's pipeline,** given their per-clip predictions.
5. **Optional faster simulation pipeline** if more C1/C5/C7 runs are planned.
6. **Separate open items:** EfficientPhys licence review (only if learned image models are revisited); submission packaging per the official PDF.
7. **Housekeeping:** optionally delete `outputs/artefact_refs/` and the superseded `@c1` UBFC caches.
