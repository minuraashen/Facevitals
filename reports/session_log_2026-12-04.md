# Session log: 2026-12-04

Continues from `reports/session_log_2026-12-02.md`. The details are in `docs/DECISIONS.md` (D70–D75) and `docs/ROUND1_WORKPLAN.md`; if anything here disagrees with `DECISIONS.md`, `DECISIONS.md` is the source of truth.

All results are **development / validation evidence only**. The spent SRMC test split was not used. **Today's code changes are not committed.**

---

## 1. Where we stand

| Item | Status |
|---|---|
| Deployment default | **R0-CHROM**, frozen config unchanged |
| Best method on original SRMC video | **F1-CHROM**: train 10.84 / r 0.47, val 11.30 / r 0.32 (unchanged) |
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

## 5. Uncommitted work (commit only when the user says so)

- **Modified:**
  - `docs/DECISIONS.md` (D70–D75)
  - `docs/ROUND1_WORKPLAN.md`
  - `src/facevitals/benchmarks/c1_lowlight.py`
  - `src/facevitals/benchmarks/hr_2sr.py` (c1 / c1lin branches, GPU noise, optional moments)
  - `src/facevitals/degradation/simulate.py`:
    - `C1_DEFAULT_GAIN` = 50/2000;
    - `low_light_linear` and `LowLightLinearGPU`.
  - `src/facevitals/runtime/pipeline.py` (low-light mode hook in `FrontendStage`)
  - `tests/unit/test_vision_detectors.py`
- **New:**
  - `src/facevitals/vision/lowlight.py`
  - `tests/unit/test_lowlight.py`
- Plus the earlier uncommitted items listed in the 2026-12-02 log. The previous "experiment" commits on this branch may already include some of them; check `git status`.
- **Last unit run:** 460 passed, 2 xfailed; ruff clean.

---

## 6. Next options

1. **Decide the Round 1 constraint claims with the team:**
   - C4 (ours);
   - C1 (ours: train only, so wording matters; the teammate's C1 results also exist);
   - C5 (the teammate's on-device mode works; ours fails);
   - optionally a short C3 two-face demo.
2. **Optional faster simulation pipeline** (enhancement on the GPU or at reduced size) if more C1/C5/C7 runs are planned.
3. **Fair head-to-head with the teammate's pipeline,** given their per-clip predictions.
4. **Raspberry Pi CPU profiling** when hardware is available (an open requirement).
5. **Separate open items:**
   - EfficientPhys licence review;
   - submission packaging per the official PDF.
