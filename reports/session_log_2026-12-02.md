# Session log: 2026-12-02 → 2026-12-03

Hand-over for the next session. The details and numbers are in `docs/DECISIONS.md` (D56–D70) and `docs/ROUND1_WORKPLAN.md`. This file only summarises them; if anything here disagrees with `DECISIONS.md`, `DECISIONS.md` is the source of truth.

All of this is **development / validation evidence only**. The spent SRMC test split was not used. **Nothing is committed yet.**

---

## 1. Where we stand

| Item | Status |
|---|---|
| Deployment default | **R0-CHROM** (forehead + both cheeks), unchanged |
| Strongest original-SRMC development candidate | **F1-CHROM** (full-face mask) |
| Rejected this session | EfficientPhys-C (D62), ASF before F1 (D66) |
| Closed without change | CHROM window boundary (D64), F1 mask stability (D68) |
| In progress | **C1 low-light (D70)**: UBFC done; **SRMC train/val still to run** |

### Consolidated F1 vs R0 (D69)

Matching clips; MAE in bpm, plus r.

| Split / condition | F1-CHROM | R0 | Constant | F1 − R0 MAE [95 % CI] |
|---|---|---|---|---|
| Train original (192/195) | 10.84 / 0.47 | 12.45 / 0.23 | 12.08 | −1.60 [−3.08, −0.12], better |
| Train VGA | 11.01 / 0.45 | 12.49 / 0.25 | 12.08 | inconclusive |
| Train QVGA | 10.49 / 0.53 | 12.17 / 0.29 | 12.09 | −1.68, better |
| Train C5 | 52.37 / −0.09 | 30.94 / −0.05 | 12.08 | F1 worse; both unusable |
| Val original (36/38) | 11.30 / 0.32 | 13.61 / 0.27 | 12.42 | −2.31 [−5.60, +0.85], inconclusive |
| Val C5 | 54.37 | 30.43 | 12.42 | F1 worse; both unusable |

Neither method is state of the art. F1 beats the constant by only about 1.1–1.2 bpm on SRMC.

---

## 2. What was done this session (in order)

1. **EfficientPhys-C (D56–D62).**
   - The released path failed the UBFC gate (D57).
   - The MediaPipe-crop version (D59) and the deployable bounded-window version (D61) both passed on UBFC.
   - On SRMC train it was far worse than everything: 22.25 / r 0.01. **Rejected.**
   - The licence review is still a separate open item, though moot now that the model is rejected.
2. **CHROM window-boundary check (D63/D64).** No material problem; CHROM unchanged.
3. **ASF before F1-CHROM (D65/D66; paper `docs/references/1965.pdf`).**
   - The synthetic and UBFC checks passed.
   - On SRMC face traces ASF is almost inactive: red-channel amplitudes are below its threshold, and it never suppressed the C5 artefact bin.
   - Train: −0.12, inconclusive, below the 0.5 bpm target. Val: +1.37, significantly worse.
   - **Rejected; no threshold sweep.**
4. **F1 mask stability (D67/D68).**
   - Rules: R1 not met (four of seven evaluable clips; one of eight planned clips unevaluable; five required). R2 not met. R3 met.
   - **Closed; no stabilization variant.**
   - Wording corrected after review: ρ is a sensitivity measure, and the synthetic result covers only the tested case.
5. **Consolidated table (D69).** F1-CHROM research sequence closed.
6. **Competition constraints check** (official PDF, section 2.2 and the Round 1 submission text):
   - Round 1 requires **at least two** of C1–C7, "addressed and justified". Three is not required, but the FAQ says more successfully addressed constraints count in grading.
   - **C4 (VGA/QVGA): addressed.** It degrades gracefully.
   - **C5 (≤ 500 kbps, ≤ 10 fps): evaluated, failing.** Offline on-device design is in place, but accuracy collapses.
   - **C3 (multi-person target tracking):** built into the frontend; not yet demonstrated as a constraint result.
   - C1, C2, C6, C7: not done.
7. **C1 low light (D70, pre-registered, frozen).**
   - Official recipe via `degradation.simulate.low_light`: gain 50/300 (a nominal assumption, since SRMC lux isn't recorded), then Poisson shot noise on the uint8 scale, seeded per clip.
   - **UBFC (supporting, 19 clips, done):**
     - F1: 1.95 → 2.48 (+0.53, inconclusive).
     - R0: 1.86 → 9.85 (+7.99, significantly worse).
     - F1 − R0 at C1: −7.37 [−13.06, −4.68].
     - The larger full-face area appears to average out shot noise; R0's small ROIs do not.
   - **SRMC train run cancelled** by the user at 86/195 clips. All 172 of its partial cache files (86 clips × 2) were **deleted**, leaving no corrupted files. No SRMC result exists yet.

---

## 3. Tomorrow: resume C1 on SRMC

The D70 criteria are already frozen in `docs/DECISIONS.md`; do not change them. A method "addresses C1" on SRMC train if:
- (a) coverage drops by at most 5 percentage points;
- (b) the MAE increase is at most 2 bpm;
- (c) MAE stays below the constant.

Val is reported for direction.

**Run time:**
- The frontend runs at about 0.9 clips per minute with 9 workers, because the per-pixel Poisson noise on high-resolution SRMC frames is slow.
- Train (195 clips) takes about 3.5 h; val (38 clips) about 45 min. Start early, or leave it running unattended.
- The script skips clips whose `@c1` cache already exists, so an interrupted run can be resumed. Before resuming, check that no partial file was left; the frontend only writes complete files, atomically.

Copy-paste (from the repo root):

```bash
cd /Users/lahirujayaweera/projects/Facevitals
nohup sh -c 'for s in train val; do /Users/lahirujayaweera/miniforge3/envs/myenv/bin/python -m facevitals.benchmarks.c1_lowlight --dataset srmc --split $s; done' > outputs/benchmarks/c1_lowlight_srmc.log 2>&1 &
```

Check progress (the count of finished SRMC C1 clips; 195 for train, then 233 when val is done too):

```bash
cd /Users/lahirujayaweera/projects/Facevitals
ls outputs/roi_cache_2sr/835f52edaeb9 | grep '^S_.*@c1.npz$' | wc -l
```

Results go to `outputs/benchmarks/c1_lowlight/<timestamp>-srmc-train` and `…-srmc-val`. Each folder holds `metrics.csv`, `comparisons.csv`, `decision.json` and `run_meta.json`.

Then: apply the D70 rule, record **D71**, add a workplan row, and decide which constraints the Round 1 report claims:
- C4, plus C1 if it passes;
- C5 reported as a robustness strategy with its failure analysis;
- optionally C3 via a short synthetic two-face demonstration.

---

## 4. Uncommitted work (commit only when the user says so)

- **Modified:**
  - `docs/DECISIONS.md` (D56–D70)
  - `docs/ROUND1_WORKPLAN.md`
  - `src/facevitals/benchmarks/hr_2sr.py` (adds the `c1` frontend branch)
- **New code:**
  - `src/facevitals/rppg/classical/asf.py`
  - benchmarks `asf_feasibility.py`, `hr_asf.py`, `chrom_boundary.py`, `mask_stability.py`, `consolidate_f1.py`, `c1_lowlight.py`
  - tests `tests/unit/test_asf.py`, `tests/unit/test_mask_stability.py`
- **User files:** `reports/Improving full face CHROM.md`, `research_notes/Improving full face CHROM/`.
- **Earlier, from before this log:** `src/facevitals/benchmarks/hr_efficientphys.py` and `tests/unit/test_efficientphys_harness.py` (check `git status`).
- **Last full unit run:** 454 passed, 2 xfailed; ruff clean.
- **Outputs** (under `outputs/`, not in Git): `benchmarks/hr_asf/`, `benchmarks/consolidate_f1/`, `benchmarks/c1_lowlight/20261202-225706-ubfc`, `diagnostics/asf_feasibility/`, `diagnostics/mask_stability/`, `diagnostics/chrom_boundary/`.

## 5. Other open items

- **Raspberry Pi CPU profiling:** waiting for hardware. This is the top non-accuracy priority.
- **EfficientPhys licence review:** separate open item.
- **Deferred:**
  - SSA re-check;
  - C6/C7;
  - submission packaging per the official PDF (`.mat` format and naming `RoundX_Condition_Constraint.mat`);
  - the remaining 31 UBFC subjects, which stay unseen.
