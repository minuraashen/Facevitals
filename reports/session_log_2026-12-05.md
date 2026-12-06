# Session log: 2026-12-05

Continues from `reports/session_log_2026-12-04.md`. The details are in `docs/DECISIONS.md` (D84); if anything here disagrees with `DECISIONS.md`, `DECISIONS.md` is the source of truth.

All results are **development / validation evidence only**. The spent SRMC test split was not used. Yesterday's work is committed (`bc6eb2c experiment 4/12`); **today's changes are not committed** (see section 3).

---

## 1. Teammate's final method on our SRMC clips (D84)

**What was run:**
- The teammate's frozen Round 1 method from `main` (`a745a78`, `config/round1_frozen.json` v3), baseline condition only, on our SRMC train + val clips (233).
- Their code was not modified. It was called through `facevitals.pipeline.run(...)` exactly as their `process_round1.py` does; no video copies were made.
- Environment `myenv`. OpenCV 4.10 vs their pinned 5.1 and pandas 3.0 vs 3.1, so small numeric differences from their own runs are possible.
- 0 errors, 0 clips without a signal; about 12.5 s per clip on one Mac core, 9½ min on 13 cores.
- Labels: our manifest `hr_bpm` (the same PR reading they use). Comparator: F1-CHROM from the D79 (train) and D77 (val) runs.
- Run folder: `outputs/teammate_eval/20261205-155852-srmc-trainval` (numbers only: per-clip predictions and metric tables).

**Their method gives two outputs:**
- **Final:** the reported value. It pulls low-confidence estimates toward a population HR (prior mean 86.65 bpm) using a calibrated confidence.
- **Raw physics:** the estimate before that adjustment.

**Important overlap:** their frozen settings were fitted on their train split, which contains **21 of our 30 val groups** and 112 of our 140 train groups. Only 9 of our val groups and 28 of our train groups are in their test split, i.e. never fitted.

### Results

| Population | Teammate final | Teammate raw | F1-CHROM | Constant |
|---|---|---|---|---|
| **Subjects unseen by their model** (52 clips, 37 groups) | **11.03 / r 0.53** | 12.46 / r **0.63** | 14.30 / r 0.24 | 13.81 |
| Our val, all (36 clips; mostly seen by their fit) | 11.49 / r 0.36 | 15.01 / r 0.48 | 11.30 / r 0.32 | 12.42 |
| Our train, all (192 clips) | 9.78 / r 0.52 | 11.40 / r 0.49 | 10.84 / r 0.47 | 12.08 |

MAE (bpm) / Pearson r. Coverage: teammate 100 % everywhere; F1-CHROM 95 % on val and 98 % on train.

- **Unseen subjects, final vs F1-CHROM:** −3.26 bpm [−6.63, −0.12], so **the teammate's method is significantly better**.
- **Unseen subjects, raw vs F1-CHROM:** MAE inconclusive (−1.84), but r is significantly higher (Δr CI [+0.03, +0.78]).
- **Our val as a whole:** both differences are inconclusive, and that view is optimistic for the teammate.
- **Reading (exploratory):**
  - On new subjects, their full pipeline generalises better than F1-CHROM; on those clips F1-CHROM is worse than the constant.
  - This is consistent with D77/D79/D81, where their individual components did not help inside our pipeline: the gain comes from their system as a whole.
  - The unseen sets are small and the confidence intervals wide.

---

## 2. Fair refit of the teammate's method on our split (D85–D87)

**Set-up (D85, pre-registered):**
- The teammate's code is pinned at `a745a78` in `outputs/external/teammate-main` (a git worktree in a git-ignored folder).
- Only his **fitted parts** were refitted, on our train split, with his own functions: the HR prior (mean and SD) and the confidence calibrator.
- His **design choices** (window, band, fusion and the rest) stay as frozen. They were tuned on his train split, which contains 21 of our 30 val groups: a stated limitation.

**Check amendment (D86, approved before any metric was looked at):**
- **The problem:** six Resting clips (S_N63, S_N64, S_N66, S_N67, S_N68, S_N69) give different results from run to run, even in his own front end. So "identical to D84" could never pass.
- **The new check:**
  - the formula check is exact (his frozen prior and calibrator reproduce his final values, difference 3 × 10⁻¹⁴);
  - at least 97 % of clips are identical to D84 (231 of 233 raw values).

**Result (D87):** not confirmed better than F1-CHROM. The two are statistically indistinguishable.

| | Teammate final (refitted) | Teammate raw | F1-CHROM | Constant |
|---|---|---|---|---|
| **Train, 5-fold CV** (192 clips) | 10.04 / r 0.49 | 11.43 / r 0.49 | 10.84 / r 0.47 | 12.08 |
| **Val, fitted on all train** (36 clips) | 11.80 / r 0.35 | 15.01 / r 0.48 | 11.30 / r 0.32 | 12.42 |

MAE (bpm) / Pearson r.

- **Final vs F1-CHROM:**
  - train −0.80 [−2.21, +0.43];
  - val +0.49 [−2.78, +4.30];
  - both inconclusive, and D27 keeps F1-CHROM.
- **Coverage:** the teammate's method is 100 %; F1-CHROM is 98 % on train and 95 % on val.
- **Reading:**
  - His "final" advantage comes mostly from pulling uncertain estimates toward the mean HR.
  - The D84 "unseen subjects" gain was largely a subset where F1-CHROM did unusually badly.
  - Choosing between the pipelines can rest on other grounds: coverage, constraint support (his C1/C4/C5 runs), live behaviour, Pi cost.

---

## 3. Both methods on the teammate's split (D88)

**What was done:**
- F1-CHROM has no fitted parameters, so its existing per-clip estimates were simply regrouped by the teammate's train/test split. Nothing new was run.
- Clips in **our** test split were not scored: his train contains 26 of our test groups and his test about 3.

| Teammate's split | Teammate final | Teammate raw | F1-CHROM | Constant |
|---|---|---|---|---|
| **His test** (52 of 55 recordings) | **11.03 / r 0.53** | 12.46 / r **0.63** | 14.30 / r 0.24 | 13.58 |
| His train (176 common clips; his final is in-sample) | 9.81 / r 0.47 | 11.86 / r 0.39 | 9.92 / r **0.52** | 11.66 |

MAE (bpm) / Pearson r.

- **His test:**
  - final − F1 −3.26 bpm [−6.63, −0.12]: **teammate significantly better**;
  - raw: r significantly higher;
  - F1-CHROM is worse than the constant.
- **Reproduction check:** his final matches his own reported test result (11.2 / r 0.50 on all 55 recordings).
- **His train:** final vs F1 is a tie; his raw is significantly worse than F1-CHROM.

**Reading:**
- Which split is used decides the comparison: a tie on ours (D87), a clear win for him on his (D88).
- With only 30–40 held-out groups, results swing by a few bpm between splits.
- Across D84, D87 and D88 his method is never worse than F1-CHROM on a held-out view, and it has 100 % coverage.
- **On the evidence his pipeline is the safer Round 1 choice; F1-CHROM stays a research baseline.** This is a team decision.

---

## 4. Uncommitted work (commit only when the user says so)

- **Modified:** `docs/DECISIONS.md` (D84–D88), `docs/ROUND1_WORKPLAN.md` (D84, D87 and D88 rows).
- **New:** this session log.
- **Outside Git:**
  - the run scripts are in the session scratchpad;
  - results are in `outputs/teammate_eval/` (git-ignored);
  - the pinned teammate code is a git worktree at `outputs/external/teammate-main`. Remove it with `git worktree remove outputs/external/teammate-main` when no longer needed.

---

## 5. Next options

1. **Team decision on which pipeline to submit for Round 1.** The evidence favours the teammate's pipeline: a tie on our split (D87), significantly better on his (D88), 100 % coverage, plus constraint support. F1-CHROM stays a research baseline.
2. Raspberry Pi CPU profiling (an open requirement).
3. Constraint claims with the team: C4 and C1 (ours); C1, C4 and C5 (theirs, as reported in their README, not re-run here).
4. Submission packaging per the official PDF.
