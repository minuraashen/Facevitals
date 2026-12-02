# Round 1 HR milestone: archive and provenance (2026-12-02)

This milestone covers the frozen candidates (D38/D46), runtime parity (D40), the C4/C5 constraint evaluation and the C5 diagnosis (D40–D41), the skin-sampling audit (D42–D45), and the single held-out test evaluation (D39/D47).

**Conclusion (D47):** V4's development advantage did not replicate on the held-out test. Neither candidate showed a significantly lower MAE than the constant baseline. R0 (`configs/deployment/round1_classical.yaml`) remains the engineering default; no configuration change. Pi performance is unverified, because no hardware was available. No clinical validation or competition-compliance claim is made.

## What is in Git

- **Code:** `src/facevitals` (including the benchmark runners named below) and its unit tests.
- **Frozen configurations:**

  | Candidate | Config | Version | SHA-256 |
  |---|---|---|---|
  | R0 | `round1_classical.yaml` | `r1-classical-0.8` | `353141eca72eb8ca583a7cc7a39674dc19eee0036bba3c7a1062042c8a2d5447` |
  | V4 | `round1_classical_v4.yaml` | `r1-classical-v4-1.0` | `1f8abda9ea9de3782574f290d67ddba1e1ff11ad22cd3959d0e1a6c2c656f940` |

  `benchmarks/final_test` refuses to run unless both files match these hashes.
- **Split definition:** `datasets/splits/srmc_v1.csv` (SHA-256 `a431c276…c890`).
- **Decision record and workplan:** `docs/DECISIONS.md` (D38–D47) and `docs/ROUND1_WORKPLAN.md`.

## What is kept out of Git, and why

These stay local, in the git-ignored `outputs/` and `datasets/` folders:

- **Licensed organiser data:**
  - raw videos;
  - the manifest (`datasets/manifests/manifest.csv`, SHA-256 `e21d4146…0998`), which carries the clinical reference readings;
  - the C5 / diagnostic re-encodes.
- **Per-clip predictions.** They contain the reference HR of each clip, which is clinical data.
- **Overlay sheets of identifiable patient faces** (`visual_LOCAL_ONLY/`).

### Local archive

`outputs/archive/round1_final_20261202/` holds:

- the code snapshot (`git archive` of the milestone commit);
- copies of the frozen configs;
- the environment listing;
- every result folder below, without face images;
- `PROVENANCE.json`;
- `MANIFEST.sha256`.

Share it only under the dataset's access terms.

## Result folders (local)

| Step | Decision | Folder |
|---|---|---|
| Pooling candidates (V4 chosen for evaluation) | D33 | `outputs/benchmarks/hr_pooling/20261201-224818-srmc-train` |
| V4m ablation | D35 | `outputs/benchmarks/hr_pooling/20261201-233159-srmc-train-v4m` |
| Runtime parity | D40 | `outputs/benchmarks/runtime_parity/20261202-003111` |
| C4 / C5, train | D40 | `outputs/benchmarks/constraints/20261202-005419-srmc-train` |
| C4 / C5, val | D40 | `outputs/benchmarks/constraints/20261202-010051-srmc-val` |
| C5 diagnosis | D41 | `outputs/diagnostics/c5_diagnostic/20261202-095910` |
| Skin-sampling audit | D43 | `outputs/diagnostics/skin_sampling/20261202-101304` (annotations, measurements; sheets local only) |
| Mark-exclusion experiment | D45 | `outputs/benchmarks/hr_pooling/20261202-141651-srmc-train-d44` |
| **Held-out test, single run** | D47 | `outputs/final_test/20261202-143449-srmc-test` |

### Test result files (SHA-256)

| File | SHA-256 |
|---|---|
| `per_clip.csv` | `c0235afa8b7daa65e6fe6a08e7fada11cbf240f9bef93f8a9772f289f8369f49` |
| `metrics.csv` | `7a66caf767e41f04db274a20497931a07611790ff671a3496761644ad5bd412e` |
| `comparisons.csv` | `dd3afe217104f453c92a8ea1b014d839b24be698ffaefb337a4915c266292f22` |
| `decision.json` (original) | `53bb17cebd654d202abec87055e9523fe0a6fa79d893def19aceb77a6e6c4957` |
| `decision_corrected.json` (re-derived from the saved comparisons; no inference re-run) | `a05e89f5166a70e3dd7d9907d0df013da0f5369d58656212607e38b0b51832c9` |
| `run_meta.json` | `f5ea6becf2566d39bfb8d84cac8998f915b2a2245f7baa61db345eb220aff18b` |

The test split has been used once and must not be re-run or tuned against. `final_test` refuses a second completed run.

## Reproducing

Development numbers, run in conda env `myenv`, from the repository root, with the licensed data in place:

```
python -m facevitals.benchmarks.runtime_parity --n-clips 8
python -m facevitals.benchmarks.constraints --split train
python -m facevitals.benchmarks.c5_diagnostic
python -m facevitals.benchmarks.skin_sampling_audit
python -m facevitals.benchmarks.hr_mark_exclusion --run <hr_pooling run with --candidates R0 V4 V4x18 V4xctrl>
```

Corrected test wording, derived from the saved files only:

```
python -m facevitals.benchmarks.final_test --reinterpret outputs/final_test/20261202-143449-srmc-test
```

Environment: Python 3.12.14, numpy 2.5.5, scipy 1.18.1, OpenCV 4.10.0, MediaPipe 1.2.3, pandas 3.0.6, ffmpeg 8.1.2. Development hardware was a Mac. The latency figures are Mac numbers, not Pi results.
