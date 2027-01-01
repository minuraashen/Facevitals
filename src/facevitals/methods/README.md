# Heart-rate methods

Each method has its own file or folder. No method uses another method's code, except that the patch network uses the tracking and the head movement measurement of F1+; shared parts are listed below.

| Method | Code | Status |
|---|---|---|
| **Patch network** | `patch_net/core.py` (the method, NumPy only), `patch_net/live.py` (app engine), `patch_net/net.py` (the same network in PyTorch, for training; training and test: `benchmarks/mcd_patch.py`) | **In the main app** (D115); best on 50 new people (D114). Its trained numbers are in `deployment/models/patch_net/`, only on the computer that trained it, not in Git |
| **F1+ v1.0** | `f1_plus/core.py` (app engine: `f1_plus/live.py`) | Separate method (D96, D106); in the main app until 2027-01-02, where it still gives the small live values |
| Checker of F1+ | `f1_plus/checker.py`, small network `f1_plus/mlp.py`, its numbers `f1_plus/checker.json` | Belongs to F1+: decides whether its result is shown (D112); in the main app until 2027-01-02 |
| F1+ with step 1 | `f1_plus/step1.py` | Not confirmed on new people, not kept (D98, D106) |
| F1+ v1.1, movement check | `f1_plus/core.py` + `f1_plus/movement.py` | Tested, not kept (D97) |
| F1+ with the small MLP instead of the fixed mix | `f1_plus/mlp.py` (training and test: `benchmarks/mcd_mlp.py`) | Tested twice, not kept (D110, D111); the network is now the checker |
| HR v3 | `hr_v3/` | Separate method, plain-window app `apps/hr_app.py` (D90) |
| POS, full face | `pos_full_face.py` | Comparison |
| CHROM, full face (F1) | `f1_chrom.py` | Comparison |
| CHROM, forehead + cheeks (R0) | `r0_chrom.py` | First baseline |

F1+ steps 2 and 3 failed their tests, so they exist only as experiments in `benchmarks/hr_steps.py` and `hr_check.py`.

## Other methods we tested

| Method | Formula or model | Test code |
|---|---|---|
| GREEN, OMIT, GREEN + SSA, ASF + CHROM | `rppg/classical/{green,omit,ssa,asf}.py` | `benchmarks/hr_table.py` |
| 2SR | `rppg/classical/twosr.py` | `benchmarks/round1/hr_2sr.py` |
| CHROM, 21 face patches (V4) | `configs/deployment/round1_classical_v4.yaml` | `benchmarks/round1/hr_fullskin.py` |
| CHROM + noise removal | `rppg/classical/artefact.py` | `benchmarks/round1/hr_artefact.py` |
| Small patch network, first try (D83; not the one in `patch_net/`) | `rppg/neural/patchnet.py` | `benchmarks/round1/hr_patchnet.py` |
| EfficientPhys-C | external toolbox | `benchmarks/round1/hr_efficientphys.py` |

## Shared parts

`vision/` (find the face), `roi/` (skin regions), `buffer/`, `signal/` (filters, spectrum, tracking), `rppg/classical/`
(pulse formulas), `runtime/` (face pass and 1 s windows). `classical.py` here runs the three simple comparison methods.

Results: [HR_RESULTS.md](../../../docs/HR_RESULTS.md). Diagrams: [architecture](../../../docs/architecture/README.md).
