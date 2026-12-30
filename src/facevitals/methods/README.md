# Heart-rate methods

Each method has its own file or folder. No method uses another method's code; shared parts are listed below.

| Method | Code | Status |
|---|---|---|
| **F1+ with step 1** | `f1_plus/step1.py` (app engine: `f1_plus/live.py`) | **Current best, in the main app** (D98, D103) |
| F1+ v1.0 | `f1_plus/core.py` | Base of the method above (D96) |
| F1+ v1.1, movement check | `f1_plus/core.py` + `f1_plus/movement.py` | Tested, not kept (D97) |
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
| Small patch network | `rppg/neural/patchnet.py` | `benchmarks/round1/hr_patchnet.py` |
| EfficientPhys-C | external toolbox | `benchmarks/round1/hr_efficientphys.py` |

## Shared parts

`vision/` (find the face), `roi/` (skin regions), `buffer/`, `signal/` (filters, spectrum, tracking), `rppg/classical/`
(pulse formulas), `runtime/` (face pass and 1 s windows). `classical.py` here runs the three simple comparison methods.

Results: [HR_RESULTS.md](../../../docs/HR_RESULTS.md). Diagrams: [architecture](../../../docs/architecture/README.md).
