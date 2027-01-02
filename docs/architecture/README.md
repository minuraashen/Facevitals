# Architecture diagrams

- `edge-runtime.mmd`: Mermaid source for edge-first inference with future extensions.
- `edge-runtime.svg`: corresponding static overview.
- `dataset-development.mmd`: Mermaid source for offline development and independent evaluation.
- `dataset-development.svg`: corresponding static overview.
- `hr-final-v3.mmd` / `.dot` / `.svg`: the chosen HR method (D90, provisional), drawn from `src/facevitals/methods/hr_v3/`, its frozen settings and the record-first app (D92). Green: pulse path; yellow: noise references; dashed grey: removed step.
- `hr-f1-chrom.mmd` / `.dot` / `.svg`: F1-CHROM, the simpler method that ties with HR v3 on MCD-rPPG (D95), drawn from `configs/deployment/round1_classical.yaml` with the `full_skin` region. Comparison method; it also runs in the older `live_hr.py` demo. Same colours; dashed grey: HR v3 steps it does not have.
- `hr-f1-plus.mmd` / `.dot` / `.svg`: F1+ v1.0 (D96), F1-CHROM plus POS and tracking, with its checker (D112), drawn from `src/facevitals/methods/f1_plus/core.py` and `checker.py`. Better than F1-CHROM on 50 new people (D106); in the browser app until D115. Purple: the parts added to F1.
- `hr-f1-plus-v1.1.mmd` / `.dot` / `.svg`: F1+ v1.1 (D97), v1.0 plus a movement check, drawn from `src/facevitals/methods/f1_plus/core.py` and `movement.py`. Tested, not adopted. Purple: the new check; yellow: movement measurements.
- `hr-f1-plus-step1.svg` (SVG only): not kept (D107): F1+ v1.0 plus improvement step 1 (D98), dividing out the usual background pattern, drawn from `src/facevitals/methods/f1_plus/step1.py`. Passed on the development videos, not confirmed on 50 new people (D106). Purple: the new part; yellow: its fixed input.
- `hr-patch-network-simple.svg` (SVG only, edited by hand): the method of the browser app in four simple steps, for a quick overview; the exact version is the next one.
- `hr-patch-network.mmd` / `.dot` / `.svg`: the larger patch network (D113, D114), **the method of the browser app (D115)**, drawn from `src/facevitals/methods/patch_net/core.py`. It takes the place of CHROM, POS and their mix; face finding, tracking and median are those of F1+. Purple: trained parts; yellow: background and head movement; dashed grey: training only.
- `module-map.mmd` / `.dot` / `.svg`: Round 1 code modules (folders) in data-flow order, used to divide implementation work; work packages are in `docs/archive/round1/ROUND1_WORKPLAN.md`.

Paste `.mmd` content into https://mermaid.live/ or a Mermaid-enabled Markdown renderer to edit. SVGs are separately rendered Graphviz equivalents of the same flows; their layout differs from Mermaid. `.dot` files are provided as the exact SVG source. Dashed paths indicate future modules. The neural branch is optional; independent classical-only and neural-only modes must be available for benchmarking. Ground truth never enters live inference. See project plan for interface contracts and detailed decisions.

## Colour legend (edge runtime)

- Green: active Round 1 path (GREEN/POS/CHROM, HR estimation).
- Orange: optional components (facial crop buffer, quality decision).
- Grey dashed: later work (ICA next; neural after Round 2; SpO₂ Round 2; BP Round 3).
- Red: failure handling. Every failure source (sampling below 6 fps or dropped frames, no face or target lost, ROI not visible, low waveform quality) ends in the invalid state, which reports no value. Target change or a long gap resets the signal buffer.

## Re-rendering

Graphviz is installed in the `myenv` conda environment. After editing a `.dot` file:

```bash
conda activate myenv
dot -Tsvg edge-runtime.dot -o edge-runtime.svg
dot -Tsvg dataset-development.dot -o dataset-development.svg
dot -Tsvg hr-final-v3.dot -o hr-final-v3.svg
dot -Tsvg hr-f1-chrom.dot -o hr-f1-chrom.svg
dot -Tsvg hr-f1-plus.dot -o hr-f1-plus.svg
dot -Tsvg hr-f1-plus-v1.1.dot -o hr-f1-plus-v1.1.svg
dot -Tsvg hr-patch-network.dot -o hr-patch-network.svg
```

Update the matching `.mmd` in the same change so both sources stay consistent.
