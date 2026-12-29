# Architecture diagrams

- `edge-runtime.mmd`: Mermaid source for edge-first inference with future extensions.
- `edge-runtime.svg`: corresponding static overview.
- `dataset-development.mmd`: Mermaid source for offline development and independent evaluation.
- `dataset-development.svg`: corresponding static overview.
- `hr-final-v3.mmd` / `.dot` / `.svg`: the chosen HR method (D90, provisional), drawn from the v3 code on `main` (`a745a78`) and its frozen settings. Green: pulse path; yellow: noise references; dashed grey: removed step. Code in this branch: `src/facevitals/hr_v3/` (D91).
- `module-map.mmd` / `.dot` / `.svg`: Round 1 code modules (folders) in data-flow order, used to divide implementation work; work packages are in `docs/ROUND1_WORKPLAN.md`.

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
```

Update the matching `.mmd` in the same change so both sources stay consistent.
