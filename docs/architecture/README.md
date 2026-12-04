# Architecture diagrams

- `edge-runtime.mmd`: Mermaid source for edge-first inference with future extensions.
- `edge-runtime.svg`: corresponding static overview.
- `dataset-development.mmd`: Mermaid source for offline development and independent evaluation.
- `dataset-development.svg`: corresponding static overview.

Paste `.mmd` content into https://mermaid.live/ or a Mermaid-enabled Markdown renderer to edit. SVGs are separately rendered Graphviz equivalents of the same flows; their layout differs from Mermaid. `.dot` files are provided as the exact SVG source. Dashed paths indicate future modules. The neural branch is optional; independent classical-only and neural-only modes must be available for benchmarking. Ground truth never enters live inference. See project plan for interface contracts and detailed decisions.


**SVGs are stale (30 Nov 2026).** The `.mmd` and `.dot` sources were updated (designated-target tracking, spatial std buffer, submission export, official constraint degradation, organizer baseline B0) but Graphviz was not available to re-render. Regenerate with `dot -Tsvg edge-runtime.dot -o edge-runtime.svg` and `dot -Tsvg dataset-development.dot -o dataset-development.svg` (e.g. after `brew install graphviz`).
