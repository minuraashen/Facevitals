# Instructions for Codex and contributors

## Mission and scope
Build FaceVitals incrementally for IEEE SP Cup 2027. Round 1 HR is the active scope. Preserve interfaces for future SpO₂ and BP without implementing unvalidated future estimators now. Read `docs/PROJECT_PLAN.md`, `docs/DATASET_DESIGN.md`, `docs/architecture/README.md` and the relevant local reference papers before making architectural changes. If a reference is missing, state that explicitly; never fabricate paper results or dataset fields.

## Non-negotiable design rules
- Inference input is RGB facial video only. Reference ECG, PPG, pulse oximeter and cuff readings are supervision/evaluation only; never pass them into the deployed estimator.
- Edge runtime must work offline on a Raspberry Pi CPU. Pi 5/8 GB is provisional until hardware is confirmed. Training and bulk data preparation happen externally.
- Preserve raw per-ROI RGB means, timestamps, track IDs, visibility and validity. Keep model-specific transforms separate; do not discard channel DC levels or overwrite raw values.
- Share acquisition, vision, ROI and buffers between methods. Use plug-in estimators and config-selected modes; do not couple HR to a specific neural model.
- Start with GREEN and POS, then CHROM and ICA. Evaluate individual methods before adaptive fusion. EfficientPhys-C is a candidate, not a selected winner.
- Bounded buffers/queues; no unbounded full-frame history. On identity change or long gaps reset affected signal buffers. Do not interpolate across unknown identities.
- Never report an unreliable estimate as valid. Track warm-up, low-quality, missing-face, dropped-frame and unsupported-sampling states. Do not silently carry forward stale measurements.
- Use subject-level splits before windowing or augmentation. Keep official held-out data untouched. Fit learned normalizers, models and thresholds on development data only; use validation for selection, test once frozen.
- No synthetic demographic labels, invented vitals or unapproved human data collection. Preserve license restrictions and consent; no raw facial videos or private clinical metadata in Git.

## Implementation workflow
1. Inspect existing files and agree on the smallest requested task. Avoid building future modules or unnecessary dependencies.
2. Implement explicit data contracts and unit tests; use synthetic signals for mathematical tests, never represent them as real clinical evidence.
3. Keep offline and live inference behavior consistent, account for causal filtering and timestamps. Log configuration, model hash, dataset split and software versions.
4. Test on development hardware, then profile the actual Raspberry Pi. Report measured numbers and blockers rather than promising real-time throughput.
5. Update docs and decision log when changing interfaces or architecture. Keep Mermaid and rendered diagrams consistent. Do not rewrite unrelated modules.

## Acceptance checks
Round 1: correct RGB channel order; accurate timestamp handling; no target switching; GREEN/POS synthetic frequency tests; valid failure states; independent paired HR metrics; baseline plus selected constraints; CPU-only Pi benchmark. Consult official PDF for submission packaging. Do not claim clinical validation or competition compliance without evidence.
