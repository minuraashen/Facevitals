# 11 — Competition Intro Video Notes

Source: summary of the organizers' intro / training session video (provided by the team, 30 Nov 2026).

## Summary (as provided)
- Challenge: extract **HR, SpO₂ and BP** from **RGB facial video**, contactless, under real-world constraints.
- Teams must follow **ethical / IRB rules**, register, and progress through **three rounds** (HR → +SpO₂ → +BP), with **live verification at ICASSP 2027**.
- Evaluation emphasizes handling constraints (low light, skin tones, low resolution/bandwidth, aging, occlusion), **innovation, performance and clarity**.
- Organizer dataset: **1,909 participants** across **3 skin tones × 3 lighting conditions × 3 task types**.
- Organizer pipeline: extract frames → segment background → detect face → crop ROI (forehead/cheeks) → split RGB channels → compute features for models (= the BioVision starter, see [08](08_starter_code_analysis.md)).
- **Any** ML/DL or signal-processing approach allowed; public or self-collected datasets allowed; **must follow naming and submission formats**.
- Deliverables per round: R1 HR; R2 +SpO₂; R3 +BP, each with **technical report, code and demo**.
- Dataset access issues due to **Google account compatibility**; organizers answer queries daily.
- MathWorks presenters demoed a MATLAB workflow from offline ROI extraction to HR estimation (see [07](07_matlab_simulink_workflow.md)).
- MATLAB/Simulink toolboxes: image acquisition, segmentation, deep learning, Python interoperability, model import/export.
- Simulink: streaming, buffering, latency/throughput analysis, processor-in-the-loop (PIL), hardware deployment verification.
- Resources: MATLAB software access ("MetAP" in the summary — likely the complimentary MATLAB licence / campus programme), self-paced Onramps, AI agent toolkits, GitHub examples.
- Organizers will evaluate **full-video submissions (30 s)** against **medical-grade reference**, using **private test data** and possibly a **live feed**.
- Participant videos (public or self-collected) must be **raw and unmasked**; follow IRB/consent rules; **submit the videos with the results**.
- Starter code will be posted; teams **may modify models between rounds**; **MATLAB toolkits are not mandatory**.

## New information not in the PDFs
| # | Item | Impact |
|---|---|---|
| 1 | **Round 1 deadline extended by one week → 6 Dec 2026** (team-reported; confirm on the official channel) | Update plan; result date likely shifts too |
| 2 | Organizer dataset size: **1,909 participants**, 3 skin tones × 3 lighting × 3 tasks | Much larger than the PDFs imply; still only 3 skin tones → C2 needs public data for Fitzpatrick I/II and VI extremes |
| 3 | **Private test set** held by organizers (+ possibly live feed) | Answers open question 16 in [10](10_ambiguities_open_questions.md): our code must run end-to-end on **unseen videos** → robust, no per-subject hand tuning, no hard-coded paths |
| 4 | Test clips are **full videos of ~30 s** | Design the HR window around 30 s (one estimate per video **plus** a per-second trace); SpO₂ starter's 0–30 s sampling matches this |
| 5 | Reference is **medical-grade** | Confirms clinical-validation framing |
| 6 | Submitted videos must be **raw and unmasked** | Constraint simulations (low light, low res, mask, bitrate) should be applied **by our code** to raw videos, not baked into the submitted video — or submit both raw and simulated, with the simulation script |
| 7 | Dataset access blocked by **Google account compatibility** | If we can't download, email organizer (CC sp-competitions list) early; try a personal Gmail account |
| 8 | Models may change between rounds | No lock-in from Round 1 choices |
| 9 | Judging wording "innovation, performance, clarity" | Report clarity matters — make the report readable and the constraint justifications explicit |

## Possible conflicts with the PDFs
- "Raw, unmasked" videos vs **C7 (mask)** constraint: we likely must **synthesize masks** in code on raw videos (rule book also allows simulating occlusion), rather than submitting masked recordings. Ask if real masked recordings are acceptable.
- "Starter code will be posted" — the repo already has the BioVision SpO₂ starter; an HR starter (or updated code) may still come.
