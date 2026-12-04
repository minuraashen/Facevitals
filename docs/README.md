# FaceVitals — Project Knowledge Base

IEEE Signal Processing Cup 2027 — **FaceVitals: Contactless, Bias-Robust Estimation of Heart Rate, SpO₂, Blood Pressure from RGB Facial Videos**
Theme: *Equitable, Edge-Deployable Camera-Based Vital Sign Monitoring* · Sponsor: MathWorks

> ⚠️ **Round 1 submission deadline: 6 December 2026** (extended by one week from 30 Nov, confirmed by official email; results date TBC). Check [06_rules_timeline_contacts.md](06_rules_timeline_contacts.md).

## Source documents (in repo root, git-ignored)
| File | What it is | Pages |
|---|---|---|
| `2027-SP-Cup-Official-Document-FaceVitals.pdf` | **The rule book** — authoritative | 18 |
| `SP_Cup_2027_FaceVitals_Training.pdf` | Organizer training slides (rules, constraints, datasets, starter code, Q&A) | 22 |
| `IEEE SP Cup 2027 - FaceVitals Engineering Workflow with MATLAB and Simulink.pdf` | MathWorks training slides (engineering workflow, streaming, Raspberry Pi/Jetson deployment) | 25 |

When the rule book and slides disagree, the rule book wins unless the slide is an explicit organizer Q&A answer (those clarify the rule book).

## Docs index
| # | File | Read it when… |
|---|---|---|
| 01 | [01_problem_statement.md](01_problem_statement.md) | You need the "what and why" in one place |
| 02 | [02_constraints_C1_C7.md](02_constraints_C1_C7.md) | Choosing / implementing / simulating constraints — **chosen: C1 + C4 + C5** |
| 03 | [03_rounds_tasks_evaluation.md](03_rounds_tasks_evaluation.md) | Planning what each round must deliver and how it's scored |
| 04 | [04_submission_format.md](04_submission_format.md) | Packaging files, `.mat` variables, naming, folders |
| 05 | [05_datasets_and_ethics.md](05_datasets_and_ethics.md) | Picking data (**ours: organizer + public datasets, no own recordings**), licences, ethics |
| 06 | [06_rules_timeline_contacts.md](06_rules_timeline_contacts.md) | Dates, team rules, prizes, travel, contacts, registration |
| 07 | [07_matlab_simulink_workflow.md](07_matlab_simulink_workflow.md) | MathWorks workflow: offline → streaming → PIL → hardware |
| 08 | [08_starter_code_analysis.md](08_starter_code_analysis.md) | Understanding `ML.py` / `App.py` (BioVision SpO₂ starter) |
| 09 | [09_technical_background.md](09_technical_background.md) | rPPG theory, HR/SpO₂/BP methods, metrics formulas |
| 10 | [10_ambiguities_open_questions.md](10_ambiguities_open_questions.md) | Contradictions in the docs + questions to ask organizers |
| 11 | [11_video_intro_notes.md](11_video_intro_notes.md) | Training session (6 Nov 2026), from its transcript: scoring per whole video, live-camera evaluation in Round 1, light levels of the organizer data, keep the architecture across rounds |
| 12 | [12_implementation_checklist.md](12_implementation_checklist.md) | Master to-do list across all rounds |
| 13 | [13_literature_review.md](13_literature_review.md) | **Verified literature review**: algorithms, parameters, constraint evidence (C1/C4/C5), SpO₂, BP, validation standards, benchmarks; PDFs in `../related_papers/` |
| 14 | [14_architecture.md](14_architecture.md) | Round 1 architecture: decision record, pipeline, constraints, evaluation protocol, detailed results |
| 15 | [15_final_results.md](15_final_results.md) | **Round 1 final tables in one place**: main results vs baselines (train + test), ablation, constraints, strata, latency |

## One-paragraph summary
Build a **real-time** system that estimates **HR, SpO₂ and BP (systolic/diastolic)** using **only an RGB camera** (no thermal, NIR or contact sensing), working for **offline video and live streams**, on **low-resolution** input, **validated against clinical reference devices / standard datasets**, and **robust to skin tone, gender, facial orientation, and low light (≤ 50 lux)**. Design for **edge deployment** (Raspberry Pi is the optional common target). Address real-world constraints **C1–C7** (at least **two** from Round 1; more = more credit; never drop one in later rounds). Three rounds of increasing scope: **R1 = HR → R2 = HR + SpO₂ → R3 = HR + SpO₂ + BP with clinical validation and a live demo**. Python or MATLAB both allowed, but file names/structure must follow the rule book exactly.
