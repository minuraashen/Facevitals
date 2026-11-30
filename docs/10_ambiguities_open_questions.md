# 10 — Ambiguities, Inconsistencies & Open Questions

Things in the documents that are unclear or contradict each other. Ask the organizer (vijayjeyakumar@ieee.org, **CC sp-competitions@listserv.ieee.org**) if any of these blocks us.

## Inconsistencies found in the documents
1. **Task 1 vs Round 1.** The rule book describes "Task 1: Controlled-Environment HR Extraction (Ideal Baseline Case)" *and* "Round 1: One Parameter Extraction (HR)" (controlled + uncontrolled). There's only one Round 1 deadline (6 Dec 2026, extended from 30 Nov), so Task 1 appears to be **part of the Round 1 submission** (the baseline), with Round 1 adding uncontrolled/constrained conditions. Safest: submit both baseline (`Round1_Baseline_None`) and constrained results.
2. **Four folders, three rounds.** Directory structure lists `/Round1_Baseline/`, `/Round2_HR_SpO2/`, `/Round3_Constrained/`, `/Round4_FullSystem_Clinical/`, but the competition has 3 rounds and the naming convention defines Round 1–3 only. Possibly a leftover from an older 4-task draft. Use the folder that matches the current round; ask if unsure.
3. **`.mat` "for Tasks 1 and 2"** — Round 3 uses CSV/live-log deliverables instead; unclear whether a `.mat` is expected for Round 3.
4. **`process_round1.m` with Python.** Organizer answer: Python allowed, "keep the same file names and structure" — i.e. `process_round1.py` presumably acceptable; but strictly "same file names" could mean literally `.m`. A thin `process_round1.m` that calls Python (`pyrunfile`) would satisfy both readings.
5. **Raw video inside `.mat`.** `facial_video` = raw RGB frames — a 60 s 720p 30 fps video is ~5 GB uncompressed. Needs v7.3/HDF5, or ask if a path/reference to `target_video.mp4` suffices.
6. **Camera distance:** Figure 1 says **95 cm**; Task 1 spec and pilot-study slide say **40–60 cm**.
7. **Judging criteria count:** "six equally weighted criteria" but "each of the three finalist teams will be scored on the **five** criteria" — table has six. Treat as six.
8. **Dataset file naming:** rule book `Subject{ID}_{SkinTone}_{Condition}_{Parameter}` (with underscores) vs training slide Q&A `Subject{ID}{SkinTone}{Condition}_{Parameter}` (no underscores) — both cite `Subject014_TypeV_LowLight_HR.csv`, which has underscores → **use underscores**.
9. **Condition tags differ:** submission naming uses `Baseline, LowLight, LowResolution, LowBandwidth`; dataset naming uses `Controlled, Hospital, LowLight, LowRes`.
10. **Annexure numbering** jumps from 1 to 4 (datasets 2 and 3 missing from the table).
11. **Constraint spec C1** lists the three simulation options twice (copy-paste duplicate) — no meaning.
12. **Eligibility examples** mention the 2023 SP Cup / VIP Cup (template leftover).
13. **Final venue:** generic rules say "ICASSP or ICIP"; dates table says **ICASSP, 16–21 May 2027**.
14. **Raspberry Pi** is "recommended, optional", "feasibility will be evaluated further" — yet Round 3 judging includes real-time performance "where a Raspberry Pi is used". Unclear if not using a Pi is penalized.
15. **Skin-tone tolerance (C2):** "pre-specified tolerance" — *we* must define it (state it up front in the report).
16. **Validation set vs test set** (judging criteria 2 & 3): **Partly answered by the intro video** — organizers evaluate on **private test data** (full ~30 s videos, medical-grade reference, possibly a live feed). We still report our own validation results with subject-independent splits; the code must run end-to-end on unseen videos.
17. **Uncontrolled conditions** in Round 1 aren't defined quantitatively.
18. **Pilot dataset skin tones** are "majorly 3 tones" — insufficient alone for full Fitzpatrick I–VI coverage (C2).

## Questions worth asking the organizer
- Is Task 1 a separate deliverable or part of Round 1?
- Is `process_round1.py` acceptable, or must the file literally be `.m`?
- Must `facial_video` inside the `.mat` contain the full raw frames, or can it reference `target_video.mp4`?
- Which folder (`Round1_Baseline` etc.) maps to which round given four folders?
- Is BP calibration with an initial cuff reading per subject allowed in Round 3?
- ~~Will a hidden test set be provided?~~ Yes (private, per intro video). In what format will they run our code on it — do they call our main function, or do we receive videos?
- Submitted videos must be "raw and unmasked" — how should C7 (mask) results be shown: synthetic masks applied in code?
- Is the organizer dataset (with BP) available to all teams in time for Round 2/3, and what's the process timeline?
- Is a demo video length/format specified?

## User's own unclear points
- **What exactly is `target_video.mp4`?** Not defined in the rule book. Our reading: the video(s) we evaluated on and report results for, i.e. our held-out **test split** (subjects never used for training/validation). This is separate from the organizers' **private** test set, which they run our code on themselves.
- **Can we redistribute public-dataset videos (e.g. UBFC) inside our submission?** Licences usually forbid it. The rules ask for citation + screen recording of the process for public data, which suggests that may replace re-uploading. Ask the organizers.
- **For simulated constraints (C4, C5, and C1 on well-lit data), submit the raw video, the degraded video, or both?** Our plan: raw video + the deterministic degradation script; add degraded copies if size allows.
- **"Raw" means unedited by us, not "well-lit".** A real low-light recording (organizer dataset Low Light split) is itself a raw video for C1.

*(Add more here as they come up.)*
