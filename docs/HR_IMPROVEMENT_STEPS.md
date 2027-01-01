# Heart rate (HR): what to try, one by one

Written 2026-12-30. Starting point: F1+ v1.0 (D96). We change one part at a time, test it, and keep it only if it passes the rule below.

## Why high HR comes first

From the 215 front-camera 30 s pieces of the MCD-rPPG pilot (20 people):

- 24 pieces are badly wrong (more than 10 bpm off), and 20 of them are at 90 bpm or more (57 pieces, 13 people).
- All 20 read too low. In 14 of them the true pulse is still among the 3 strongest peaks.
- 16 of the 20 come from 3 people, so any gain must be confirmed on new people.

## Steps

Order from here: step 11, if the user wants it. Step 9 (and 4 to 6) when real movement videos are available. Step numbers are only names.

| Step | What to try | What it could fix | Paper (file in `docs/references/`) | Status | Result |
|---|---|---|---|---|---|
| 1 | Reduce the pull towards low HR: divide out the usual background pattern | High HR read too low | [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>) | Passed on the pilot (D98), **not confirmed on 50 new people (2027-01-01, D106)** | 90+ bpm error 12.6 -> 9.2; below 90: 1.26 -> 1.49; UBFC unchanged at 1.97. New people: 90+ bpm 3.92 -> 3.78 (not clear); below 90: 2.28 -> 2.91 (worse, limit 0.3) |
| 2 | Trust unclear moments less when tracking | Tracking locking onto a false low peak | [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>) | **Failed (2026-12-30), not kept** (D99) | On top of step 1: 90+ bpm error stayed at 9.2; below 90 rose to 1.68 (limit 1.56); UBFC 2.03 |
| 3 | Show "No clear result" when methods disagree | Wrong numbers shown as final | [rPPG-VQA (2026)](<references/Wrong Readings - rPPG-VQA Video Quality (2026).pdf>), [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>) | **Taken out (2026-12-30, user decision, D101)**: it needs HR v3, and the two methods stay separate. It had narrowly missed its rule (D100). **Built into F1+ without HR v3: also failed (D102)**, badly wrong share 8.3 % (CHROM against POS) and 6.9 % (full face against forehead + cheeks), needed 5.95 % | Badly wrong share among shown results 9.3 % -> 5.9 % (needed 4.65 %); refused 30 of 215, including 21 good ones. Full videos: wrong 3 -> 1, refused 4 of 40 |
| 4 | Remove movement with an adaptive filter (NLMS) | Movement mistaken for pulse | [Pulse Tracking in Fitness (2025)](<references/High HR - Pulse Tracking in Fitness (2025).pdf>) | Not started | |
| 5 | Line up the face more precisely between frames (optical flow) | Errors from head movement | [Pulse Tracking in Fitness (2025)](<references/High HR - Pulse Tracking in Fitness (2025).pdf>) | Not started | |
| 6 | Better face areas: leave out mouth and jaw, prefer skin facing the camera | Talking and face turns | [SKIA (2026)](<references/Movement - SKIA Lower-Face Motion (2026).pdf>), [Angle-guided ROI (2026)](<references/Movement - Angle-guided ROI and Graph Denoising (2026).pdf>) | Not started | |
| 7a | Small MLP that reads both spectra, in place of the fixed 0.7/0.3 mix | Picking the wrong peak, mostly at high HR | Idea from [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>); the design is ours | **Tested twice (2027-01-01), not kept** (D110, D111) | 50 validation people, F1+ 2.71. First try 2.53 (not clear), but 105 or more 4.83 -> 8.78: it pulled unusual HR towards the usual one. Second try fixed that (105 or more 4.83 -> 2.54), but below 90 got worse (2.26 -> 2.75) and the total stayed the same (2.79) |
| 7b | The paper's larger network on colour patches of the face | Recordings where CHROM and POS show no clear pulse | [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>) | **Passed its one-time test (2027-01-02), kept, in the app** (D113 to D115) | 50 new people, 30 s pieces: 2.47 -> 0.56; 105 or more 13.71 -> 0.47; wrong by more than 10 bpm 6.7 % -> 0.2 %. UBFC the same (1.97 -> 2.03) |
| 7c | The small MLP only as a checker: F1+ gives the number, and it is shown only if the MLP agrees and is sure | Wrong numbers shown as final (the aim of step 3, without HR v3) | Idea from [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>) | In the app from 2027-01-01 until the patch network replaced F1+ there (D112, D115); stays with F1+ | Validation pieces wrong by more than 10 bpm 7.5 % -> 2.1 %, with 11 % not shown |
| 8 | Tune the CHROM / POS weights: 0.5/0.5, 0.6/0.4, 0.7/0.3 (now), 0.8/0.2 | One method pulling the result to a wrong peak | None; our own check. The present weights come from HR v3 and were never tuned on our videos | **Tested (2027-01-01), not kept** (D108): 0.7/0.3 stays | 0.5/0.5 was best on the 150 training people (4.02 -> 3.58), but not clearly better on the 50 validation people (2.72 -> 2.61, interval includes 0) |
| 9 | Artifact regression on **real** movement (as in F1+ v1.1, only when movement is clear) | Head or background movement in the app | None; continues our own test D97 | Planned; needs videos with real movement, such as MMPD (access must be requested) | Simulated shake only (D97): 4.38 bpm with it, 4.16 without, and no result for 7 of 40 |
| 10 | Lock only onto a detection that has face landmarks | Whole recordings without a result, because the tracker followed a bigger object that is not a face | None; found in our own test | **Done (2027-01-01), kept** (D109) | Videos without a result 10 -> 0 of 400; the other 390 and the 59 development videos unchanged |
| 11 | Train the patch network also with light that changes in a rhythm and with lost pictures | Light or a slow camera mistaken for a pulse | None; found in our own test (D115) | Not started, the user decides; needs its own rule and new people for a fair test | Now: light changing by 0.2 to 1 % in a rhythm gives a badly wrong number in 6 to 17 % of recordings (F1+ 0.9 %); cameras below 20 pictures per second are refused |

Steps 1 to 6 are our adaptations of the papers' ideas, not exact copies.

Notes:

- **Step 2:** in the paper, the full reliability layer made plain CHROM and POS worse, so this may fail.
- **Step 3:** also report how often it refuses, because refusing is not the same as fixing.
- **Step 4:** our simpler always-on version helped above 90 bpm but hurt below it.
- **Step 8:** choose the weights on the new training people only, then check that one choice once on the validation people. Step 1 was dropped (D107), so no background pattern is needed. Exact rule: D108. Keep 0.7/0.3 unless the new weights pass the rule below **and** the 95 % interval of the improvement, by person, excludes 0.
- **Step 9:** compare F1+ v1.0, with and without the regression, on the same videos. Keep it only if it clearly helps on moving videos, does not make still videos worse by more than 0.3 bpm, and the share without a result is reported. It must run inside the single F1+ path. Risk: movement in rhythm with the pulse can remove part of the pulse. Its movement measure could also give a "Too much movement, please record again" message, if that rarely rejects good recordings.
- **Step 7:** fix the training and test people before looking at any result (done, D105). The 20 pilot people are development data.

## Rule for keeping a change

- Steps 1 to 6: test on the 59 full videos (40 MCD-rPPG, 19 UBFC) and the 215 pieces.
- Keep it only if the average error at 90 bpm or more drops (30 s pieces: F1+ v1.0 12.6 bpm, F1+ with step 1 9.2 bpm), and neither HR below 90 nor UBFC gets worse by more than 0.3 bpm.
- Record failures too. Trying many changes on the same videos means some will look better by luck.
- Test the winner once on new people, including many with high HR, before calling it better.

## Left out for now

- [Adaptive HR Correction (2026)](<references/Wrong Readings - Adaptive HR Correction (2026).pdf>): needs a correct start, and F1+ already does similar smoothing.
- [Reliability in Low Light and High HR (2025)](<references/High HR - Reliability in Low Light and High HR (2025).pdf>): shows the high HR problem (5 of 8 methods got worse) but offers no fix.
