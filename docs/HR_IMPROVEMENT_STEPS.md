# Heart rate (HR): what to try, one by one

Written 2026-12-30. Starting point: F1+ v1.0 (D96). We change one part at a time, test it, and keep it only if it passes the rule below.

## Why high HR comes first

From the 215 front-camera 30 s pieces of the MCD-rPPG pilot (20 people):

- 24 pieces are badly wrong (more than 10 bpm off), and 20 of them are at 90 bpm or more (57 pieces, 13 people).
- All 20 read too low. In 14 of them the true pulse is still among the 3 strongest peaks.
- 16 of the 20 come from 3 people, so any gain must be confirmed on new people.

## Steps

| Step | What to try | What it could fix | Paper (file in `docs/references/`) | Status | Result |
|---|---|---|---|---|---|
| 1 | Reduce the pull towards low HR: divide out the usual background pattern | High HR read too low | [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>) | **Passed (2026-12-30), kept** (D98) | 90+ bpm error 12.6 -> 9.2; below 90: 1.26 -> 1.49; UBFC unchanged at 1.97. Needs new people to confirm |
| 2 | Trust unclear moments less when tracking | Tracking locking onto a false low peak | [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>) | **Failed (2026-12-30), not kept** (D99) | On top of step 1: 90+ bpm error stayed at 9.2; below 90 rose to 1.68 (limit 1.56); UBFC 2.03 |
| 3 | Show "No clear result" when methods disagree | Wrong numbers shown as final | [rPPG-VQA (2026)](<references/Wrong Readings - rPPG-VQA Video Quality (2026).pdf>), [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>) | **Taken out (2026-12-30, user decision, D101)**: it needs HR v3, and the two methods stay separate. It had narrowly missed its rule (D100). **Built into F1+ without HR v3: also failed (D102)**, badly wrong share 8.3 % (CHROM against POS) and 6.9 % (full face against forehead + cheeks), needed 5.95 % | Badly wrong share among shown results 9.3 % -> 5.9 % (needed 4.65 %); refused 30 of 215, including 21 good ones. Full videos: wrong 3 -> 1, refused 4 of 40 |
| 4 | Remove movement with an adaptive filter (NLMS) | Movement mistaken for pulse | [Pulse Tracking in Fitness (2025)](<references/High HR - Pulse Tracking in Fitness (2025).pdf>) | Not started | |
| 5 | Line up the face more precisely between frames (optical flow) | Errors from head movement | [Pulse Tracking in Fitness (2025)](<references/High HR - Pulse Tracking in Fitness (2025).pdf>) | Not started | |
| 6 | Better face areas: leave out mouth and jaw, prefer skin facing the camera | Talking and face turns | [SKIA (2026)](<references/Movement - SKIA Lower-Face Motion (2026).pdf>), [Angle-guided ROI (2026)](<references/Movement - Angle-guided ROI and Graph Denoising (2026).pdf>) | Not started | |
| 7 | Train a small network with many after-exercise videos | Overall error | [Fail-Visible HR (2026)](<references/Wrong Readings - Fail-Visible HR on MCD-rPPG (2026).pdf>) | Later, needs a download | |

Steps 1 to 6 are our adaptations of the papers' ideas, not exact copies.

Notes:

- **Step 2:** in the paper, the full reliability layer made plain CHROM and POS worse, so this may fail.
- **Step 3:** also report how often it refuses, because refusing is not the same as fixing.
- **Step 4:** our simpler always-on version helped above 90 bpm but hurt below it.
- **Step 7:** fix the training and test people before looking at any result. The 20 pilot people are development data.

## Rule for keeping a change

- Test on the 59 full videos (40 MCD-rPPG, 19 UBFC) and the 215 pieces.
- Keep it only if the average error at 90 bpm or more drops (F1+ v1.0: 12.6 bpm), and neither HR below 90 nor UBFC gets worse by more than 0.3 bpm.
- Record failures too. Trying many changes on the same videos means some will look better by luck.
- Test the winner once on new people, including many with high HR, before calling it better.

## Left out for now

- [Adaptive HR Correction (2026)](<references/Wrong Readings - Adaptive HR Correction (2026).pdf>): needs a correct start, and F1+ already does similar smoothing.
- [Reliability in Low Light and High HR (2025)](<references/High HR - Reliability in Low Light and High HR (2025).pdf>): shows the high HR problem (5 of 8 methods got worse) but offers no fix.
