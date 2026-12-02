# 11 — Online Training Session (6 Nov 2026): notes from the transcript

**Source:** the recorded session *"2027 SP Cup Online Training Session-20261106 1346-1"* (96 min, video + `.vtt` transcript, repo root). Speakers:
- Dr. Vijay Jeyakumar, Abirami Thirupathy and Dr. Venkateswaran N (organizers);
- Praful Pai and Liping Wang (MathWorks).

Timestamps are `h:mm:ss` in the recording. The transcript is automatic speech recognition, so names and numbers can be garbled; quotes are lightly cleaned.

**History:** this file used to hold a second-hand summary of the same session (30 Nov). It was rewritten on 2 Dec 2026 from the transcript itself. That fixed two errors (the participant count and "models may change between rounds") and added several points the summary had missed.

## 1. Evaluation and what is scored
| Time | What was said | What it means for us |
|---|---|---|
| 1:24:56 | *"The entire heart rate is per video itself, it's not per window or per frame… evaluated based on the entire video that is given by 30 s video."* | **One HR per ~30 s video is the scored number.** Our `clip_hr_bpm`; the per-second track is extra. |
| 1:27:13 | *"We are not going to expect any result per window or per frame. It's going to be the entire video."* | Same. |
| 1:32:06 | *"In Round one we will be giving the recorded video and as well as you should give some access to the camera so that we can also get some live feed video."* | **Round 1 evaluation may use a live camera**, not only files. We need a live mode (interactive app). |
| 1:28:26 | *"I recommend all the teams to develop your models, maybe you can give some access to the live video feed."* | Same. The rule book also requires *"both offline (recorded video) and online (live-stream) inference"* (§2.1). |
| 1:32:22 | *"The score is purely based on the predicted result of your model versus the actual results provided by the medical instruments."* | Accuracy against their reference devices; in live mode the subject wears the devices (1:32:38). |
| 0:14:05, 0:16:09 | Evaluators may check results *"in a real time manner or maybe a recorded video"*, verified *"parallelly with the medical grade instruments"* in Rounds 1 and 2 as well. | Same. |
| 1:23:33 | *"Will an official validation or test data set be released? I don't think it will be released… submissions… based on a private testing set."* | We report our own validation and test splits (docs/10 #16). |
| 1:24:27 | For the lighting constraint: *"people who have consistent outputs, so that is measured as an evaluation parameter."* (garbled passage) | Consistency of the outputs counts. Our pipeline is deterministic: same video → same result. |
| 1:27:35 | Better accuracy on 2 constraints vs robustness on 4: *"we can leave it to the judges."* | No rule; more constraints earn more credit (0:12:06). |
| 0:16:44 | Criteria: innovation; thoroughness of experiments; validation-set performance; test-set performance; model and time complexity; quality and clarity of report and presentation. | The six criteria (docs/03). |

## 2. Code and deliverables
| Time | What was said | What it means for us |
|---|---|---|
| 0:23:58 | Constraints may be separate functions, but *"all these functionalities must be [combined] together and finally you should give one main function to run your program so that the evaluator can access your entire code… estimate your results in [a] real time manner."* | `process_round1.py`, plus the interactive app for live use. |
| 0:32:57 | A unified model is not required: *"recommend having one main function that integrates these individual modules."* | Same. |
| 1:22:17 | *"You have to submit the video along with the results. That's the requirement."* | `target_video.mp4` per recording. |
| 0:14:42, 0:35:15 | Each round: report, code, PPT, demo video (*"will be updated further in the FaceVitals webpage"*). | Same. |
| 0:24:37 | Organizer starter demo: *"I have deployed my machine learning algorithm as a web application… Let me upload a test video of 30 s"*, the SpO₂ app (`App.py`, Streamlit; docs/08). | The organizers think in terms of an interactive app. |
| 0:43:28 | MathWorks: *"this is what the app itself looks like"*, a MATLAB app (crop face → segment skin → regions → HR ≈ 72). | Same. |
| 1:04:39 | MathWorks Simulink streaming demo: HR and processing fps drawn on the video; *"analyse the latest 10 s and update every second"* (1:03:21). | Our live mode: 8 s window, update every 1 s, fps shown. |
| 1:34:46 | MATLAB toolkits are **not mandatory**. | — |

## 3. Rounds: keep the architecture
| Time | What was said | What it means for us |
|---|---|---|
| 0:15:02 | Round 2 must keep every Round 1 constraint; more may be added: *"they should not drop any constraints."* | C1, C4 and C5 stay for good. |
| 1:29:19–1:30:08 | Asked whether models can be replaced between rounds: *"the same architecture can be improvised to extract SpO₂ in round two… don't deviate from your actual model."* | **Improve the Round 1 architecture; don't replace it.** Our front end and ROI traces are built to carry SpO₂ (Round 2) and BP (Round 3). |
| 0:15:34 | Round 3 at ICASSP: live demo of all three parameters, own hardware setup, *"very good efficiency"*. | Raspberry Pi plan (docs/10 #14). |

## 4. The organizer dataset
| Time | What was said | What it means for us |
|---|---|---|
| 0:17:21 | Camera **40–60 cm** in front of the subject, dedicated light source. | Matches the PDFs. |
| 0:17:38 | Three light levels, as transcribed: *"200 luminants, thousand plus luminants and more than 2000 thousand plus… dim, medium and bright."* | **Dim ≈ 200 lux, Med ≈ 1000+ lux, Bright ≈ 2000+ lux** (approximate; garbled). **The Dim clips are not ≤ 50 lux, so they are not real C1 data**; C1 must be simulated. |
| 0:18:13 | *"Thermometers as well as blood pressure devices… synchronized during the examination and recording."* | The reference readings were taken during the recording. Still one spot value per clip, at no stated moment. |
| 0:18:30 | Skin tone by the Von Luschan chart, grouped into three tones (bright, medium, dark). | Matches `skin_tone`. |
| 0:19:27 | Tasks: **brisk walk 30 s**, **stair climbing 30–60 s**, **10–15 sit-ups**. | Confirms `task_desc` in the manifest (Task 1 / 2 / 3). |
| 0:20:06 | *"We considered 1909 participants both normal and as well as abnormal. For abnormal participants, we didn't insist anyone to perform these three tasks."* | **The count is unreliable.** "1909" appears only in this automatic transcript, and **no PDF gives a count**. We received **202 subjects** (103 Normal + 99 Abnormal). The spoken number may have been ~199. Check by listening at ~0:20:15 before quoting any number. Abnormal subjects only rest: confirmed by SRMC_AB, all `Resting`. |
| 1:22:41 | Public data below 1280×720 may be upscaled to a common 1280×720. | Not needed: we use organizer data only. |
| 0:41:00 | Dataset access goes through Google accounts; compatibility issues are handled per team. | Resolved for us. |

## 5. MathWorks part (0:42–1:21)
- **Workflow:** offline algorithm → streaming → processor-in-the-loop → standalone hardware (docs/07).
- **Streaming:** sliding window plus buffer; trade-off between window length, update rate and latency (1:03:21–1:04:17). Their demo processed about **4.7 fps** against a 28.7 fps video (1:06:40). Throughput matters as much as latency.
- **Deployment:** Raspberry Pi for lightweight prototypes, NVIDIA Jetson for neural networks (1:11:05).
- **Licences and training:** complimentary MATLAB licence and self-paced Onramp courses via the SP Cup page (1:14:19).
- **AI tools:** MATLAB Copilot; the MCP server for external AI agents (1:17:03).

## 6. Not answered in the session
These are still open (docs/10, "Questions still worth asking"):
- whether `facial_video` may reference `target_video.mp4` instead of embedding raw frames;
- how live-camera access will be provided;
- whether degraded constraint videos must be submitted;
- whether there is a submission size limit.
