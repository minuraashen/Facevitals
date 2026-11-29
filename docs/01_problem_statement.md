# 01 — Problem Statement

## Motivation (rule book §1)
- Camera-based vital sign monitoring: a phone's ordinary front/rear camera estimates physiological parameters by observing subtle changes in facial skin over a **short video**.
- Valuable where clinical infrastructure is limited: **remote villages, ambulances, disaster-response zones, telehealth consultations, home monitoring of elderly / chronically ill**.
- Traditional measurement = separate contact devices (pulse oximeter on finger, BP cuff, thermometer, ECG leads); each solves one problem, patient must be physically present with the right equipment.
- Physics: every heartbeat → blood-volume change → imperceptible rhythmic changes in skin colour / reflected light. Recoverable computationally from RGB video = **remote photoplethysmography (rPPG)**. "A single smartphone camera pointed at a person's face for **under a minute** could recover the same vital signs a nurse would otherwise take **five separate instruments** to collect."
- **The central challenge is reliability outside the lab.** Commercial systems work with good lighting, high-res cameras, one cooperative frontal subject. Real world: dim/uneven light, skin tones and conditions vary widely, low-res / unstable bandwidth cameras, elderly with wrinkled/aged skin, vitiligo, partial masks, multiple faces in frame.
- Why it matters: current solutions **depend on heavy cloud computation**, are **validated only on narrow curated datasets**, or are **not tested for fairness across skin tone, gender, age**. Robust, edge-deployable, clinically validated extraction from plain RGB (no thermal/contact) is an open problem.

### Reference videos the organizers ask us to watch
1. FaceHeart Vitals™ demo — https://www.youtube.com/watch?v=S2u2fLW2fHI
2. Binah.ai smartphone-only vitals — https://www.youtube.com/shorts/GqcO0WK-hY8
3. Binah.ai (Bvue) CES demo — https://www.youtube.com/watch?v=qDDGioLrNpU

## Task (rule book §2.1)
Design a **real-time system** that extracts **three vital physiological parameters** using **only RGB facial video**:

| Vital | Output | Ground-truth instrument (§2.4) |
|---|---|---|
| **Heart Rate (HR)** | bpm | Pulse oximeter **or** ECG-derived HR |
| **SpO₂** | % | **Clinical** pulse oximeter |
| **Blood Pressure (BP)** | systolic / diastolic (mmHg) | **Calibrated** oscillometric or auscultatory sphygmomanometer |

**Forbidden inputs:** thermal, NIR, or contact-based sensing of any kind. Extraction must work from colour **and motion** variations captured by a standard RGB camera (rPPG and related SP/DL approaches).

### The system must support
- **Offline (recorded video) and online (live-stream) inference**
- **Low-resolution video input** (consumer / remote-area cameras)
- **Clinical-grade validation** — benchmarked against standard reference datasets and ground-truth clinical devices

### Must generalize independent of
- **skin tone**, **gender**, **facial orientation**
- and remain functional in **low light (illuminance ≤ 50 lux)** — where most rPPG methods degrade sharply due to poor SNR in colour channels.

### Allowed approaches
Classical SP (e.g. **chrominance-based rPPG**, **ICA/PCA blind source separation**), ML, DL, or hybrids. Design for **eventual edge deployment**.

### Hardware
**Raspberry Pi** is the *recommended, optional* common target platform (fairness/reproducibility). MathWorks' **Raspberry Pi Blockset** supports deploying AI models/apps to it. "The feasibility of this platform will be evaluated further." Round 3 judges real-time performance on it **where a Raspberry Pi is used**.

## Scope by round (detail in [03](03_rounds_tasks_evaluation.md))
- **Task 1 / baseline:** HR under controlled ideal conditions + ≥ 2 constraints addressed.
- **Round 1:** HR under controlled **and** uncontrolled conditions, with constraints.
- **Round 2:** HR + SpO₂ jointly.
- **Round 3:** HR + SpO₂ + BP simultaneously, clinical validation mandatory, live/real-time demo under ≥ 2 constraints.

Organizer Q&A: **HR-only entry is not possible** — the final system must estimate all three.

## Experimental setup (Figure 1 of rule book / pilot study)
Seated subject; camera on a tripod in front of the face; a separate light source on its own stand directed at the subject; reference instruments (pulse oximeter, thermometer, BP device) recorded in sync; Von Luschan skin-tone chart on the table. Figure label shows **95 cm** camera distance, while the Task 1 spec says **40–60 cm** (see [10](10_ambiguities_open_questions.md)).
