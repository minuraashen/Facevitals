# 02 — Constraints C1–C7

**Rule:** address **at least two** constraints already in the Task 1 / Round 1 submission ("addressed and justified … as a demonstration of the team's intended robustness strategy for later rounds"). Every extra constraint handled **adds to the score** ("more handled = more credit"). Round 2: "Keep the same constraints or add more; **don't drop any**." Round 3: live demo under **≥ 2** constraints ("the same constraints or more").

Each constraint has a **quantified spec** so compliance is verified objectively, not qualitatively. Participants are also encouraged to build a supplementary dataset that incorporates the constraint conditions.

Organizer Q&A: **separate code/models per constraint is fine**, but provide **one main final function that runs the constraints**. One script per constraint is fine.

---

## Summary table
| ID | Constraint | Quantified target | MATLAB simulation / verification |
|---|---|---|---|
| C1 | Low light | **≤ 50 lux** at the face, fixed or auto exposure | `im2double` × gain, then `imnoise` 'poisson' or 'gaussian' |
| C2 | Skin tones & dermatological conditions | Fitzpatrick **I–VI**; per-type error within tolerance of population mean; explicit vitiligo handling | `rgb2lab` → **ITA** angle, report accuracy **per stratum** |
| C3 | Multi-face | Track **one designated target**, reject bystanders | `faceDetector` + `vision.KalmanFilter` / `assignDetectionsToTracks`; `vision.PointTracker`; `opticalFlowRAFT`; `videoTracker` |
| C4 | Low resolution | **≤ 640×480 (VGA)**, stress case **≤ 320×240 (QVGA)**; baseline HD 1280×720 | `imresize` (bicubic) frame by frame, re-run pipeline |
| C5 | Low bandwidth / remote | **≤ 500 kbps**, **≤ 10 fps**; on-device / offline mode | `VideoReader` frame-skip; `VideoWriter` 'MPEG-4' with constrained quality |
| C6 | Aging skin | Ages **60–70+**; accuracy **reported separately** for this subgroup | `imfilter` with edge-emphasizing kernels (wrinkle texture) — supplementary only |
| C7 | Masked face | **≥ 40 %** of lower face occluded | `insertShape` filled patch aligned to landmarks; verify re-weighting to forehead/periocular ROI |

---

## C1 — Low-light operation
**Definition:** performance reported at illuminance **≤ 50 lux**, well below typical indoor lighting.

**Spec ("Room Setup")**
- Type: low-illuminance facial capture (degraded SNR condition)
- Illuminance **≤ 50 lux, measured at the subject's face with a calibrated lux meter**
- Absorption/reflectance: standard indoor skin reflectance (no special surface treatment)
- Purpose: baseline stress-test of rPPG extraction under poor lighting
- Camera: fixed or auto-exposure (rule book), **ISO capped at typical smartphone sensor limits**. The newer training slide says **"≤ 50 lux, fixed exposure"**, so simulate with fixed exposure: no auto-brightening in the signal path.
- **MATLAB simulation (any one):**
  1. *Brightness attenuation:* scale pixel intensities of a well-lit baseline video using `im2double` followed by a multiplicative gain factor to emulate the target lux.
  2. *Sensor noise injection:* `imnoise(I,'poisson')` to emulate photon shot noise (dominant at low illuminance).
  3. *Combined degradation:* brightness attenuation then `imnoise(I,'gaussian',0,var)` to emulate combined shot + read noise.
- Resources: `imnoise`, `im2double`, `imadjust` docs (mathworks.com/help/images/ref/…).

**Python equivalent:** `frame = frame.astype(float)/255 * gain` → `np.random.poisson(frame*peak)/peak` → `+ np.random.normal(0, sqrt(var))` → clip. Keep gain ≈ target_lux / baseline_lux (approximate; sensor response isn't linear—document assumptions).

**Implementation ideas:** temporal/spatial averaging over larger skin ROI, POS/CHROM (normalize illumination), denoising before averaging, low-light enhancement (CLAHE / gamma) for *detection only* (not for the signal path, or the pulsatile component is distorted), longer analysis windows, SNR-based quality gating.

## C2 — Diverse skin tones & dermatological conditions
**Definition:** robustness across the **Fitzpatrick / Von Luschan** skin-tone range and **explicit handling of conditions such as vitiligo** that alter skin reflectance.

**Spec ("Skin Tone Generalization")**
- Type: multi-skin-tone evaluation set
- Classification standard: **Fitzpatrick Skin Type I–VI**
- Purpose: ensure accuracy does not systematically degrade for darker skin tones
- **Acceptance criterion:** per-type error must not deviate beyond a **pre-specified tolerance** from the population mean across all six types (we must pre-specify the tolerance ourselves and state it).
- **MATLAB:** convert facial ROI pixels RGB → L\*a\*b\* with `rgb2lab`, compute **Individual Typology Angle (ITA)** to objectively classify/verify skin-tone category; use ITA-based stratification to **report per-stratum accuracy rather than a single pooled metric**.

**ITA formula:** `ITA = arctan((L* − 50) / b*) × 180/π` (degrees). Common bands: > 55° very light · 41–55° light · 28–41° intermediate · 10–28° tan · −30–10° brown · < −30° dark.

**Vitiligo:** depigmented patches have different reflectance/melanin → ROI weighting by local signal quality, or segment-and-exclude patches, or treat patch and normal skin as separate sub-ROIs.

## C3 — Multi-face tracking
**Definition:** continuously isolate and monitor a **designated target subject** while **rejecting signals from bystanders** in multi-person scenarios.

**Spec ("Multi-Person Frame Isolation")**
- Requirement: when > 1 face is present, **automatically identify and continuously track one designated target**.
- Purpose: family telehealth calls, group screening.
- **MATLAB:**
  - Detect all faces per frame with **`faceDetector`** (newer Computer Vision Toolbox API, replaces legacy `vision.CascadeObjectDetector`).
  - Persistent identity via **Kalman filter tracking (`vision.KalmanFilter`) + `assignDetectionsToTracks`** (multi-face association).
  - Track facial keypoints over time with **`vision.PointTracker`** (KLT).
  - Optional: subtle pixel-level motion via **`opticalFlowRAFT`**.
  - Alternatively, newer tracking workflows e.g. **`videoTracker`** (Sensor Fusion and Tracking Toolbox).

**Python equivalent:** MediaPipe/RetinaFace/YuNet detection + SORT/ByteTrack (Kalman + Hungarian) or face-embedding re-ID; target designation = first/central/largest face or user click.

## C4 — Low camera resolution
**Definition:** degrade **gracefully, not fail outright**, on sub-HD, compressed, or low-frame-rate video of budget devices.

**Spec**
- Resolution **≤ 640×480 (VGA)**, stress case **≤ 320×240 (QVGA)**
- Purpose: real consumer/remote-area camera limits
- Baseline for comparison: **1280×720 (HD)** as in Task 1
- **MATLAB:** downsample baseline HD video frame-by-frame to VGA/QVGA with `imresize` **bicubic**, then re-run the pipeline on the downsampled stream.

Organizer Q&A: **UBFC-rPPG at 640×480 is allowed** and "sits in the C4 low-resolution range — **say so in your report**."

## C5 — Low bandwidth / remote-area operation
**Definition:** pipeline must support an **on-device or low-bandwidth offline mode**, not assume continuous cloud connectivity.

**Spec**
- Bitrate **≤ 500 kbps**; frame rate **≤ 10 fps** (reduced from the ≥ 30 fps Task-1 baseline)
- Purpose: streaming/inference in low-connectivity remote areas
- Nyquist note: HR band ≈ **0.7–3 Hz (42–180 bpm)** → frame rate ≥ 2 × F_max ≈ **6 fps** absolute floor. **10 fps stress-tests near the theoretical limit.**
- **MATLAB:**
  - *Frame-rate decimation:* sub-sample to target fps with `VideoReader`/`VideoWriter` and a frame-skip interval.
  - *Bitrate-limited compression:* re-encode with `VideoWriter` **'MPEG-4'** profile and constrained `VideoCompressionQuality` / target bitrate to emulate compression artifacts.

**Python equivalent:** `ffmpeg -i in.mp4 -r 10 -b:v 500k -maxrate 500k -bufsize 1000k out.mp4`.
Note: compression smooths exactly the tiny colour changes rPPG needs — document the effect.

## C6 — Aging skin (60–70+)
**Definition:** wrinkles and reduced skin elasticity change light scattering; must **not degrade extraction disproportionately for older subjects**.

**Spec**
- Type: elderly-subject evaluation condition; ages **60–70+**
- Purpose: robustness to wrinkle-induced micro-shadowing and reduced elasticity, which alter reflectance independent of perfusion
- **Requirement:** evaluation set **must include subjects in this age bracket**; accuracy **reported separately** for this subgroup
- **MATLAB (supplementary synthetic stress-testing only):** localized micro-texture/shadow perturbation via `imfilter` with edge-emphasizing kernels on a baseline face video. **Real subject data (provided dataset) remains the primary evaluation source.**

## C7 — Partial occlusion / masked face
**Definition:** identify and, where feasible, compensate for partial facial coverage (e.g. surgical masks) **rather than failing silently**.

**Spec**
- Occlusion **≥ 40 % of the lower face** (surgical/cloth mask)
- Purpose: post-pandemic/clinical settings; system must **degrade gracefully by relying on exposed regions (periocular, forehead)**
- **MATLAB:** overlay a synthetic occlusion patch on the lower face using `insertShape` (filled rectangle/polygon aligned to facial landmarks), then **verify the pipeline correctly re-weights toward forehead/periocular ROI**.

**Implementation idea:** per-ROI signal-quality index (SNR in HR band) → weighted fusion; mask detection (skin-colour fraction / classifier) that explicitly flags "occluded" in output.

---

## Choosing constraints — recommendation
Cheapest to *simulate and evaluate* credibly: **C4** (resize), **C5** (ffmpeg), **C1** (gain + noise), **C7** (synthetic patch). **C3** is a pure CV/tracking problem largely decoupled from signal extraction. **C2** and **C6** need real labelled subjects (skin type / age) — feasible with the rPPG-biases dataset (India + Sierra Leone) for C2, or the organizer dataset. Since constraints may never be dropped later, pick ones we can keep supporting through SpO₂ and BP.

## ✅ Team decision (30 Nov 2026): **C1 + C4 + C5**
| Constraint | Why | How we simulate (on raw, unmasked videos) |
|---|---|---|
| **C1 Low light (≤ 50 lux)** | Explicitly named in the system requirements. The organizer's *Dim* recordings are **≈ 200 lux** (training session 0:17:38, [11](11_video_intro_notes.md)), so they are **not** C1 data, only dimmer real recordings | Linear-light gain to the ≤ 50 lux equivalent of each recording's light level, plus shot and read noise (docs/14 §3) |
| **C4 Low resolution (≤ VGA, QVGA stress)** | Pure downscaling, no special subjects; supports edge story | Resize to 640×480 and 320×240 |
| **C5 Low bandwidth (≤ 500 kbps, ≤ 10 fps)** | ffmpeg re-encode; ties into Raspberry Pi / remote deployment | H.264 at ≤ 500 kbps, frame rate ≤ 10 fps (≥ 6 fps Nyquist floor) |

Not chosen for Round 1: C2, C3, C6 and C7. C6 needs subjects aged 60+, and C7 conflicts with the "raw, unmasked" video rule. Any of them can be **added** in later rounds, but these three can **never be dropped**, so they must keep working for SpO₂ (R2) and BP (R3).
Note: C5's low frame rate hurts BP morphology and PTT in Round 3 — plan for it early.
