# Round 1 preprocessing

Video in, a bounded window of raw per-ROI colour out, with an explicit way to
refuse at every stage.

```
VideoFileSource / LiveCameraSource  ->  Frame                 RGB uint8, container PTS
FaceLandmarker -> TargetTracker     ->  FaceTrack             track_id, 478 landmarks
RoiExtractor                        ->  RoiObservation        raw RGB mean + spatial std
ReferenceExtractor                  ->  ReferenceObservation  background, no pulse
RoiRingBuffer                       ->  SignalWindow          T x K ROIs x 3 channels
```

Nothing downstream of this exists yet: there is no pulse extraction and no HR
estimator on this branch.

## Setup

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -e ".[vision,dev]"
.venv/Scripts/python tools/fetch_models.py     # 3.8 MB, hash-checked
.venv/Scripts/python -m pytest                 # 88 tests
```

Model weights are not committed, so `fetch_models.py` is required or the seven
MediaPipe tests skip. Nothing downloads at run time: inference has to work
offline on the Pi.

## Seeing it work

```bash
python tools/render_roi.py <clip> outputs/check.mp4
python tools/render_roi.py <clip> outputs/full.mp4 --full-skin
python tools/render_roi.py <clip> outputs/raw.mp4 --no-skin-model
```

What is tinted is the set of pixels the statistics were computed from, after
erosion and after the skin model — not the requested polygon. That difference
is what unit tests cannot show, and it is how the problems below were found.
`outputs/` is gitignored, which is where participant video belongs.

## Decisions that came from the data

Each of these was measured on SRMC_N, not assumed.

**Timestamps come from container PTS, read after `read()`.** The FFMPEG backend
returns the *previous* frame's timestamp when queried before, duplicated at
frame 0. Reading it the wrong way round shifts every sample by one interval
with nothing visibly wrong. Separately, 48 clips run at ~20 fps while their
headers claim 30, so `frame_index / fps` would misreport the sampling rate
outright.

**The target is designated once and held by overlap.** The organizer baseline
re-decides "largest face" every frame, so with a bystander present the ROI can
move between people mid-recording with nothing detecting it. Prolonged loss
issues a new `track_id`, which forces the buffer to reset rather than splice
two people's samples into one window.

**Regions are landmark rings, not fractions of a bounding box.** A box fraction
slides off the forehead as soon as the head tilts.

**The forehead is the lower medial band.** Many subjects wear a vibhuti line
across the *upper* forehead. It is a translucent dusting, so its chromaticity
shifts too little for any per-pixel test to catch, and it covers enough of the
region to inflate the statistics it would be measured against. Taking the lower
band avoids it by construction.

**Skin selection is a model fitted once, then frozen.** Not a colour threshold:
Wang et al. (2017, V-A) use a learned OC-SVM, and record masks degrading "with
dark skin-tone" (VI-5) — the same bias that rules out the fixed YCrCb window in
the organizer baseline. The freezing matters as much as the learning. Measured
on the forehead over 400 frames, against what pixel count alone predicts:

| variant | px | G jitter | predicted | excess |
|---|---|---|---|---|
| no model | 3908 | 0.2981% | 0.2981% | 0.0% |
| per-frame colour gate | 3325 | 0.3954% | 0.3233% | **+22.3%** |
| frozen model | 3301 | 0.2915% | 0.3244% | **-10.1%** |

A gate that re-decides every frame makes the measured pixel set vary over time,
and cardiac modulation is under 1% of the mean. The frozen model comes in
*below* prediction: it removes pixels that were noisy, not merely pixels. A
Mahalanobis ellipsoid replaces the OC-SVM because it matched it on the same
clip and needs only numpy, which matters for the Pi.

**The model uses chromaticity only, not brightness.** Measured over six clips
spanning bright, medium and dim:

| features | coverage | lit/shadow gap | jitter | forehead rejection |
|---|---|---|---|---|
| chroma + brightness | 83.5% | 9.3% | 0.2471% | 7.5% |
| chroma only | **90.0%** | **6.7%** | 0.2941% | 6.8% |

Brightness rejects dark pixels, and on an unevenly lit face those are shadowed
*skin*: on one clip it discarded a third of the face, and on another it left a
14% gap between the lit and shadowed halves. Mark rejection was unchanged
either way, so brightness was buying bias rather than discrimination.

Membership answers "is this skin"; it is not the place to ask "is this good
signal". Dark regions are noisier - chroma-only keeps more pixels yet measures
19% more jitter, because the pixels it admits are poorer - but they are still
skin, and down-weighting them belongs downstream where no data is discarded.

The cost is that dark neutral hair is no longer rejected by colour: chromaticity
divides by the pixel's own sum, so at low intensity the estimate is too noisy to
separate hair from skin. Hair is excluded geometrically instead, by the face
oval and the erosion inset. `use_brightness=True` restores the old behaviour
where hair intrusion matters more than shadowed skin.

**Region size is the largest lever.** Noise averages down as the square root of
the pixel count:

| region | px | G jitter | G std |
|---|---|---|---|
| forehead | 3301 | 0.2915% | 2.289 |
| left_cheek | 2919 | 0.2171% | 1.641 |
| right_cheek | 3456 | 0.2779% | 3.501 |
| three patches pooled | 9676 | 0.2212% | 1.889 |
| **full_skin** | **57274** | **0.1315%** | **0.650** |

`RoiId.FULL_SKIN` is outside `ROI_ORDER`, so it is opt-in and K is unchanged
for existing callers.

## Background references

A facial trace mixes the pulse, the subject moving, and the scene's lighting
drifting. The third dominates here, and no single ROI can separate it because
every facial pixel carries all three. `ReferenceExtractor` samples two patches
either side of the face: by construction they carry everything except the
pulse. A patch is rejected if it leaves the frame or touches **any** detected
face, the target's or a bystander's, and the whole-frame mean is the fallback
when both are rejected.

Measuring the regression this enables, on band power (0-0.5 Hz is drift,
0.7-3 Hz is where a pulse would be):

| clip | r(roi,bg) | drift: none / raw / low-passed | pulse band: none / raw / low-passed |
|---|---|---|---|
| S_N34 | 0.629 | 0.287 / 0.185 / **0.166** | 0.0577 / 0.0891 / **0.0563** |
| S_N21 | 0.756 | 0.197 / 0.240 / 0.251 | 0.0827 / 0.1163 / **0.0832** |
| S_N44 Dim | 0.756 | 1.228 / 0.154 / **0.134** | 0.3335 / 0.4460 / **0.3374** |
| S_AB45 | -0.010 | 0.100 / 0.099 / 0.099 | 0.0617 / 0.0620 / **0.0618** |

Two things the signal stage should not have to rediscover:

**Low-pass the reference before subtracting.** Subtracting the raw background
injects its broadband shot noise into the pulse band, raising power there by
35-55% on every clip. Removing only the slow part takes out *more* drift and
leaves the pulse band intact.

**Gate on correlation.** Where background and face shared illumination drift
fell by up to 87%, on the Dim clip most of all. Where they did not the
regression was correctly inert. On S_N21 drift *rose* despite a high overall
correlation, so this needs a gate in front of it rather than blind subtraction.

The regression itself is not in this module: window length and filter design
belong to the signal stage.

## What is not established

- **Landmark accuracy under rotation.** 31 clips are portrait. If OpenCV
  ignores the container's rotation flag the face arrives sideways, and that is
  untested.
- **The Dim condition.** Never run. The team measured those clips as roughly 3x
  noisier from phone auto-ISO.
- **Any Raspberry Pi number.** The whole chain runs at p50 15.4 ms per frame on
  a laptop CPU, 13.1 ms of it landmarks. The Pi will be several times slower
  and has not been measured.
- **Whether any of this improves HR.** Every number here is signal quality in
  isolation. The team's own result is that plain rPPG on this dataset is close
  to, or worse than, predicting the mean HR, and nothing on this branch tests
  against a reference.

## Changes against `main`

- `contracts.py`: one enum member, `RoiId.FULL_SKIN`, kept out of `ROI_ORDER`
- `pyproject.toml`: `mediapipe>=1.0`, a record of tested versions, and ruff
  exclusions for the vendored `App.py` / `ML.py`
