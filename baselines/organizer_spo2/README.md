# Organizer SpO₂ starter code (baseline B0)

Supplied with the competition starter material. These files are kept **unchanged** for reference and are **not** part of the FaceVitals runtime. They implement the method of Arulselvi et al., DELCON 2023 (`docs/references/A-Study-on-Impacts-...pdf`; same ethics reference IEC/23/FEB/177/08).

| File | Content |
|---|---|
| `ML.py` | Training: Haar ALT2 face detection → cvzone/MediaPipe selfie segmentation → forehead box (x 0.20–0.80 w, y 0.12–0.38 h) → per-frame spatial `std/mean` of R and B (`RR_Red`, `RR_Blue`) on 7 frames at 0, 5, …, 30 s → 6 regressors → weighted `VotingRegressor` of the top 3 |
| `App.py` | Streamlit demo. Different ROI (x 0.25–0.75 w, y 0.13–0.29 h) plus a fixed YCrCb skin threshold (Cr 133–180, Cb 77–135) not used in `ML.py` (train/serve mismatch). Expects models in `BioVision_Results/` |
| `hybrid_model.pkl` | joblib pickle: `StandardScaler + LinearRegression`, 2 features, 111 samples, sklearn 1.9.1. Not what `ML.py` produces. Parameters extracted to `hybrid_model_params.json` |
| `selfie_segmenter.tflite` | MediaPipe selfie segmentation (256×256, person vs background). Not referenced by either script |

Both scripts hard-code absolute paths from the author's machine and need `cvzone`, `mediapipe`, `streamlit`, `scikit-learn`, `joblib`, `pandas`, `opencv-python`.

## How we use it

- **Round 2 comparator only.** Reproduce B0 from our shared ROI buffers (the ROI observation record stores per-ROI spatial std for this purpose) and report it beside our method and a training-mean predictor.
- **Never unpickle in the runtime.** Unpickling executes code. Use `hybrid_model_params.json` (six numbers) if B0 predictions are needed.

## Technical observations (for our report; phrase respectfully)

1. The "AC/DC" features are spatial statistics within one frame (texture/shading), not the temporal cardiac-synchronous pulsatile component used in pulse oximetry ratio-of-ratios. With 7 frames at 0.2 fps no pulse can be resolved (the official document itself requires ≥6 fps for HR).
2. Image sharpening before feature extraction changes spatial std directly.
3. The model intercept equals the training mean (97.71 %), and the coefficients move predictions by only about 1.5 and 0.8 percentage points per feature SD. It therefore behaves close to a constant predictor on a narrow healthy SpO₂ range; compare against a training-mean baseline.
4. Fixed YCrCb skin thresholds are lighting- and skin-tone-dependent; they conflict with C1/C2 and are not used in our ROI pipeline.
