# 08 — Starter Code Analysis (`ML.py`, `App.py`)

The repo's code is the organizer's **"BioVision"** starter shown in the training "Starter Code Demo" slide. It is a **SpO₂** prototype (relevant to Round 2), *not* an HR pipeline. Labelled "Research prototype only. Not clinically validated."

## Files
| File | Role |
|---|---|
| `ML.py` | Offline feature extraction from a CSV of videos + SpO₂ labels, trains & selects regression models, saves `hybrid_model.pkl` etc. into `BioVision_Results/` |
| `App.py` | **Streamlit** app ("BioVision \| SpO2 Detection", served at `localhost:8501`): upload video (MP4/MOV/AVI/M4V, ≤ 200 MB) → visualizes every stage → predicts SpO₂ |
| `hybrid_model.pkl` | Trained model (1.4 KB — small, probably a linear model/pipeline) |
| `selfie_segmenter.tflite` | MediaPipe selfie segmentation model used by `cvzone.SelfiSegmentationModule` |

## Pipeline (ML.py docstring + code)
1. **Frame extraction** — only **7 frames** at t = 0, 5, 10, 15, 20, 25, 30 s (`FRAME_TIMES`), clamped to video length.
2. **Sharpening** — unsharp mask: `1.7·img − 0.7·GaussianBlur(σ=1.2)`.
3. **Face detection** — OpenCV Haar `haarcascade_frontalface_alt2.xml`, run on gray, CLAHE-gray and histogram-equalized gray; picks the **largest** face (`scaleFactor=1.1, minNeighbors=3, minSize=40×40`).
4. **Background removal** — cvzone SelfiSegmentation, `cutThreshold=0.8`; foreground mask = non-black pixels.
5. **Forehead ROI** — box x ∈ [0.20w, 0.80w], y ∈ [0.12h, 0.38h] of the face box; rejected if < 50 % foreground pixels.
6. **Features** (per frame, then aggregated per video):
   `RR_Red = std(R)/mean(R)`, `RR_Blue = std(B)/mean(B)` over valid ROI pixels.
7. **Models**: LinearRegression, Ridge(α=1), SVR(RBF, C=10, ε=0.5), RandomForest(300, depth 5), ExtraTrees(300, depth 5), GradientBoosting(100, lr 0.03, depth 2, huber) → **weighted VotingRegressor of the best three**.
8. **Evaluation**: cross-validation (GroupKFold by `subject_id` if ≥ 3 subjects, else KFold) + independent test set (GroupShuffleSplit); MAE, RMSE, R². Requires ≥ 10 usable videos and non-constant targets.

Training CSV columns: `video_name`, `tag` (SpO₂ target), optional `subject_id`.
App.py also computes image-quality metrics (sharpness, **PSNR**, synthetic-blur PSNR, blur removal) for display.

## Issues / limitations to be aware of
1. **Hard-coded macOS paths** (`/Users/arulselvir/...`) for the training CSV and Haar cascade — won't run here. The cascade XML is **not in the repo** (it ships with OpenCV: `cv2.data.haarcascades + 'haarcascade_frontalface_alt2.xml'`).
2. `App.py` looks for the model in **`BioVision_Results/hybrid_model.pkl`**, but the repo has it at the **root**.
3. **"AC" is spatial, not temporal.** Classical ratio-of-ratios SpO₂ uses the *pulsatile (temporal)* AC component over time divided by DC. Here `std` across ROI pixels in a single frame measures **skin texture/illumination non-uniformity**, not blood pulsation. Prediction quality is therefore highly dataset-specific — a clear improvement opportunity (and a good point for the report).
4. **7 sparse frames** → no temporal signal at all; cannot give HR. Requires videos ~30 s long.
5. Haar cascade: frontal-only, weak in low light, poor on darker skin/masked faces; picks the largest face (no identity tracking → C3 not handled).
6. Sharpening before feature computation alters pixel statistics (increases spatial std).
7. No sync with reference timestamps; one label per video.
8. Dependencies: `opencv-python`, `cvzone`, `mediapipe`, `scikit-learn`, `pandas`, `numpy`, `joblib`, `streamlit` (no `requirements.txt` in repo; demo screenshot shows one exists upstream and a Python 3.14 venv).

## What to watch for in a demo (training slide)
Face box locks on and stays put · ROI sits on forehead and cheeks · raw vs filtered green-channel trace · clear spectral peak in 0.7–3 Hz · estimated HR vs `reference_signal.csv` · `processed_output.csv` written.
→ These are effectively the organizers' expectations for our own demo video.

## Organizer's baseline HR pipeline (MATLAB, training slide) — six steps
Read video (`VideoReader`) → detect face (Cascade detector) → track ROI (CAMShift) → RGB trace (mean per frame) → band-pass (`designfilt` 0.7–3 Hz) → estimate HR (60 × spectral peak).
```matlab
v   = VideoReader('target_video.mp4');
det = vision.CascadeObjectDetector();
while hasFrame(v)
    f = readFrame(v);  bb = det(f);
    roi = imcrop(f, bb(1,:));
    rgb(end+1,:) = mean(reshape(double(roi),[],3));
end
bp = designfilt('bandpassiir','FilterOrder',4, ...
     'HalfPowerFrequency1',0.7,'HalfPowerFrequency2',3, ...
     'SampleRate',v.FrameRate);
s  = filtfilt(bp, detrend(rgb(:,2)));
[p,fr] = pwelch(s,[],[],[],v.FrameRate);
[~,k]  = max(p .* (fr>0.7 & fr<3));  HR = 60*fr(k)
```
Note: crashes if a frame has no detection (`bb` empty); uses the whole face box (incl. eyes, hair, background) as ROI; green-only. It's the floor to beat.
