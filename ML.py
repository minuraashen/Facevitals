
"""
============================================================
BioVision - Hybrid Machine Learning for SpO2 Estimation
============================================================

Image processing:
1. Video frame extraction
2. Image sharpening
3. ALT2 Haar face detection
4. cvzone Selfie Segmentation
5. Forehead ROI extraction
6. Red and Blue feature extraction

Features:
    RR_Red  = spatial_std(Red) / spatial_mean(Red)
    RR_Blue = spatial_std(Blue) / spatial_mean(Blue)

Machine Learning:
1. Linear Regression
2. Ridge Regression
3. Support Vector Regression
4. Random Forest
5. Extra Trees
6. Gradient Boosting
7. Weighted Voting Ensemble of the best three models

Evaluation:
- Cross-validation
- Independent test set
- MAE
- RMSE
- R2

Research prototype only. Not clinically validated.
"""

import os
import json
import warnings

import cv2
import joblib
import numpy as np
import pandas as pd

from cvzone.SelfiSegmentationModule import SelfiSegmentation

from sklearn.base import clone

from sklearn.model_selection import (
    train_test_split,
    GroupShuffleSplit,
    GroupKFold,
    KFold,
    cross_val_score
)

from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import (
    LinearRegression,
    Ridge
)

from sklearn.svm import SVR

from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    VotingRegressor
)

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)


# ============================================================
# 1. SETTINGS
# ============================================================

CSV_FILE = (
    "/Users/arulselvir/Desktop/NonContactVitalParams/"
    "NewDataFrameForTraining.csv"
)

VIDEO_COLUMN = "video_name"
TARGET_COLUMN = "tag"
SUBJECT_COLUMN = "subject_id"

FRAME_TIMES = [0, 5, 10, 15, 20, 25, 30]

SEGMENTATION_THRESHOLD = 0.8

OUTPUT_FOLDER = "BioVision_Results"

os.makedirs(OUTPUT_FOLDER, exist_ok=True)

FEATURE_COLUMNS = [
    "RR_Red",
    "RR_Blue"
]

CASCADE_PATH = (
    "/Users/arulselvir/Documents/temp/"
    "haarcascade_frontalface_alt2.xml"
)


# ============================================================
# 2. LOAD FACE DETECTOR
# ============================================================

if not os.path.isfile(CASCADE_PATH):
    raise FileNotFoundError(
        f"Face cascade XML not found: {CASCADE_PATH}"
    )

face_detector = cv2.CascadeClassifier(CASCADE_PATH)

if face_detector.empty():
    raise RuntimeError(
        "Failed to load ALT2 Haar Cascade."
    )

print("ALT2 Face detector loaded successfully.")


# ============================================================
# 3. LOAD CVZONE SEGMENTATION
# ============================================================

try:

    segmentor = SelfiSegmentation()

    print("cvzone Selfie Segmentation loaded successfully.")

except Exception as error:

    raise RuntimeError(
        "Selfie Segmentation loading failed. "
        "Check cvzone, MediaPipe and SSL certificates. "
        f"Details: {error}"
    )


# ============================================================
# 4. IMAGE SHARPENING
# ============================================================

def sharpen_frame(image):

    blurred = cv2.GaussianBlur(
        image,
        (0, 0),
        sigmaX=1.2
    )

    sharpened = cv2.addWeighted(
        image,
        1.7,
        blurred,
        -0.7,
        0
    )

    return sharpened


# ============================================================
# 5. FACE DETECTION
# ============================================================

def detect_face(frame):

    if frame is None or frame.size == 0:
        return None

    gray = cv2.cvtColor(
        frame,
        cv2.COLOR_BGR2GRAY
    )

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8, 8)
    )

    enhanced = clahe.apply(gray)

    detection_images = [
        gray,
        enhanced,
        cv2.equalizeHist(gray)
    ]

    all_faces = []

    for detection_image in detection_images:

        faces = face_detector.detectMultiScale(
            detection_image,
            scaleFactor=1.1,
            minNeighbors=3,
            minSize=(40, 40),
            flags=cv2.CASCADE_SCALE_IMAGE
        )

        if len(faces) > 0:
            all_faces.extend(faces.tolist())

    if len(all_faces) == 0:
        return None

    largest_face = max(
        all_faces,
        key=lambda f: f[2] * f[3]
    )

    x, y, w, h = map(int, largest_face)

    return x, y, w, h


# ============================================================
# 6. BACKGROUND REMOVAL
# ============================================================

def remove_background(image):

    if image is None or image.size == 0:
        return None, None

    segmented_image = segmentor.removeBG(
        image,
        (0, 0, 0),
        cutThreshold=SEGMENTATION_THRESHOLD
    )

    foreground_mask = (
        np.any(segmented_image != 0, axis=2)
    ).astype(np.uint8) * 255

    return segmented_image, foreground_mask


# ============================================================
# 7. FOREHEAD ROI EXTRACTION
# ============================================================

def extract_forehead_roi(
    frame,
    face,
    foreground_mask
):

    if frame is None or face is None:
        return None, None

    x, y, w, h = face

    image_h, image_w = frame.shape[:2]

    # Forehead coordinates
    x1 = max(0, int(x + 0.20 * w))
    x2 = min(image_w, int(x + 0.80 * w))

    y1 = max(0, int(y + 0.12 * h))
    y2 = min(image_h, int(y + 0.38 * h))

    if x2 <= x1 or y2 <= y1:
        return None, None

    roi = frame[y1:y2, x1:x2]

    roi_mask = foreground_mask[y1:y2, x1:x2]

    if roi.size == 0 or roi_mask.size == 0:
        return None, None

    valid_pixels = roi_mask > 0

    foreground_percentage = np.mean(valid_pixels)

    if foreground_percentage < 0.50:
        return None, None

    return roi, valid_pixels


# ============================================================
# 8. FEATURE EXTRACTION
# ============================================================

def calculate_features(roi, valid_pixels):

    if roi is None or valid_pixels is None:
        return None

    if roi.size == 0 or not np.any(valid_pixels):
        return None

    # OpenCV channel order: BGR

    blue_channel = roi[:, :, 0].astype(np.float64)

    red_channel = roi[:, :, 2].astype(np.float64)

    # Exclude background pixels

    red_values = red_channel[valid_pixels]

    blue_values = blue_channel[valid_pixels]

    # Spatial DC

    red_dc = np.mean(red_values)

    blue_dc = np.mean(blue_values)

    # Spatial AC

    red_ac = np.std(red_values)

    blue_ac = np.std(blue_values)

    if red_dc <= 1e-8 or blue_dc <= 1e-8:
        return None

    rr_red = red_ac / red_dc

    rr_blue = blue_ac / blue_dc

    if not np.isfinite(rr_red):
        return None

    if not np.isfinite(rr_blue):
        return None

    return float(rr_red), float(rr_blue)


# ============================================================
# 9. EXTRACT FEATURES FROM VIDEO
# ============================================================

def extract_video_features(video_path):

    cap = cv2.VideoCapture(video_path)

    if not cap.isOpened():

        print(f"Cannot open video: {video_path}")

        return None

    fps = cap.get(cv2.CAP_PROP_FPS)

    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0 or total_frames <= 0:

        print("Invalid video information.")

        cap.release()

        return None

    duration = total_frames / fps

    frame_features = []

    print(
        f"\nProcessing video: "
        f"{os.path.basename(video_path)}"
    )

    for requested_time in FRAME_TIMES:

        actual_time = min(
            requested_time,
            max(0, duration - 1 / fps)
        )

        frame_number = int(
            round(actual_time * fps)
        )

        frame_number = min(
            frame_number,
            total_frames - 1
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number
        )

        success, frame = cap.read()

        if not success:
            print(
                f"Could not read frame at {requested_time}s"
            )
            continue

        # Step 1: Sharpen image

        sharpened = sharpen_frame(frame)

        # Step 2: Detect face on sharpened original

        face = detect_face(sharpened)

        if face is None:

            print(
                f"No face detected at {requested_time}s"
            )

            continue

        # Step 3: Remove background

        segmented_image, foreground_mask = (
            remove_background(sharpened)
        )

        if segmented_image is None:

            print(
                f"Background removal failed at {requested_time}s"
            )

            continue

        # Step 4: Extract forehead ROI

        roi, valid_pixels = extract_forehead_roi(
            segmented_image,
            face,
            foreground_mask
        )

        if roi is None:

            print(
                f"Forehead ROI failed at {requested_time}s"
            )

            continue

        # Step 5: Calculate features

        features = calculate_features(
            roi,
            valid_pixels
        )

        if features is None:

            print(
                f"Feature extraction failed at {requested_time}s"
            )

            continue

        rr_red, rr_blue = features

        frame_features.append([
            rr_red,
            rr_blue
        ])

        print(
            f"Frame {requested_time}s | "
            f"RR Red = {rr_red:.6f} | "
            f"RR Blue = {rr_blue:.6f}"
        )

    cap.release()

    if len(frame_features) == 0:

        print("No usable frames found.")

        return None

    frame_features = np.asarray(
        frame_features,
        dtype=np.float64
    )

    # Average valid frame features

    average_rr_red = np.mean(
        frame_features[:, 0]
    )

    average_rr_blue = np.mean(
        frame_features[:, 1]
    )

    print(
        f"Usable frames: "
        f"{len(frame_features)} / {len(FRAME_TIMES)}"
    )

    return (
        float(average_rr_red),
        float(average_rr_blue)
    )


# ============================================================
# 10. CREATE TRAINING DATASET
# ============================================================

def create_dataset():

    if not os.path.isfile(CSV_FILE):

        raise FileNotFoundError(
            f"Training CSV not found: {CSV_FILE}"
        )

    data = pd.read_csv(CSV_FILE)

    required_columns = [
        VIDEO_COLUMN,
        TARGET_COLUMN
    ]

    for column in required_columns:

        if column not in data.columns:

            raise ValueError(
                f"Missing CSV column: {column}"
            )

    results = []

    for index, row in data.iterrows():

        video_path = str(
            row[VIDEO_COLUMN]
        ).strip()

        spo2 = pd.to_numeric(
            row[TARGET_COLUMN],
            errors="coerce"
        )

        if pd.isna(spo2):

            print(
                f"Skipping row {index}: invalid SpO2"
            )

            continue

        if not 0 <= float(spo2) <= 100:

            print(
                f"Skipping row {index}: "
                "SpO2 outside valid numeric range"
            )

            continue

        if not os.path.isfile(video_path):

            print(
                f"Video not found: {video_path}"
            )

            continue

        features = extract_video_features(
            video_path
        )

        if features is None:
            continue

        rr_red, rr_blue = features

        result = {

            "video_name": video_path,

            "RR_Red": rr_red,

            "RR_Blue": rr_blue,

            "tag": float(spo2)
        }

        if SUBJECT_COLUMN in data.columns:

            result[SUBJECT_COLUMN] = row[
                SUBJECT_COLUMN
            ]

        results.append(result)

    if len(results) == 0:

        raise ValueError(
            "No usable videos were processed."
        )

    feature_data = pd.DataFrame(results)

    feature_data = feature_data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    feature_data = feature_data.dropna(
        subset=FEATURE_COLUMNS + ["tag"]
    ).reset_index(drop=True)

    if feature_data.empty:

        raise ValueError(
            "No valid feature rows remain."
        )

    output_path = os.path.join(
        OUTPUT_FOLDER,
        "extracted_features.csv"
    )

    feature_data.to_csv(
        output_path,
        index=False
    )

    print("\nFeature extraction completed.")

    print(
        "Videos processed:",
        len(feature_data)
    )

    print(
        "Saved features:",
        output_path
    )

    return feature_data


# ============================================================
# 11. DEFINE ML MODELS
# ============================================================

def get_candidate_models():

    models = {

        "Linear_Regression": Pipeline([

            ("scaler", StandardScaler()),

            ("model", LinearRegression())

        ]),

        "Ridge": Pipeline([

            ("scaler", StandardScaler()),

            ("model", Ridge(alpha=1.0))

        ]),

        "SVR": Pipeline([

            ("scaler", StandardScaler()),

            ("model", SVR(
                kernel="rbf",
                C=10,
                epsilon=0.5
            ))

        ]),

        "Random_Forest": RandomForestRegressor(

            n_estimators=300,

            max_depth=5,

            min_samples_leaf=2,

            random_state=42,

            n_jobs=-1

        ),

        "Extra_Trees": ExtraTreesRegressor(

            n_estimators=300,

            max_depth=5,

            min_samples_leaf=2,

            random_state=42,

            n_jobs=-1

        ),

        "Gradient_Boosting": GradientBoostingRegressor(

            n_estimators=100,

            learning_rate=0.03,

            max_depth=2,

            loss="huber",

            random_state=42

        )

    }

    return models


# ============================================================
# 12. HYBRID MACHINE LEARNING TRAINING
# ============================================================

def train_model(data):

    data = data.copy()

    data = data.replace(
        [np.inf, -np.inf],
        np.nan
    )

    data = data.dropna(
        subset=FEATURE_COLUMNS + ["tag"]
    ).reset_index(drop=True)

    X = data[FEATURE_COLUMNS].astype(float)

    y = data["tag"].astype(float)

    if len(data) < 10:

        raise ValueError(
            "At least 10 usable videos are required "
            "for this training and evaluation workflow. "
            "More independent participants are strongly recommended."
        )

    if y.nunique() < 2:

        raise ValueError(
            "All SpO2 targets are identical. "
            "Different reference values are required."
        )

    indices = np.arange(len(data))

    use_group_split = (

        SUBJECT_COLUMN in data.columns

        and data[SUBJECT_COLUMN].notna().all()

        and data[SUBJECT_COLUMN].nunique() >= 3

    )

    # --------------------------------------------------------
    # A. TRAIN / TEST SPLIT
    # --------------------------------------------------------

    if use_group_split:

        groups = data[
            SUBJECT_COLUMN
        ].astype(str)

        splitter = GroupShuffleSplit(

            n_splits=1,

            test_size=0.20,

            random_state=42

        )

        train_indices, test_indices = next(
            splitter.split(
                X,
                y,
                groups=groups
            )
        )

        groups_train = groups.iloc[
            train_indices
        ].reset_index(drop=True)

        print(
            "\nUsing participant-level train/test split."
        )

    else:

        warnings.warn(
            "Participant-level splitting is unavailable. "
            "Using video-level splitting. If a participant "
            "has multiple videos, data leakage may occur."
        )

        train_indices, test_indices = train_test_split(

            indices,

            test_size=0.20,

            random_state=42

        )

        groups_train = None

        print(
            "\nUsing video-level train/test split."
        )

    X_train = X.iloc[
        train_indices
    ].reset_index(drop=True)

    X_test = X.iloc[
        test_indices
    ].reset_index(drop=True)

    y_train = y.iloc[
        train_indices
    ].reset_index(drop=True)

    y_test = y.iloc[
        test_indices
    ].reset_index(drop=True)

    if y_train.nunique() < 2:

        raise ValueError(
            "Training partition contains only one SpO2 target."
        )

    # --------------------------------------------------------
    # B. CROSS-VALIDATION
    # --------------------------------------------------------

    if groups_train is not None:

        n_splits = min(
            5,
            groups_train.nunique()
        )

        cv = GroupKFold(
            n_splits=n_splits
        )

        cv_groups = groups_train

    else:

        n_splits = min(
            5,
            len(X_train)
        )

        cv = KFold(
            n_splits=n_splits,
            shuffle=True,
            random_state=42
        )

        cv_groups = None

    print(
        f"\nCross-validation folds: {n_splits}"
    )

    # --------------------------------------------------------
    # C. COMPARE MODELS
    # --------------------------------------------------------

    candidate_models = get_candidate_models()

    model_results = []

    print(
        "\n========== MODEL COMPARISON =========="
    )

    for name, estimator in candidate_models.items():

        scores = cross_val_score(

            estimator,

            X_train,

            y_train,

            cv=cv,

            groups=cv_groups,

            scoring="neg_mean_absolute_error",

            n_jobs=1,

            error_score="raise"

        )

        cv_mae = float(
            -np.mean(scores)
        )

        model_results.append({

            "name": name,

            "estimator": estimator,

            "cv_mae": cv_mae

        })

        print(
            f"{name:20s} "
            f"CV MAE = {cv_mae:.4f}"
        )

    # --------------------------------------------------------
    # D. SELECT TOP THREE MODELS
    # --------------------------------------------------------

    model_results.sort(
        key=lambda item: item["cv_mae"]
    )

    selected_models = model_results[:3]

    print(
        "\n========== SELECTED MODELS =========="
    )

    estimators = []

    raw_weights = []

    for result in selected_models:

        name = result["name"]

        cv_mae = result["cv_mae"]

        print(
            f"{name}: {cv_mae:.4f}"
        )

        estimators.append((

            name,

            clone(result["estimator"])

        ))

        raw_weights.append(
            1.0 / max(cv_mae, 0.01)
        )

    # Normalize weights

    weights = np.asarray(
        raw_weights,
        dtype=float
    )

    weights = weights / np.sum(weights)

    # --------------------------------------------------------
    # E. BUILD HYBRID MODEL
    # --------------------------------------------------------

    hybrid_model = VotingRegressor(

        estimators=estimators,

        weights=weights.tolist()

    )

    hybrid_model.fit(
        X_train,
        y_train
    )

    # --------------------------------------------------------
    # F. INDEPENDENT TEST EVALUATION
    # --------------------------------------------------------

    predictions = hybrid_model.predict(
        X_test
    )

    mae = mean_absolute_error(
        y_test,
        predictions
    )

    rmse = np.sqrt(
        mean_squared_error(
            y_test,
            predictions
        )
    )

    print(
        "\n========== HYBRID MODEL RESULTS =========="
    )

    print(
        "Training videos:",
        len(X_train)
    )

    print(
        "Testing videos:",
        len(X_test)
    )

    print(
        f"MAE: {mae:.4f}"
    )

    print(
        f"RMSE: {rmse:.4f}"
    )

    if len(y_test) >= 2 and y_test.nunique() >= 2:

        r2 = r2_score(
            y_test,
            predictions
        )

        print(
            f"R2 Score: {r2:.4f}"
        )

    else:

        r2 = None

        print(
            "R2 Score: Not available."
        )

    # --------------------------------------------------------
    # G. INDIVIDUAL MODEL TEST COMPARISON
    # --------------------------------------------------------

    individual_metrics = {}

    print(
        "\n========== INDIVIDUAL TEST RESULTS =========="
    )

    for result in model_results:

        estimator = clone(
            result["estimator"]
        )

        estimator.fit(
            X_train,
            y_train
        )

        individual_predictions = estimator.predict(
            X_test
        )

        individual_mae = mean_absolute_error(
            y_test,
            individual_predictions
        )

        individual_rmse = np.sqrt(
            mean_squared_error(
                y_test,
                individual_predictions
            )
        )

        individual_metrics[result["name"]] = {

            "MAE": float(individual_mae),

            "RMSE": float(individual_rmse)

        }

        print(
            f"{result['name']:20s} "
            f"MAE={individual_mae:.4f} "
            f"RMSE={individual_rmse:.4f}"
        )

    # --------------------------------------------------------
    # H. SAVE PREDICTIONS
    # --------------------------------------------------------

    prediction_data = pd.DataFrame({

        "Actual_SpO2": y_test.to_numpy(),

        "Predicted_SpO2": predictions,

        "Absolute_Error": np.abs(
            y_test.to_numpy() - predictions
        )

    })

    if "video_name" in data.columns:

        prediction_data.insert(
            0,
            "video_name",
            data.iloc[
                test_indices
            ]["video_name"].to_numpy()
        )

    if SUBJECT_COLUMN in data.columns:

        prediction_data[SUBJECT_COLUMN] = data.iloc[
            test_indices
        ][SUBJECT_COLUMN].to_numpy()

    prediction_path = os.path.join(
        OUTPUT_FOLDER,
        "hybrid_predictions.csv"
    )

    prediction_data.to_csv(
        prediction_path,
        index=False
    )

    # --------------------------------------------------------
    # I. SAVE HYBRID MODEL
    # --------------------------------------------------------

    hybrid_model_path = os.path.join(
        OUTPUT_FOLDER,
        "hybrid_spo2_model.pkl"
    )

    joblib.dump(
        hybrid_model,
        hybrid_model_path
    )

    # Compatibility with existing Streamlit app
    legacy_model_path = os.path.join(
        OUTPUT_FOLDER,
        "linear_regression_model.pkl"
    )

    joblib.dump(
        hybrid_model,
        legacy_model_path
    )

    # --------------------------------------------------------
    # J. SAVE METRICS
    # --------------------------------------------------------

    metrics = {

        "model_type": "Weighted Voting Regressor",

        "features": FEATURE_COLUMNS,

        "training_videos": int(len(X_train)),

        "testing_videos": int(len(X_test)),

        "split_type": (
            "participant-level"
            if use_group_split
            else "video-level"
        ),

        "selected_models": [

            {

                "name": result["name"],

                "cross_validation_MAE": float(
                    result["cv_mae"]
                ),

                "weight": float(weight)

            }

            for result, weight in zip(
                selected_models,
                weights
            )

        ],

        "hybrid_test_MAE": float(mae),

        "hybrid_test_RMSE": float(rmse),

        "hybrid_test_R2": (
            float(r2)
            if r2 is not None
            else None
        ),

        "individual_test_metrics": individual_metrics,

        "note": (
            "Research prototype only. "
            "Not clinically validated."
        )

    }

    metrics_path = os.path.join(
        OUTPUT_FOLDER,
        "hybrid_model_metrics.json"
    )

    with open(
        metrics_path,
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(
            metrics,
            file,
            indent=4
        )

    print(
        "\n========== SAVED FILES =========="
    )

    print(
        "Hybrid model:",
        hybrid_model_path
    )

    print(
        "Compatibility model:",
        legacy_model_path
    )

    print(
        "Predictions:",
        prediction_path
    )

    print(
        "Metrics:",
        metrics_path
    )

    return hybrid_model


# ============================================================
# 13. MAIN PROGRAM
# ============================================================

if __name__ == "__main__":

    print("=" * 55)

    print(
        "       BioVision - Hybrid SpO2 Machine Learning"
    )

    print("=" * 55)

    feature_data = create_dataset()

    print(
        "\nExtracted feature dataset:"
    )

    print(
        feature_data.head()
    )

    print(
        "\nSpO2 target distribution:"
    )

    print(
        feature_data["tag"].describe()
    )

    trained_model = train_model(
        feature_data
    )

    print(
        "\nBioVision hybrid ML training completed."
    )
