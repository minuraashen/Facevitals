
import os
import tempfile

import cv2
import joblib
import numpy as np
import pandas as pd
import streamlit as st

from cvzone.SelfiSegmentationModule import SelfiSegmentation


# ============================================================
# 1. CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="BioVision | SpO2 Detection",
    page_icon="🩺",
    layout="wide"
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

MODEL_DIR = os.path.join(BASE_DIR, "BioVision_Results")
MODEL_CANDIDATES = [
    os.path.join(MODEL_DIR, "hybrid_model.pkl"),
    os.path.join(MODEL_DIR, "hybrid_spo2_model.pkl"),
    os.path.join(MODEL_DIR, "linear_regression_model.pkl"),
]

CASCADE_PATH = (
    "/Users/arulselvir/Desktop/NonContactVitalParams/"
    "haarcascade_frontalface_alt2.xml"
)

FRAME_TIMES = [0, 5, 10, 15, 20, 25, 30]

SEGMENTATION_THRESHOLD = 0.8


# ============================================================
# 2. PAGE DESIGN
# ============================================================

st.markdown("""
<style>

.stApp {
    background-color: #F3F6FA;
}

.block-container {
    padding-top: 1.5rem;
    padding-bottom: 2rem;
}

.main-title {
    background-color: #172B4D;
    padding: 25px;
    border-radius: 12px;
    color: white;
    margin-bottom: 20px;
}

.main-title h1 {
    color: white;
    font-size: 32px;
    margin-bottom: 5px;
}

.main-title p {
    color: #DCE6F5;
    margin-bottom: 0;
}

.stage-card {
    background-color: white;
    padding: 18px;
    border-radius: 12px;
    border: 1px solid #E0E6EF;
    margin-bottom: 15px;
}

.stage-heading {
    color: #172B4D;
    font-size: 21px;
    font-weight: 700;
}

.result-card {
    background-color: white;
    padding: 30px;
    border-radius: 14px;
    border: 1px solid #DCE3ED;
    text-align: center;
}

.footer {
    text-align: center;
    color: #778399;
    padding: 20px;
}

</style>
""", unsafe_allow_html=True)


st.markdown("""
<div class="main-title">
    <h1>BioVision</h1>
    <p>Non-Contact SpO2 Estimation Using Facial Video and Machine Learning</p>
</div>
""", unsafe_allow_html=True)

st.write(
    "Upload a facial video to visualize every stage of "
    "the BioVision image-processing and machine-learning pipeline."
)


# ============================================================
# 3. LOAD TRAINED MODEL
# ============================================================

@st.cache_resource
def load_model():

    # Support the model filenames used by the training scripts.
    for model_path in MODEL_CANDIDATES:
        if os.path.isfile(model_path):
            st.sidebar.success(
                f"Loaded model: {os.path.basename(model_path)}"
            )
            return joblib.load(model_path)

    expected = "\n".join(MODEL_CANDIDATES)
    raise FileNotFoundError(
        "No trained model was found. Checked these locations:\n" + expected
    )


try:
    model = load_model()

except Exception as error:
    st.error(f"Model loading error: {error}")
    st.stop()


# ============================================================
# 4. LOAD ALT2 HAAR CASCADE
# ============================================================

@st.cache_resource
def load_face_detector():

    if not os.path.isfile(CASCADE_PATH):
        raise FileNotFoundError(
            f"Cascade XML not found: {CASCADE_PATH}"
        )

    cascade = cv2.CascadeClassifier(
        CASCADE_PATH
    )

    if cascade.empty():
        raise RuntimeError(
            "Failed to load ALT2 Haar Cascade."
        )

    return cascade


try:
    face_detector = load_face_detector()

except Exception as error:
    st.error(f"Face detector error: {error}")
    st.stop()


# ============================================================
# 5. LOAD CVZONE SELFIE SEGMENTATION
# ============================================================

@st.cache_resource
def load_segmentor():

    return SelfiSegmentation()


try:
    segmentor = load_segmentor()

except Exception as error:
    st.error(
        f"Selfie Segmentation loading error: {error}"
    )
    st.stop()


# ============================================================
# 6. FACE DETECTION – ALT2 HAAR CASCADE
# ============================================================

def detect_face(image):

    if image is None or image.size == 0:
        return None

    gray = cv2.cvtColor(
        image,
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
            all_faces.extend(
                faces.tolist()
            )

    if len(all_faces) == 0:
        return None

    largest_face = max(
        all_faces,
        key=lambda f: f[2] * f[3]
    )

    x, y, w, h = map(
        int,
        largest_face
    )

    return (x, y, w, h)


# ============================================================
# 7. IMAGE QUALITY METRICS
# ============================================================

def calculate_sharpness(image):

    gray = cv2.cvtColor(
        image,
        cv2.COLOR_BGR2GRAY
    )

    return float(
        cv2.Laplacian(
            gray,
            cv2.CV_64F
        ).var()
    )


def calculate_psnr(reference, comparison):

    reference = reference.astype(
        np.float64
    )

    comparison = comparison.astype(
        np.float64
    )

    mse = np.mean(
        (reference - comparison) ** 2
    )

    if mse == 0:
        return float("inf")

    return float(
        10 * np.log10(
            (255.0 ** 2) / mse
        )
    )


# ============================================================
# 8. BLUR REDUCTION
# ============================================================

def remove_blur(image):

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


def synthetic_blur_psnr(original):

    artificial_blur = cv2.GaussianBlur(
        original,
        (9, 9),
        sigmaX=2.0
    )

    restored = remove_blur(
        artificial_blur
    )

    psnr_before = calculate_psnr(
        original,
        artificial_blur
    )

    psnr_after = calculate_psnr(
        original,
        restored
    )

    return psnr_before, psnr_after


# ============================================================
# 9. BACKGROUND REMOVAL – CVZONE SELFIE SEGMENTATION
# ============================================================

def remove_background(image, face):

    if image is None or image.size == 0:
        return None, None

    # Apply cvzone Selfie Segmentation
    segmented_image = segmentor.removeBG(
        image,
        (0, 0, 0),
        cutThreshold=SEGMENTATION_THRESHOLD
    )

    # Create foreground mask
    foreground_mask = (
        np.any(segmented_image != 0, axis=2)
    ).astype(np.uint8) * 255

    return segmented_image, foreground_mask

# ============================================================
# 10. FOREHEAD ROI EXTRACTION
# ============================================================

def extract_forehead_roi(segmented_frame, face_box, foreground_mask):
    """Return forehead crop, skin mask, marked frame and retained-pixel %."""

    if segmented_frame is None or segmented_frame.size == 0:
        return None, None, None, 0.0

    if foreground_mask is None or foreground_mask.size == 0:
        return None, None, None, 0.0

    # detect_face() returns exactly (x, y, width, height).
    # Also accept OpenCV's ((x, y), (width, height)) format defensively.
    if len(face_box) == 4:
        x, y, w, h = face_box
    elif len(face_box) == 2:
        (x, y), (w, h) = face_box
    else:
        raise ValueError(
            f"Unexpected face coordinates format: {face_box!r}"
        )

    x, y, w, h = map(int, (x, y, w, h))
    image_height, image_width = segmented_frame.shape[:2]

    # A narrow central rectangle on the upper face, above the eyebrows.
    x1 = max(0, min(image_width, int(x + 0.25 * w)))
    x2 = max(0, min(image_width, int(x + 0.75 * w)))
    y1 = max(0, min(image_height, int(y + 0.13 * h)))
    y2 = max(0, min(image_height, int(y + 0.29 * h)))

    if x2 <= x1 or y2 <= y1:
        return None, None, None, 0.0

    roi = segmented_frame[y1:y2, x1:x2].copy()
    foreground_roi_mask = foreground_mask[y1:y2, x1:x2].copy()

    if roi.size == 0 or foreground_roi_mask.size == 0:
        return None, None, None, 0.0

    # Approximate skin-colour filtering. This is lighting/skin-tone dependent.
    ycrcb = cv2.cvtColor(roi, cv2.COLOR_BGR2YCrCb)
    skin_mask = cv2.inRange(
        ycrcb,
        np.array([0, 133, 77], dtype=np.uint8),
        np.array([255, 180, 135], dtype=np.uint8)
    )

    # Ensure both masks are binary uint8 images of the same size.
    foreground_roi_mask = np.where(
        foreground_roi_mask > 0, 255, 0
    ).astype(np.uint8)
    final_mask = cv2.bitwise_and(foreground_roi_mask, skin_mask)

    kernel = np.ones((3, 3), np.uint8)
    final_mask = cv2.morphologyEx(
        final_mask, cv2.MORPH_OPEN, kernel
    )

    total_pixels = final_mask.size
    valid_pixels = int(np.count_nonzero(final_mask))
    foreground_percentage = (
        100.0 * valid_pixels / total_pixels if total_pixels else 0.0
    )

    if valid_pixels < 50:
        return None, None, None, foreground_percentage

    # Black out non-skin pixels in the cropped forehead image.
    roi[final_mask == 0] = 0

    # Draw the ROI rectangle on the full segmented frame for display.
    roi_marked = segmented_frame.copy()
    cv2.rectangle(
        roi_marked,
        (x1, y1),
        (x2 - 1, y2 - 1),
        (0, 255, 0),
        2
    )

    # IMPORTANT: process_video() expects exactly FOUR returned values.
    return roi, final_mask, roi_marked, foreground_percentage


# ============================================================
# 11. RGB CHANNEL SEPARATION
# ============================================================

def separate_rgb_channels(
    roi,
    roi_mask
):

    rgb = cv2.cvtColor(
        roi,
        cv2.COLOR_BGR2RGB
    )

    red = rgb[:, :, 0]
    green = rgb[:, :, 1]
    blue = rgb[:, :, 2]

    red_image = np.zeros_like(rgb)
    red_image[:, :, 0] = red

    green_image = np.zeros_like(rgb)
    green_image[:, :, 1] = green

    blue_image = np.zeros_like(rgb)
    blue_image[:, :, 2] = blue

    invalid = roi_mask == 0

    red_image[invalid] = 0
    green_image[invalid] = 0
    blue_image[invalid] = 0

    return (
        red,
        green,
        blue,
        red_image,
        green_image,
        blue_image
    )


# ============================================================
# 12. AC/DC FEATURE EXTRACTION
# ============================================================

def calculate_features(
    roi,
    roi_mask
):

    red = roi[:, :, 2].astype(
        np.float64
    )

    blue = roi[:, :, 0].astype(
        np.float64
    )

    valid = roi_mask > 0

    red_pixels = red[valid]
    blue_pixels = blue[valid]

    if len(red_pixels) == 0:
        return None

    if len(blue_pixels) == 0:
        return None

    # Spatial AC and DC
    red_ac = np.std(red_pixels)
    red_dc = np.mean(red_pixels)

    blue_ac = np.std(blue_pixels)
    blue_dc = np.mean(blue_pixels)

    if red_dc <= 0 or blue_dc <= 0:
        return None

    rr_red = red_ac / red_dc
    rr_blue = blue_ac / blue_dc

    return {

        "Red_AC": red_ac,

        "Red_DC": red_dc,

        "Blue_AC": blue_ac,

        "Blue_DC": blue_dc,

        "RR_Red": rr_red,

        "RR_Blue": rr_blue

    }


# ============================================================
# 13. COMPLETE VIDEO PROCESSING
# ============================================================

def process_video(video_path):

    cap = cv2.VideoCapture(
        video_path
    )

    if not cap.isOpened():

        raise ValueError(
            "Unable to open uploaded video."
        )

    fps = cap.get(
        cv2.CAP_PROP_FPS
    )

    total_frames = int(
        cap.get(
            cv2.CAP_PROP_FRAME_COUNT
        )
    )

    if fps <= 0 or total_frames <= 0:

        cap.release()

        raise ValueError(
            "Invalid video information."
        )

    duration = total_frames / fps

    frames_data = []

    feature_rows = []

    used_frame_numbers = set()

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

        if frame_number in used_frame_numbers:
            continue

        used_frame_numbers.add(
            frame_number
        )

        cap.set(
            cv2.CAP_PROP_POS_FRAMES,
            frame_number
        )

        success, original = cap.read()

        if not success:
            continue

        # --------------------------------------------
        # STAGE 1: BLUR REDUCTION
        # --------------------------------------------

        sharpened = remove_blur(
            original
        )

        sharpness_before = calculate_sharpness(
            original
        )

        sharpness_after = calculate_sharpness(
            sharpened
        )

        psnr_before, psnr_after = (
            synthetic_blur_psnr(original)
        )

        # --------------------------------------------
        # STAGE 2: FACE DETECTION
        # DETECT ON SHARPENED ORIGINAL FRAME
        # --------------------------------------------

        face = detect_face(
            sharpened
        )

        if face is None:
            continue

        # --------------------------------------------
        # STAGE 3: CVZONE SELFIE SEGMENTATION
        # --------------------------------------------

        segmentation = remove_background(
            sharpened,
            face
        )

        if segmentation is None:
            continue

        segmented_image, foreground_mask = (
            segmentation
        )

        # --------------------------------------------
        # STAGE 4: FACE VISUALIZATION
        # --------------------------------------------

        face_image = segmented_image.copy()

        x, y, w, h = face

        cv2.rectangle(
            face_image,
            (x, y),
            (x + w, y + h),
            (0, 0, 255),
            2
        )

        # --------------------------------------------
        # STAGE 5: FOREHEAD ROI
        # --------------------------------------------

        roi_result = extract_forehead_roi(
            segmented_image,
            face,
            foreground_mask
        )

        if roi_result is None:
            continue

        (
            roi,
            roi_mask,
            roi_marked,
            foreground_percentage
        ) = roi_result

        # Skip frames where too few forehead skin pixels were detected.
        if roi is None or roi_mask is None or roi_marked is None:
            continue

        # --------------------------------------------
        # STAGE 6: RGB CHANNEL SEPARATION
        # --------------------------------------------

        (
            red,
            green,
            blue,
            red_image,
            green_image,
            blue_image
        ) = separate_rgb_channels(
            roi,
            roi_mask
        )

        # --------------------------------------------
        # STAGE 7: AC/DC FEATURE EXTRACTION
        # --------------------------------------------

        features = calculate_features(
            roi,
            roi_mask
        )

        if features is None:
            continue

        # --------------------------------------------
        # SAVE FRAME RESULTS
        # --------------------------------------------

        frames_data.append({

            "time": requested_time,

            "original": original,

            "sharpened": sharpened,

            "sharpness_before": sharpness_before,

            "sharpness_after": sharpness_after,

            "psnr_before": psnr_before,

            "psnr_after": psnr_after,

            "face": face,

            "face_image": face_image,

            "segmented_image": segmented_image,

            "foreground_mask": foreground_mask,

            "roi": roi,

            "roi_mask": roi_mask,

            "roi_marked": roi_marked,

            "foreground_percentage": foreground_percentage,

            "red_image": red_image,

            "green_image": green_image,

            "blue_image": blue_image,

            "features": features

        })

        feature_rows.append(
            features
        )

    cap.release()

    if len(feature_rows) == 0:

        raise ValueError(
            "No usable frames detected. Check video quality, "
            "face visibility, ALT2 cascade and segmentation."
        )

    feature_df = pd.DataFrame(
        feature_rows
    )

    average_rr_red = feature_df[
        "RR_Red"
    ].mean()

    average_rr_blue = feature_df[
        "RR_Blue"
    ].mean()

    return (
        frames_data,
        feature_df,
        average_rr_red,
        average_rr_blue
    )


# ============================================================
# 14. VIDEO UPLOAD
# ============================================================

st.markdown("""
<div class="stage-card">
<div class="stage-heading">01 | Upload Test Video</div>
</div>
""", unsafe_allow_html=True)

uploaded_video = st.file_uploader(
    "Upload facial video",
    type=["mp4", "mov", "avi", "m4v"]
)


if uploaded_video is not None:

    st.success(
        f"Uploaded: {uploaded_video.name}"
    )

    st.video(uploaded_video)

    if st.button(
        "Process Video and Predict SpO2",
        type="primary",
        use_container_width=True
    ):

        with st.spinner(
            "Processing video through BioVision..."
        ):

            suffix = os.path.splitext(
                uploaded_video.name
            )[1]

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=suffix
            ) as temp_file:

                temp_file.write(
                    uploaded_video.getbuffer()
                )

                temp_path = temp_file.name

            try:

                (
                    frames,
                    feature_df,
                    rr_red,
                    rr_blue
                ) = process_video(
                    temp_path
                )

                model_input = pd.DataFrame(
                    [[rr_red, rr_blue]],
                    columns=[
                        "RR_Red",
                        "RR_Blue"
                    ]
                )

                prediction = float(
                    model.predict(
                        model_input
                    )[0]
                )

                st.session_state["result"] = {

                    "frames": frames,

                    "feature_df": feature_df,

                    "rr_red": rr_red,

                    "rr_blue": rr_blue,

                    "prediction": prediction,

                    "video_name": uploaded_video.name

                }

            except Exception as error:

                st.error(
                    f"Processing error: {error}"
                )

            finally:

                if os.path.exists(temp_path):
                    os.remove(temp_path)


# ============================================================
# 15. DISPLAY RESULTS
# ============================================================

if "result" in st.session_state:

    result = st.session_state["result"]

    frames = result["frames"]

    feature_df = result["feature_df"]

    st.divider()

    # --------------------------------------------------------
    # FRAME EXTRACTION
    # --------------------------------------------------------

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">02 | Frame Extraction</div>
    </div>
    """, unsafe_allow_html=True)

    st.write(
        f"Successfully processed {len(frames)} frames."
    )

    columns = st.columns(4)

    for i, item in enumerate(frames):

        with columns[i % 4]:

            st.image(
                cv2.cvtColor(
                    item["original"],
                    cv2.COLOR_BGR2RGB
                ),
                caption=f"Frame at {item['time']} seconds",
                use_container_width=True
            )

    selected_index = st.selectbox(
        "Select a frame for detailed visualization",
        range(len(frames)),
        format_func=lambda i: (
            f"Frame {i + 1} – {frames[i]['time']} seconds"
        )
    )

    selected = frames[selected_index]

    # --------------------------------------------------------
    # BLUR REDUCTION
    # --------------------------------------------------------

    st.divider()

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">03 | Artifact Removal – Blur Reduction</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:

        st.image(
            cv2.cvtColor(
                selected["original"],
                cv2.COLOR_BGR2RGB
            ),
            caption="Before Blur Reduction",
            use_container_width=True
        )

    with c2:

        st.image(
            cv2.cvtColor(
                selected["sharpened"],
                cv2.COLOR_BGR2RGB
            ),
            caption="After Blur Reduction",
            use_container_width=True
        )

    st.subheader("Image Quality Metrics")

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "Sharpness Before",
            f"{selected['sharpness_before']:.2f}"
        )

        st.metric(
            "PSNR Before – Synthetic Blur",
            f"{selected['psnr_before']:.2f} dB"
        )

    with c2:

        st.metric(
            "Sharpness After",
            f"{selected['sharpness_after']:.2f}"
        )

        st.metric(
            "PSNR After – Synthetic Restoration",
            f"{selected['psnr_after']:.2f} dB"
        )

    st.info(
        "PSNR is measured using a controlled synthetic-blur "
        "experiment. The original frame is the clean reference. "
        "This does not measure the actual unknown blur in the uploaded video."
    )

    # --------------------------------------------------------
    # BACKGROUND REMOVAL
    # --------------------------------------------------------

    st.divider()

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">04 | Background Removal – Segmentation</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:

        st.image(
            cv2.cvtColor(
                selected["original"],
                cv2.COLOR_BGR2RGB
            ),
            caption="Original Frame",
            use_container_width=True
        )

    with c2:

        st.image(
            cv2.cvtColor(
                selected["segmented_image"],
                cv2.COLOR_BGR2RGB
            ),
            caption="Selfie Segmentation – Black Background",
            use_container_width=True
        )

    st.caption(
        "MediaPipe Selfie Segmentation through cvzone. "
        "Foreground threshold = 0.8."
    )

    # --------------------------------------------------------
    # FACE DETECTION
    # --------------------------------------------------------

    st.divider()

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">05 | Face Detection – ALT2 Haar Cascade</div>
    </div>
    """, unsafe_allow_html=True)

    st.image(
        cv2.cvtColor(
            selected["face_image"],
            cv2.COLOR_BGR2RGB
        ),
        caption="ALT2 Face Detection Coordinates on Segmented Image",
        use_container_width=True
    )

    st.success(
        "Face detected on the sharpened original frame. "
        "The same coordinates are displayed on the segmented frame."
    )

    # --------------------------------------------------------
    # FOREHEAD ROI
    # --------------------------------------------------------

    st.divider()

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">06 | Forehead ROI Extraction</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2 = st.columns(2)

    with c1:

        st.image(
            cv2.cvtColor(
                selected["roi_marked"],
                cv2.COLOR_BGR2RGB
            ),
            caption="Forehead ROI Location",
            use_container_width=True
        )

    with c2:

        st.image(
            cv2.cvtColor(
                selected["roi"],
                cv2.COLOR_BGR2RGB
            ),
            caption="Extracted Forehead ROI",
            use_container_width=True
        )

    st.metric(
        "Foreground Pixels Retained in ROI",
        f"{selected['foreground_percentage']:.2f}%"
    )

    # --------------------------------------------------------
    # RGB CHANNELS
    # --------------------------------------------------------

    st.divider()

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">07 | RGB Channel Separation</div>
    </div>
    """, unsafe_allow_html=True)

    c1, c2, c3 = st.columns(3)

    with c1:

        st.image(
            selected["red_image"],
            caption="Red Channel",
            use_container_width=True
        )

    with c2:

        st.image(
            selected["green_image"],
            caption="Green Channel",
            use_container_width=True
        )

    with c3:

        st.image(
            selected["blue_image"],
            caption="Blue Channel",
            use_container_width=True
        )

    st.caption(
        "Red and Blue are used for prediction. "
        "Green is displayed for visualization only."
    )

    # --------------------------------------------------------
    # AC/DC FEATURES
    # --------------------------------------------------------

    st.divider()

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">08 | AC/DC Feature Extraction</div>
    </div>
    """, unsafe_allow_html=True)

    st.dataframe(
        feature_df.round(6),
        use_container_width=True
    )

    c1, c2 = st.columns(2)

    with c1:

        st.metric(
            "Average RR Red",
            f"{result['rr_red']:.6f}"
        )

    with c2:

        st.metric(
            "Average RR Blue",
            f"{result['rr_blue']:.6f}"
        )

    # --------------------------------------------------------
    # MODEL INPUT
    # --------------------------------------------------------

    st.divider()

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">09 | Hybrid Model</div>
    </div>
    """, unsafe_allow_html=True)

    st.code(
        "Input features = [RR_Red, RR_Blue]\n"
        f"RR_Red = {result['rr_red']:.6f}\n"
        f"RR_Blue = {result['rr_blue']:.6f}",
        language="text"
    )

    st.success(
        "Features successfully passed to the trained model."
    )

    # --------------------------------------------------------
    # FINAL PREDICTION
    # --------------------------------------------------------

    st.divider()

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">10 | Final SpO2 Prediction</div>
    </div>
    """, unsafe_allow_html=True)

    prediction = result["prediction"]

    if prediction >= 95:
        interpretation = (
            "At or above the demonstration threshold"
        )
    else:
        interpretation = (
            "Below the demonstration threshold"
        )

    st.markdown(
        f"""
        <div class="result-card">
            <p style="color:#68778D;font-size:17px;">
                Estimated Oxygen Saturation
            </p>
            <h1 style="font-size:55px;color:#172B4D;">
                {prediction:.2f}%
            </h1>
            <h3 style="color:#172B4D;">
                {interpretation}
            </h3>
            <p style="color:#68778D;">
                Demonstration threshold: 95%
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.warning(
        "Research prototype only. This is not a clinically "
        "validated SpO2 measurement or medical diagnosis. "
        "Confirm oxygen saturation using a validated pulse oximeter."
    )

    # --------------------------------------------------------
    # DOWNLOAD CSV
    # --------------------------------------------------------

    st.divider()

    st.markdown("""
    <div class="stage-card">
    <div class="stage-heading">11 | Download Results</div>
    </div>
    """, unsafe_allow_html=True)

    download_df = feature_df.copy()

    download_df["Video"] = result["video_name"]

    download_df["Predicted_SpO2"] = prediction

    csv_data = download_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download BioVision Results (CSV)",
        data=csv_data,
        file_name="BioVision_SpO2_Results.csv",
        mime="text/csv",
        use_container_width=True
    )


# ============================================================
# 16. FOOTER
# ============================================================

st.markdown("""
<div class="footer">
BioVision | Non-Contact SpO2 Research Prototype
</div>
""", unsafe_allow_html=True)
