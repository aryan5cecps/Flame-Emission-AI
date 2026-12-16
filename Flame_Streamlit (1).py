from pathlib import Path
import cv2
import numpy as np
import pandas as pd
import joblib
import streamlit as st
from PIL import Image, ImageOps
from pillow_heif import register_heif_opener
from io import BytesIO

register_heif_opener()

PROJECT = Path(__file__).resolve().parent
MAX_IMAGE_SIZE = 900


def analyse(image, filename):
    height, width = image.shape[:2]

    scale = min(
        1.0,
        MAX_IMAGE_SIZE / max(height, width)
    )

    if scale < 1:
        image = cv2.resize(
            image,
            None,
            fx=scale,
            fy=scale,
            interpolation=cv2.INTER_AREA
        )

    height, width = image.shape[:2]


    hsv_full = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    H_full, S_full, V_full = cv2.split(hsv_full)
    candidate = (((H_full <= 38) | (H_full >= 175)) & (S_full >= 150) & (V_full >= 210))
    mask = candidate.astype(np.uint8) * 255
    kernel = np.ones((3, 3), np.uint8)
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours or max(map(cv2.contourArea, contours)) < 50:
        raise ValueError('No significant flame detected.')
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    x1, y1 = max(0, x-20), max(0, y-int(height*0.10))
    x2, y2 = min(width, x+w+20), min(height, y+h+20)
    x, y = x1, y1
    w, h = x2-x1, y2-y1
    if w <= 10 or h <= 10:
        raise ValueError('Flame region too small.')
    region = image[y:y+h, x:x+w].copy()
    hsv = cv2.cvtColor(
        region, cv2.COLOR_BGR2HSV
    )

    H = hsv[:, :, 0]
    S = hsv[:, :, 1]
    V = hsv[:, :, 2]

    # Start with probable foreground.
    # GrabCut will refine these labels.
    grabcut_mask = np.full(
        (h, w),
        cv2.GC_PR_FGD,
        dtype=np.uint8
    )

    # Dark pixels are more likely background.
    dark_background = V < 65

    grabcut_mask[dark_background] = cv2.GC_BGD

    # Less vivid or dimmer regions are
    # initially treated as probable background.
    weak_flame = (
        (V < 135) |
        ((S < 70) & (V < 210))
    )

    grabcut_mask[weak_flame & ~dark_background] = (
        cv2.GC_PR_BGD
    )

    # Bright orange/yellow regions provide
    # initial foreground examples.
    bright_flame = (
        (H <= 38) &
        (S >= 130) &
        (V >= 220)
    )

    grabcut_mask[bright_flame] = cv2.GC_FGD

    # Keep a narrow border as known background.
    grabcut_mask[:3, :] = cv2.GC_BGD
    grabcut_mask[-3:, :] = cv2.GC_BGD
    grabcut_mask[:, :3] = cv2.GC_BGD
    grabcut_mask[:, -3:] = cv2.GC_BGD

    if not np.any(grabcut_mask == cv2.GC_FGD):
        raise ValueError(
            "No bright flame seeds found. "
            "Try selecting a tighter region around the fire."
        )


    # ==========================================
    # 6. APPLY GRABCUT
    # ==========================================

    print("\nRunning GrabCut segmentation...")

    bg_model = np.zeros((1, 65), np.float64)
    fg_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(
        region,
        grabcut_mask,
        None,
        bg_model,
        fg_model,
        5,
        cv2.GC_INIT_WITH_MASK
    )

    grabcut_result = np.where(
        (grabcut_mask == cv2.GC_FGD) |
        (grabcut_mask == cv2.GC_PR_FGD),
        255,
        0
    ).astype(np.uint8)


    # ==========================================
    # 7. APPLY FLAME COLOUR FILTER
    # ==========================================

    # Preliminary warm-flame colour selection
    warm_colour = (
        ((H <= 38) | (H >= 175)) &
        (S >= 85) &
        (V >= 145)
    )

    # Include very bright low-saturation cores
    bright_core = (
        (V >= 245) &
        (S >= 35)
    )

    candidate_flame = warm_colour | bright_core

    colour_mask = (
        candidate_flame.astype(np.uint8) * 255
    )

    # Combine GrabCut and colour selection
    flame_mask = cv2.bitwise_and(
        grabcut_result,
        colour_mask
    )


    # ==========================================
    # 8. REMOVE SMALL NOISE
    # ==========================================

    kernel = np.ones((3, 3), np.uint8)

    flame_mask = cv2.morphologyEx(
        flame_mask,
        cv2.MORPH_OPEN,
        kernel
    )

    # Remove tiny isolated regions
    num_labels, labels, stats, centers = (
        cv2.connectedComponentsWithStats(
            flame_mask,
            connectivity=8
        )
    )

    clean_mask = np.zeros_like(flame_mask)

    MIN_COMPONENT_AREA = 20

    for label in range(1, num_labels):

        area = stats[
            label,
            cv2.CC_STAT_AREA
        ]

        if area >= MIN_COMPONENT_AREA:
            clean_mask[labels == label] = 255

    flame_mask = clean_mask


    # ==========================================
    # 9. MEASURE FLAME FEATURES
    # ==========================================

    selected = flame_mask > 0

    flame_pixels = int(np.count_nonzero(selected))

    roi_pixels = h * w
    total_pixels = height * width

    if flame_pixels == 0:
        raise ValueError(
            "No flame pixels detected. "
            "Check ROI and segmentation settings."
        )

    flame_area_roi = (
        flame_pixels / roi_pixels * 100
    )

    flame_area_image = (
        flame_pixels / total_pixels * 100
    )


    # ==========================================
    # 10. CALCULATE COLOUR PROPORTIONS
    # ==========================================

    red = (
        ((H <= 10) | (H >= 170)) &
        (S >= 100) &
        selected
    )

    orange = (
        (H >= 11) & (H <= 22) &
        (S >= 100) & selected
    )

    yellow = (
        (H >= 23) & (H <= 38) &
        (S >= 100) & selected
    )

    blue = (
        (H >= 90) & (H <= 135) &
        (S >= 80) & selected
    )


    def percentage(mask):
        return float(
            np.count_nonzero(mask)
            / flame_pixels * 100
        )


    red_pct = percentage(red)
    orange_pct = percentage(orange)
    yellow_pct = percentage(yellow)
    blue_pct = percentage(blue)


    # ==========================================
    # 11. BRIGHTNESS
    # ==========================================

    brightness_values = V[selected]

    average_brightness = float(
        np.mean(brightness_values)
    )

    brightness_std = float(
        np.std(brightness_values)
    )


    # ==========================================
    # 12. FLAME HEIGHT AND WIDTH
    # ==========================================

    ys, xs = np.where(selected)

    flame_height = int(
        ys.max() - ys.min() + 1
    )

    flame_width = int(
        xs.max() - xs.min() + 1
    )

    aspect_ratio = (
        flame_height / flame_width
        if flame_width else 0.0
    )


    # ==========================================
    # 13. CREATE FULL-SIZE MASK AND PREVIEW
    # ==========================================

    full_mask = np.zeros(
        (height, width),
        dtype=np.uint8
    )

    full_mask[y:y+h, x:x+w] = flame_mask

    preview = image.copy()
    overlay = image.copy()

    overlay[full_mask > 0] = (0, 255, 255)

    blended = cv2.addWeighted(
        image,
        0.70,
        overlay,
        0.30,
        0
    )

    preview[full_mask > 0] = blended[full_mask > 0]

    # Draw ROI boundary
    cv2.rectangle(
        preview,
        (x, y),
        (x+w-1, y+h-1),
        (0, 255, 0),
        2
    )


    results = {
        "Image": filename,
        "Segmentation_Method": "GrabCut_HSV",
        "Red_Percent": round(red_pct, 2),
        "Orange_Percent": round(orange_pct, 2),
        "Yellow_Percent": round(yellow_pct, 2),
        "Blue_Percent": round(blue_pct, 2),
        "Flame_Area_ROI_Percent": round(
            flame_area_roi, 2
        ),
        "Flame_Area_Image_Percent": round(
            flame_area_image, 2
        ),
        "Flame_Height_Pixels": flame_height,
        "Flame_Width_Pixels": flame_width,
        "Height_Width_Ratio": round(
            aspect_ratio, 3
        ),
        "Average_Brightness": round(
            average_brightness, 2
        ),
        "Brightness_Std": round(
            brightness_std, 2
        )
    }


    return image, preview, full_mask, results


st.set_page_config(page_title="Flame Emission AI", page_icon="🔥", layout="wide")
st.title("🔥 Flame Emission AI")
st.caption("Wood stove combustion analysis | Research prototype")
st.warning("Synthetic model only. These predictions are not measured emissions and must not be used for safety or exposure assessment.")

@st.cache_resource
def load_model(path, modified):
    return joblib.load(path)

model_path = PROJECT / "flame_model.joblib"
if not model_path.is_file():
    st.error("Place flame_model.joblib in the same folder as this app.")
    st.stop()
try:
    saved = load_model(str(model_path), model_path.stat().st_mtime_ns)
except Exception as exc:
    st.error(f"Could not load model: {exc}")
    st.stop()

uploaded = st.file_uploader("Upload a flame photograph", type=["jpg", "jpeg", "png", "webp", "heic", "heif"])
if uploaded is not None:
    try:
        if Path(uploaded.name).suffix.lower() in {".heic", ".heif"}:
            with Image.open(BytesIO(uploaded.getvalue())) as photo:
                rgb = np.asarray(ImageOps.exif_transpose(photo).convert("RGB"))
                image = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
        else:
            image = cv2.imdecode(np.frombuffer(uploaded.getvalue(), dtype=np.uint8), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError("Unable to read the image.")
        original, preview, mask, features = analyse(image, uploaded.name)
        X = pd.DataFrame([features])[saved["inputs"]]
        predictions = saved["model"].predict(X)[0]
    except Exception as exc:
        st.error(f"Analysis failed: {exc}")
        st.stop()
    cols = st.columns(3)
    cols[0].image(cv2.cvtColor(original, cv2.COLOR_BGR2RGB), caption="Original image", use_container_width=True)
    cols[1].image(cv2.cvtColor(preview, cv2.COLOR_BGR2RGB), caption="Automatic ROI and flame overlay", use_container_width=True)
    cols[2].image(mask, caption="Flame mask", use_container_width=True)
    st.subheader("Synthetic emission predictions")
    labels = {"CO2_pct":("CO₂", "%"), "O2_pct":("O₂", "%"), "H2_ppm":("H₂", "ppm"), "NOx_ppm":("NOₓ", "ppm"), "SOx_ppm":("SOₓ", "ppm")}
    cols = st.columns(3)
    for i, (target, value) in enumerate(zip(saved["targets"], predictions)):
        label, unit = labels.get(target, (target, ""))
        cols[i % 3].metric(label, f"{value:.2f} {unit}")
    with st.expander("Extracted image features"):
        st.dataframe(pd.DataFrame([features]).T.rename(columns={0:"Value"}).astype(str))
    st.caption("Automatic segmentation can misclassify reflections and glowing wood. The model has not been validated against independent real sensor measurements.")
