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
        "Segmentation_Method": "GrabCut_HSV_MultiRegion",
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

# Prevent an older model from displaying outdated pollutant predictions.
expected_targets = {"CO2_pct", "O2_pct", "CO_ppm", "NO_ppm", "NOx_ppm", "SO2_ppm"}
if set(saved.get("targets", [])) != expected_targets:
    st.error("Old or incompatible model detected. Replace flame_model.joblib with the newly trained Testo model.")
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
    st.info("Multi-region detection preview: the existing model was trained with the earlier ROI method. Predictions below are experimental and are not comparable until the model is retrained with this detector.")
    st.subheader("Synthetic emission predictions")
    labels = {
        "CO2_pct": ("CO₂", "%"),
        "O2_pct": ("O₂", "%"),
        "CO_ppm": ("CO", "ppm"),
        "NO_ppm": ("NO", "ppm"),
        "NOx_ppm": ("NOₓ", "ppm"),
        "SO2_ppm": ("SO₂", "ppm")
    }
    cols = st.columns(3)
    for i, (target, value) in enumerate(zip(saved["targets"], predictions)):
        label, unit = labels.get(target, (target, ""))
        cols[i % 3].metric(label, f"{value:.2f} {unit}")
    with st.expander("Extracted image features"):
        st.dataframe(pd.DataFrame([features]).T.rename(columns={0:"Value"}).astype(str))
    st.caption("Automatic segmentation can misclassify reflections and glowing wood. The model has not been validated against independent real sensor measurements.")
