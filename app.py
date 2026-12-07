from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image

st.set_page_config(
    page_title="MediTriage | Chest X-ray Assistant",
    page_icon="🩺",
    layout="wide",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "urgency_model.pkl"

URGENCY_COLORS = {
    "Normal": "#16845B",
    "Non-urgent": "#4776A8",
    "Urgent": "#C27A16",
    "Critical": "#C13D46",
}

st.markdown(
    """
    <style>
    :root { color-scheme: light; }
    .stApp, [data-testid="stAppViewContainer"] {
        background: #F3F7FB !important;
        color: #18324A !important;
    }
    [data-testid="stHeader"] { background: #F3F7FB !important; }
    [data-testid="stSidebar"] {
        background: #E7F0F7 !important;
        border-right: 1px solid #D5E2EC;
    }
    [data-testid="stSidebar"] * { color: #18324A !important; }
    .block-container { max-width: 1200px; padding-top: 2rem; padding-bottom: 3rem; }

    /* Readable text throughout the light interface */
    .stMarkdown, .stMarkdown p, .stMarkdown li,
    .stText, label, [data-testid="stWidgetLabel"],
    [data-testid="stCaptionContainer"], h1, h2, h3, h4 {
        color: #203B53 !important;
    }
    [data-testid="stCaptionContainer"] p { color: #647B90 !important; }

    /* Inputs and dropdowns */
    div[data-baseweb="input"] > div,
    div[data-baseweb="select"] > div,
    div[data-baseweb="textarea"] > div,
    [data-testid="stNumberInput"] div[data-baseweb="input"] > div {
        background: #FFFFFF !important;
        border: 1px solid #C9D8E5 !important;
        border-radius: 9px !important;
    }
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] *,
    div[data-baseweb="textarea"] textarea,
    [data-testid="stNumberInput"] input {
        color: #18324A !important;
        -webkit-text-fill-color: #18324A !important;
        background: transparent !important;
    }
    div[data-baseweb="select"] svg { fill: #45647D !important; }
    [data-testid="stFileUploader"] section {
        background: #FFFFFF !important;
        border: 1px dashed #AFC4D5 !important;
        border-radius: 12px !important;
    }
    [data-testid="stFileUploader"] * { color: #294A64 !important; }
    [data-testid="stMultiSelect"] [data-baseweb="select"] > div {
        background: #FFFFFF !important;
    }
    [data-testid="stMultiSelect"] input { color: #18324A !important; }

    .hero {
        background: linear-gradient(115deg, #153B5B, #28658A);
        padding: 1.5rem 1.8rem; border-radius: 18px;
        color: #FFFFFF !important; margin-bottom: 1.5rem;
        box-shadow: 0 8px 22px rgba(21,59,91,.12);
    }
    .hero h1 { color: #FFFFFF !important; margin: 0; font-size: 2.1rem; }
    .hero p { color: #E4F0F8 !important; margin: .35rem 0 0; }
    .result-card {
        background: #FFFFFF; border: 1px solid #DCE6EF;
        border-radius: 16px; padding: 1.4rem; margin-top: .8rem;
    }
    .muted { color: #64788B !important; font-size: .9rem; }
    div.stButton > button[kind="primary"] {
        background: #1E557A !important; color: #FFFFFF !important;
        border: 0; border-radius: 9px; min-height: 2.8rem; font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover {
        background: #174563 !important; color: #FFFFFF !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource
def load_saved_model(path):
    saved = joblib.load(path)
    if not isinstance(saved, dict):
        raise ValueError(
            "The model file must contain a dictionary with model, feature_names "
            "and urgency_classes."
        )

    required = {"model", "feature_names", "urgency_classes"}
    missing = required - set(saved)
    if missing:
        raise ValueError(f"Missing saved model fields: {', '.join(sorted(missing))}")

    return saved


saved_data = None
model_error = None

if MODEL_PATH.exists():
    try:
        saved_data = load_saved_model(str(MODEL_PATH))
    except Exception as error:
        model_error = str(error)


st.markdown(
    """
    <div class="hero">
        <h1>🩺 MediTriage</h1>
        <p>Explainable Chest X-ray Urgency Classification Assistant</p>
    </div>
    """,
    unsafe_allow_html=True,
)

with st.sidebar:
    st.title("About MediTriage")
    st.write(
        "An academic prototype that estimates an urgency category from "
        "case information entered by the user."
    )
    st.divider()
    st.subheader("Model status")

    if saved_data is not None:
        st.success("Model loaded")
        st.caption(f"Classifier: {type(saved_data['model']).__name__}")
    elif model_error:
        st.error("Model could not be loaded")
        st.caption(model_error)
    else:
        st.warning("Model file not found")
        st.caption("Expected: models/urgency_model.pkl")

    st.divider()
    st.caption("Academic demonstration only. Not for diagnosis or real patient triage.")


st.subheader("Case information")
st.write("Upload an image and enter the available patient and radiological information.")

image_col, patient_col = st.columns([1.05, 0.95], gap="large")

with image_col:
    st.markdown("#### 1. Chest X-ray image")
    uploaded_file = st.file_uploader(
        "Upload a chest X-ray",
        type=["png", "jpg", "jpeg"],
    )

    xray_image = None
    if uploaded_file is not None:
        try:
            xray_image = Image.open(uploaded_file).convert("RGB")
            st.image(xray_image, caption="Uploaded X-ray", use_container_width=True)
        except Exception:
            st.error("The uploaded file is not a valid image.")

with patient_col:
    st.markdown("#### 2. Patient information")
    age = st.number_input("Age", min_value=1, max_value=120, value=45)
    gender = st.selectbox(
        "Gender",
        ["M", "F"],
        format_func=lambda value: "Male" if value == "M" else "Female",
    )
    view_position = st.selectbox(
        "View position",
        ["PA", "AP"],
        format_func=lambda value: (
            "PA (Posteroanterior)" if value == "PA"
            else "AP (Anteroposterior)"
        ),
    )


st.markdown("#### 3. Radiological findings")
st.caption(
    "Select findings already supplied for this case. The application does not "
    "automatically detect findings from the uploaded image."
)

if saved_data is not None:
    feature_names = list(saved_data["feature_names"])
    finding_names = [
        name for name in feature_names
        if name not in {"Patient Age", "Gender", "View Position"}
        and not name.startswith("Pixel_")
    ]
else:
    feature_names = []
    finding_names = []

selected_findings = st.multiselect(
    "Select applicable findings",
    options=finding_names,
    format_func=lambda value: value.replace("_", " "),
    disabled=not bool(finding_names),
)

if not finding_names:
    st.info(
        "The findings list will appear once a compatible model with feature_names "
        "is saved in the models folder."
    )


def build_input(image, patient_age, patient_gender, position, findings, names):
    gray_image = image.convert("L").resize((16, 16))
    pixels = np.asarray(gray_image, dtype=np.float32).flatten() / 255.0

    values = {
        "Patient Age": float(patient_age),
        "Gender": {"M": 1.0, "F": 0.0}.get(patient_gender, -1.0),
        "View Position": {"PA": 1.0, "AP": 0.0}.get(position, -1.0),
    }

    for finding in findings:
        values[finding] = 1.0

    for index, pixel in enumerate(pixels):
        values[f"Pixel_{index}"] = float(pixel)

    return np.asarray(
        [[values.get(name, 0.0) for name in names]],
        dtype=np.float32,
    )


st.divider()

if saved_data is None:
    st.warning(
        "The interface is available, but predictions are disabled until a "
        "compatible trained model is saved at models/urgency_model.pkl."
    )

analyse_clicked = st.button(
    "Analyse case",
    type="primary",
    use_container_width=True,
    disabled=saved_data is None,
)

if analyse_clicked:
    if xray_image is None:
        st.error("Please upload a valid chest X-ray image.")
    else:
        try:
            model = saved_data["model"]
            feature_names = list(saved_data["feature_names"])
            urgency_classes = list(saved_data["urgency_classes"])

            input_values = build_input(
                xray_image,
                age,
                gender,
                view_position,
                selected_findings,
                feature_names,
            )

            expected_features = getattr(model, "n_features_in_", input_values.shape[1])
            if input_values.shape[1] != expected_features:
                raise ValueError(
                    f"The model expects {expected_features} features, but the app "
                    f"prepared {input_values.shape[1]}. Check the notebook's saved "
                    "feature order and preprocessing."
                )

            prediction = model.predict(input_values)[0]

            if isinstance(prediction, (np.integer, int)):
                prediction_index = int(prediction)
                if not 0 <= prediction_index < len(urgency_classes):
                    raise ValueError("The predicted class index is outside urgency_classes.")
                urgency = str(urgency_classes[prediction_index])
            else:
                urgency = str(prediction)

            result_color = URGENCY_COLORS.get(urgency, "#1E557A")

            st.subheader("Prediction result")
            st.markdown(
                f"""
                <div class="result-card">
                    <div class="muted">PREDICTED URGENCY LEVEL</div>
                    <div style="font-size:2.2rem;font-weight:750;color:{result_color};">
                        {urgency}
                    </div>
                    <div class="muted">
                        Generated by the saved {type(model).__name__} classifier.
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

            details_col, findings_col = st.columns(2)
            with details_col:
                st.markdown("**Patient details**")
                st.write(f"Age: {age}")
                st.write(f"Gender: {'Male' if gender == 'M' else 'Female'}")
                st.write(f"View position: {view_position}")

            with findings_col:
                st.markdown("**Selected findings**")
                if selected_findings:
                    for finding in selected_findings:
                        st.write(f"- {finding.replace('_', ' ')}")
                else:
                    st.write("No findings selected.")

            if hasattr(model, "feature_importances_"):
                importances = np.asarray(model.feature_importances_)
                if len(importances) == len(feature_names):
                    top_indices = np.argsort(importances)[::-1]
                    top_indices = [
                        index for index in top_indices
                        if importances[index] > 0
                    ][:10]

                    if top_indices:
                        st.markdown("#### Model feature importance")
                        importance_data = [
                            {
                                "Feature": feature_names[index].replace("_", " "),
                                "Importance": float(importances[index]),
                            }
                            for index in top_indices
                        ]
                        st.dataframe(
                            importance_data,
                            use_container_width=True,
                            hide_index=True,
                        )

            st.warning(
                "NIH ChestX-ray14 does not provide radiologist-assigned urgency labels. "
                "This project uses derived proxy labels. This output is for academic "
                "demonstration only and must not guide real patient care."
            )

        except Exception as error:
            st.error("The prediction could not be generated.")
            st.exception(error)


st.divider()
st.caption(
    "MediTriage | Explainable Chest X-ray Urgency Classification Assistant | "
    "Academic prototype — not for clinical use"
)
