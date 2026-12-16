import csv
import hashlib
from datetime import datetime
from io import StringIO
from html import escape
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
import torch
from PIL import Image
from xray_features import FEATURE_SETS, SCORE_NAMES, WEIGHTS, load_densenet, extract_features

from ui.components import (
    TIER_ORDER,
    render_factor_tile_html,
    render_hero_metric_html,
    render_hero_xray_html,
    render_mislead_card_html,
    render_tier_header_html,
    render_topbar_html,
    render_uncertainty_card_html,
)
from ui.heatmap import build_attention_overlay
from ui.styles import APP_CSS

st.set_page_config(
    page_title="MediTriage | Explainable Chest X-ray Urgency Assistant",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "urgency_model_eda_candidate.pkl"
EVALUATED_MODEL_BLOB = "3b853df3c3cfda29cdfe822b4a25114ac7fca7ed"
EXPERT_RESULTS = [
    {"Model": "Decision Tree", "Accuracy": 0.7716, "Precision": 0.8165, "Recall": 0.7722, "F1-score": 0.7938},
    {"Model": "Random Forest", "Accuracy": 0.7790, "Precision": 0.8190, "Recall": 0.7852, "F1-score": 0.8018},
]
ORIGINAL_RESULTS = [
    {"Model": "Decision Tree", "Accuracy": 0.6420, "Precision": 0.6032, "Recall": 0.6921, "F1-score": 0.6446},
    {"Model": "Random Forest", "Accuracy": 0.6420, "Precision": 0.6018, "Recall": 0.7000, "F1-score": 0.6472},
]
PERFORMANCE_METRICS = ("Accuracy", "Precision", "Recall", "F1-score")

ALL_NIH_FINDINGS = [
    "Atelectasis",
    "Cardiomegaly",
    "Consolidation",
    "Edema",
    "Effusion",
    "Emphysema",
    "Fibrosis",
    "Hernia",
    "Infiltration",
    "Mass",
    "Nodule",
    "Pleural_Thickening",
    "Pneumonia",
    "Pneumothorax",
]

DEFAULT_URGENCY_MAPPING = {
    "Pneumothorax": "Urgent Review",
    "Edema": "Urgent Review",
    "Consolidation": "Urgent Review",
    "Effusion": "Urgent Review",
    "Pneumonia": "Urgent Review",
    "Mass": "Urgent Review",
    "Atelectasis": "Urgent Review",
    "Infiltration": "Urgent Review",
    "Cardiomegaly": "Routine Review",
    "Nodule": "Routine Review",
    "Emphysema": "Routine Review",
    "Fibrosis": "Routine Review",
    "Pleural_Thickening": "Routine Review",
    "Hernia": "Routine Review",
}

TIER_INSIGHTS = {
    "Routine Review": "The model predicts the routine proxy class. This does not rule out disease or urgent clinical findings.",
    "Urgent Review": "The model predicts the urgent proxy class. A clinician must assess the actual priority.",
}

st.markdown(APP_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_saved_model(path, modified_time):
    saved = joblib.load(path)
    required = {"model", "dt_model", "rf_model", "feature_names", "feature_medians", "urgency_classes", "feature_extractor"}
    if not isinstance(saved, dict) or not required.issubset(saved):
        raise ValueError("Invalid binary model bundle. Run NIH_model_eda.ipynb again.")
    if list(saved["urgency_classes"]) != TIER_ORDER:
        raise ValueError("Expected Routine Review and Urgent Review classes.")
    expected = FEATURE_SETS.get(saved["feature_extractor"])
    if expected is None or list(saved["feature_names"]) != expected or saved.get("pretrained_weights") != WEIGHTS:
        raise ValueError("This dashboard requires the CheXpert DenseNet candidate bundle.")
    if len(saved["feature_medians"]) != len(expected):
        raise ValueError("Feature medians do not match the saved model.")
    for key in ("dt_model", "rf_model"):
        if list(saved[key].classes_) != [0, 1] or saved[key].n_features_in_ != len(expected):
            raise ValueError(f"Invalid class or feature schema for {key}.")
        threshold = float(saved.get("decision_thresholds", {}).get(key, -1))
        if not 0 <= threshold <= 1:
            raise ValueError(f"Missing or invalid decision threshold for {key}.")
    content = Path(path).read_bytes()
    blob = hashlib.sha1(f"blob {len(content)}\0".encode() + content).hexdigest()
    saved["verified_expert_evaluation"] = blob == EVALUATED_MODEL_BLOB
    return saved


def format_performance(rows):
    return [
        {"Model": row["Model"], **{metric: f"{row[metric]:.2%}" for metric in PERFORMANCE_METRICS}}
        for row in rows
    ]


def check_image_quality(image: Image.Image) -> list[str]:
    warnings = []
    w, h = image.size
    if min(w, h) < 64:
        warnings.append(f"Low resolution ({w}x{h}px); fine thoracic details may be lost.")
    ratio = max(w / max(h, 1), h / max(w, 1))
    if ratio > 2.2:
        warnings.append(f"Unusual aspect ratio ({w}:{h}); verify full chest field is visible.")
    gray_arr = np.asarray(image.convert("L"), dtype=np.float32) / 255.0
    if float(np.std(gray_arr)) < 0.03:
        warnings.append("Near-uniform pixel contrast detected; check if scan is blank or corrupted.")
    return warnings


@st.cache_resource
def load_densenet_extractor():
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
    return load_densenet(device), device


def build_input(
    image: Image.Image,
    patient_age: float,
    patient_gender: str,
    position: str,
    findings: list[str],
    names: list[str],
    include_findings: bool,
    medians: np.ndarray | None = None,
) -> np.ndarray:
    net, device = load_densenet_extractor()
    extracted = extract_features(net, [image], device)[0]
    values = [float(patient_age), {"M": 1.0, "F": 0.0}.get(patient_gender, -1.0), {"PA": 1.0, "AP": 0.0}.get(position, -1.0)]
    row = np.concatenate([values, extracted]).astype(np.float32)
    return row[:len(names)].reshape(1, -1)


def aligned_model_probs(model, x_vec: np.ndarray, urgency_classes: list[str]) -> dict[str, float]:
    probs = {str(c): 0.0 for c in urgency_classes}
    if not hasattr(model, "predict_proba"):
        pred = model.predict(x_vec)[0]
        pred_name = str(urgency_classes[int(pred)]) if isinstance(pred, (np.integer, int)) else str(pred)
        probs[pred_name] = 1.0
        return probs

    p_arr = model.predict_proba(x_vec)[0]
    classes_attr = getattr(model, "classes_", list(range(len(urgency_classes))))
    for col_idx, cls_val in enumerate(classes_attr):
        if col_idx >= len(p_arr):
            continue
        if isinstance(cls_val, (np.integer, int)) and 0 <= int(cls_val) < len(urgency_classes):
            probs[str(urgency_classes[int(cls_val)])] = float(p_arr[col_idx])
        elif str(cls_val) in probs:
            probs[str(cls_val)] = float(p_arr[col_idx])
    return probs


def predict_tier_from_probs(probs: dict[str, float], threshold: float = 0.5) -> str:
    return "Urgent Review" if probs["Urgent Review"] >= threshold else "Routine Review"


def format_comparison(val: float, threshold: float) -> str:
    direction = "<=" if val <= threshold else ">"
    for decimals in (2, 4, 6):
        if f"{val:.{decimals}f}" != f"{threshold:.{decimals}f}":
            return f"{val:.{decimals}f} {direction} {threshold:.{decimals}f}"
    return f"{val:.6g} {direction} {threshold:.6g}"


def analyze_decision_path(model, input_values, feature_names, urgency_classes, predicted_urgency):
    urgent_indices = [i for i, c in enumerate(urgency_classes) if str(c) in {"Urgent Review"}]
    path_steps = []
    leaf_samples = 1
    pixel_scores = {}

    if hasattr(model, "tree_") and hasattr(model, "decision_path"):
        tree = model.tree_
        node_indicator = model.decision_path(input_values)
        path_nodes = node_indicator.indices[node_indicator.indptr[0]: node_indicator.indptr[1]]
        leaf_node = int(path_nodes[-1])
        leaf_samples = int(tree.n_node_samples[leaf_node])

        contributions = {}
        for pos in range(len(path_nodes) - 1):
            curr_node = int(path_nodes[pos])
            next_node = int(path_nodes[pos + 1])
            feat_idx = int(tree.feature[curr_node])
            if feat_idx < 0 or feat_idx >= len(feature_names):
                continue

            fname = feature_names[feat_idx]
            threshold = float(tree.threshold[curr_node])
            val = float(input_values[0, feat_idx])
            path_steps.append(f"{fname.replace('_', ' ')} ({format_comparison(val, threshold)})")

            if urgent_indices:
                curr_vals = tree.value[curr_node][0]
                next_vals = tree.value[next_node][0]
                curr_p = float(np.sum(curr_vals[urgent_indices]) / max(np.sum(curr_vals), 1e-9))
                next_p = float(np.sum(next_vals[urgent_indices]) / max(np.sum(next_vals), 1e-9))
                delta = next_p - curr_p
            else:
                delta = float(model.feature_importances_[feat_idx]) if hasattr(model, "feature_importances_") else 0.0

            contributions[fname] = contributions.get(fname, 0.0) + delta
            if fname.startswith("Pixel_"):
                pixel_scores[fname] = contributions[fname]

        if contributions:
            sorted_items = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
            factors = [
                {"feature": k.replace("_", " "), "raw_name": k, "score": float(v)}
                for k, v in sorted_items
            ]
            return factors, path_steps, leaf_samples, pixel_scores

    return [], path_steps, leaf_samples, pixel_scores


def analyze_posthoc_local(model, input_values, feature_names, urgency_classes, medians):
    base_probs = aligned_model_probs(model, input_values, urgency_classes)
    p_high_orig = base_probs["Urgent Review"]

    baseline = medians if medians is not None and len(medians) == len(feature_names) else np.zeros(len(feature_names), dtype=np.float32)
    n_feats = len(feature_names)
    perturbed = np.repeat(input_values, n_feats, axis=0)
    for idx in range(n_feats):
        perturbed[idx, idx] = float(baseline[idx])

    raw_probs = model.predict_proba(perturbed)
    classes_attr = list(getattr(model, "classes_", list(range(len(urgency_classes)))))
    urgent_cols = [
        col for col, cls_val in enumerate(classes_attr)
        if (isinstance(cls_val, (np.integer, int)) and urgency_classes[int(cls_val)] in {"Urgent Review"})
        or str(cls_val) in {"Urgent Review"}
    ]
    p_high_pert = np.sum(raw_probs[:, urgent_cols], axis=1) if urgent_cols else np.zeros(n_feats)

    all_contribs = []
    pixel_scores = {}
    for idx, fname in enumerate(feature_names):
        delta = float(p_high_orig - p_high_pert[idx])
        if fname.startswith("Pixel_") and abs(delta) > 0:
            pixel_scores[fname] = delta
        all_contribs.append({"feature": fname.replace("_", " "), "raw_name": fname, "score": delta})

    all_contribs.sort(key=lambda item: abs(item["score"]), reverse=True)
    top_factors = [c for c in all_contribs if abs(c["score"]) > 1e-6][:6] or all_contribs[:6]
    steps = [f"{f['feature']} ({f['score']:+.3f} ΔP(urgent))" for f in top_factors[:4]]
    n_trees = int(getattr(model, "n_estimators", 1))
    return top_factors, steps, n_trees, pixel_scores


def explain_case(model, input_values, feature_names, urgency_classes, predicted_urgency, medians):
    if hasattr(model, "tree_") and hasattr(model, "decision_path"):
        return analyze_decision_path(model, input_values, feature_names, urgency_classes, predicted_urgency)
    if hasattr(model, "predict_proba"):
        return analyze_posthoc_local(model, input_values, feature_names, urgency_classes, medians)
    return analyze_decision_path(model, input_values, feature_names, urgency_classes, predicted_urgency)


def compute_local_stability(model, input_values, feature_names, urgency_classes, predicted_urgency, medians, base_factors):
    pixel_indices = [i for i, name in enumerate(feature_names) if name.startswith(("Pixel_", "CNN_")) or name in SCORE_NAMES]
    if not pixel_indices or not base_factors:
        return None
    rng = np.random.default_rng(42)
    noisy = input_values.copy()
    noisy[0, pixel_indices] += rng.normal(0.0, 0.01, size=len(pixel_indices)).astype(np.float32)
    score_indices = [i for i, name in enumerate(feature_names) if name in SCORE_NAMES]
    noisy[0, score_indices] = np.clip(noisy[0, score_indices], 0, 1)
    noisy_factors, _, _, _ = explain_case(model, noisy, feature_names, urgency_classes, predicted_urgency, medians)
    set_a = {f["raw_name"] for f in base_factors[:3]}
    set_b = {f["raw_name"] for f in noisy_factors[:3]}
    return float(len(set_a & set_b) / max(len(set_a | set_b), 1))


def detect_misleading_conflicts(
    urgency,
    findings,
    factors,
    confidence,
    n_samples,
    is_tree,
    is_leak_free,
    quality_warnings,
    stability_score,
    disagreement_note,
    urgency_mapping,
):
    conflicts = []
    high_acuity_findings = {
        k for k, v in urgency_mapping.items() if v in {"Urgent Review"}
    }
    supplied_high = [f.replace("_", " ") for f in findings if f in high_acuity_findings]

    if urgency in {"Routine Review"} and supplied_high:
        conflicts.append(
            f"<b>Clinical context vs. model tier conflict:</b> Clinician context notes <i>{', '.join(supplied_high)}</i>, "
            f"yet the model predicted <b>{urgency}</b>. Do not rely on the lower model tier to dismiss acute findings."
        )

    toward_factors = [f["feature"] for f in factors[:3] if f["score"] > 0.01]
    if urgency == "Routine Review" and toward_factors:
        conflicts.append(
            f"<b>Directional conflict:</b> Top factor(s) <i>{', '.join(toward_factors)}</i> push toward Urgent Review, "
            "even though the overall prediction resolved to <b>Routine Review</b>."
        )

    if is_tree and confidence >= 0.99 and n_samples < 40:
        conflicts.append(
            f"<b>Small-leaf overconfidence:</b> Leaf class score is {confidence * 100:.0f}% based on only {n_samples} training cases."
        )

    if stability_score is not None and stability_score < 0.67:
        conflicts.append(
            f"<b>Unstable local attribution ({stability_score * 100:.0f}% overlap):</b> "
            "Top contributing factors shift under small feature-space perturbations (<code>σ = 0.01</code>); treat rankings cautiously."
        )

    if disagreement_note:
        conflicts.append(f"<b>Model disagreement:</b> {disagreement_note}")

    if quality_warnings:
        conflicts.append(f"<b>Input quality caveat:</b> {'; '.join(quality_warnings)}")

    if not is_leak_free:
        conflicts.append(
            "<b>Legacy checkpoint target-leakage warning:</b> This <code>.pkl</code> file includes finding checkboxes inside <code>X</code>, "
            "so predictions can ignore X-ray pixels when findings are left unchecked. Re-run <code>NIH_model_eda.ipynb</code> to generate the leak-free model."
        )


    conflicts.append(
        "<b>Image-derived features & proxy labels:</b> CheXpert DenseNet scores are uncalibrated image-derived signals, not confirmed findings; pooled CNN dimensions, when used, are abstract visual features, and NIH ChestX-ray14 labels are rule-derived proxies rather than radiologist urgency grades."
    )
    return conflicts


def audit_log_to_csv(entries):
    buf = StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["timestamp", "case_id", "model_variant", "model_prediction", "clinician_action", "final_tier", "reason"],
    )
    writer.writeheader()
    for row in entries:
        writer.writerow(row)
    return buf.getvalue()


for key, default in {
    "analysis_result": None,
    "active_tab": "Triage Dashboard",
    "audience": "Clinician",
    "show_overlay": True,
    "toast_dismissed": False,
    "audit_log": [],
    "uploaded_image": None,
    "last_file_key": None,
    "last_model_label": None,
    "input_values": None,
    "quality_warnings": [],
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

saved_data = None
model_error = None
if MODEL_PATH.exists():
    try:
        saved_data = load_saved_model(str(MODEL_PATH), MODEL_PATH.stat().st_mtime_ns)
    except Exception as error:
        model_error = str(error)

model_registry = {}
if saved_data is not None:
    base_feats = list(saved_data["feature_names"])
    base_medians = np.asarray(saved_data["feature_medians"], dtype=np.float32) if "feature_medians" in saved_data else None
    base_classes = list(saved_data["urgency_classes"])
    base_mapping = dict(saved_data.get("urgency_mapping", DEFAULT_URGENCY_MAPPING))
    base_eval = saved_data.get("eval_summary")
    thresholds = saved_data.get("decision_thresholds", {})
    for lbl, m_key in [
        ("Decision Tree (Inherently Interpretable)", "dt_model"),
        ("Random Forest (Post-Hoc Local)", "rf_model"),
    ]:
        if m_key in saved_data:
            model_registry[lbl] = {
                "model": saved_data[m_key],
                "threshold": float(thresholds.get(m_key, 0.5)),
                "feature_names": base_feats,
                "medians": base_medians,
                "urgency_classes": base_classes,
                "urgency_mapping": base_mapping,
                "is_leak_free": True,
                "eval_summary": base_eval,
            }
    if not model_registry:
        base_m = saved_data["model"]
        model_registry[f"{type(base_m).__name__} (Saved Model)"] = {
            "model": base_m,
            "threshold": float(thresholds.get("dt_model" if hasattr(base_m, "tree_") else "rf_model", 0.5)),
            "feature_names": base_feats,
            "medians": base_medians,
            "urgency_classes": base_classes,
            "urgency_mapping": base_mapping,
            "is_leak_free": True,
            "eval_summary": base_eval,
        }

st.markdown(render_topbar_html(), unsafe_allow_html=True)
st.caption("Academic prototype — not a validated clinical triage tool.")

nav_c1, nav_c2, _ = st.columns([1.2, 1.4, 3.0], gap="small")
with nav_c1:
    if st.button(
        "Triage Dashboard",
        key="nav_triage",
        type="primary" if st.session_state.active_tab == "Triage Dashboard" else "secondary",
        use_container_width=True,
    ):
        st.session_state.active_tab = "Triage Dashboard"
        st.rerun()
with nav_c2:
    if st.button(
        "Explainability & Report",
        key="nav_report",
        type="primary" if st.session_state.active_tab == "Explainability & Report" else "secondary",
        use_container_width=True,
    ):
        st.session_state.active_tab = "Explainability & Report"
        st.rerun()

tab_key = st.session_state.active_tab

if tab_key == "Triage Dashboard":
    left_col, right_col = st.columns([0.45, 0.55], gap="large")

    with left_col:
        current_img = st.session_state.uploaded_image
        result = st.session_state.analysis_result

        def clear_upload():
            if st.session_state.get("case_upload") is None:
                for key in ("uploaded_image", "analysis_result", "input_values", "last_file_key"):
                    st.session_state[key] = None
                st.session_state.quality_warnings = []

        uploaded_file = st.file_uploader(
            "Upload Chest X-ray (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
            key="case_upload",
            on_change=clear_upload,
        )
        if uploaded_file is not None:
            file_key = hashlib.sha256(uploaded_file.getvalue()).hexdigest()
            if st.session_state.last_file_key != file_key:
                st.session_state.analysis_result = None
                st.session_state.input_values = None
                st.session_state.last_file_key = file_key
                result = None
            try:
                img = Image.open(uploaded_file).convert("RGB")
                st.session_state.uploaded_image = img
                st.session_state.quality_warnings = check_image_quality(img)
                current_img = img
            except Exception:
                st.session_state.uploaded_image = None
                st.session_state.analysis_result = None
                st.session_state.quality_warnings = []
                st.session_state.input_values = None
                current_img = None
                result = None
                st.info("The uploaded file is not a valid image.")

        model_options = list(model_registry.keys()) if model_registry else ["Unavailable"]
        selected_model_label = st.selectbox(
            "Model & Explanation Mode",
            options=model_options,
            disabled=not bool(model_registry),
            key="selected_model_label",
        )
        if st.session_state.last_model_label is not None and st.session_state.last_model_label != selected_model_label:
            st.session_state.analysis_result = None
            result = None
        st.session_state.last_model_label = selected_model_label
        active_entry = model_registry.get(selected_model_label)
        active_is_leak_free = bool(active_entry["is_leak_free"]) if active_entry else False
        active_feature_names = active_entry["feature_names"] if active_entry else []
        active_medians = active_entry["medians"] if active_entry else None
        active_classes = active_entry["urgency_classes"] if active_entry else TIER_ORDER
        active_mapping = active_entry["urgency_mapping"] if active_entry else DEFAULT_URGENCY_MAPPING

        if current_img is not None:
            preview_model_obj = (
                result["model_obj"]
                if (result and "model_obj" in result)
                else (active_entry["model"] if active_entry else None)
            )
            preview_feats = (
                result["feature_names"]
                if (result and "feature_names" in result)
                else active_feature_names
            )
            local_pix = result.get("pixel_scores") if result else None
            has_pixel_features = any(n.startswith("Pixel_") for n in preview_feats)
            if has_pixel_features and preview_model_obj is not None and st.session_state.show_overlay:
                display_img = build_attention_overlay(
                    current_img,
                    preview_model_obj,
                    preview_feats,
                    st.session_state.input_values if (result and len(preview_feats) == len(active_feature_names)) else None,
                    local_pixel_scores=local_pix,
                )
            else:
                display_img = current_img

            st.markdown(render_hero_xray_html(display_img), unsafe_allow_html=True)
            if has_pixel_features:
                st.toggle("Show attention overlay", key="show_overlay")
        else:
            st.markdown(render_hero_xray_html(None), unsafe_allow_html=True)

        if st.session_state.quality_warnings:
            st.info("Input Quality Flag: " + " ".join(st.session_state.quality_warnings))

        for key, default in {"case_age": 45, "case_gender": "M", "case_view": "PA", "case_findings": []}.items():
            if key not in st.session_state:
                st.session_state[key] = default

        m1, m2, m3 = st.columns(3, gap="small")
        with m1:
            age = st.number_input("Age", min_value=0, max_value=120, key="case_age")
        with m2:
            gender = st.selectbox("Gender", ["M", "F"], key="case_gender", format_func=lambda v: "Male" if v == "M" else "Female")
        with m3:
            view_position = st.selectbox("View", ["PA", "AP"], key="case_view")

        active_legacy_findings = [f for f in ALL_NIH_FINDINGS if f in active_feature_names]
        findings_label = (
            "Clinical Context Findings (Conflict Audit Only — NOT Model Inputs)"
            if active_is_leak_free
            else "Supplied Radiological Findings (Legacy Model Inputs)"
        )
        selected_findings = st.multiselect(
            findings_label,
            key="case_findings",
            options=ALL_NIH_FINDINGS if active_is_leak_free else active_legacy_findings,
            format_func=lambda v: v.replace("_", " "),
            help=(
                "Used solely to check whether the image and metadata prediction contradicts clinician observations."
                if active_is_leak_free
                else "Legacy model reads these flags directly as predictive features."
            ),
        )

        if not model_registry:
            st.error(f"Model unavailable: {model_error or 'Run NIH_model_eda.ipynb to generate models/urgency_model_eda_candidate.pkl.'}")

        if result and (result["age"], result["gender"], result["view_position"], result["findings"]) != (age, gender, view_position, list(selected_findings)):
            st.session_state.analysis_result = None
            st.session_state.input_values = None

        if st.button("Analyse Case", type="primary", use_container_width=True, disabled=not bool(model_registry)):
            if st.session_state.uploaded_image is None:
                st.info("Please upload a valid chest X-ray image first.")
            else:
                try:
                    active_model = active_entry["model"]
                    x_vec = build_input(
                        st.session_state.uploaded_image,
                        age,
                        gender,
                        view_position,
                        selected_findings,
                        active_feature_names,
                        include_findings=not active_is_leak_free,
                        medians=active_medians,
                    )
                    expected = getattr(active_model, "n_features_in_", x_vec.shape[1])
                    if x_vec.shape[1] != expected:
                        raise ValueError(f"Model expects {expected} features, prepared {x_vec.shape[1]}.")

                    probs = aligned_model_probs(active_model, x_vec, active_classes)
                    urgency = predict_tier_from_probs(probs, active_entry["threshold"])
                    confidence = probs.get(urgency, 0.5)
                    is_tree = hasattr(active_model, "tree_") and hasattr(active_model, "decision_path")

                    factors, path_steps, sample_stat, pixel_scores = explain_case(
                        active_model, x_vec, active_feature_names, active_classes, urgency, active_medians
                    )
                    stability_score = compute_local_stability(
                        active_model, x_vec, active_feature_names, active_classes, urgency, active_medians, factors
                    )

                    disagreement_note = None
                    peer_predictions = {}
                    for m_lbl, m_meta in model_registry.items():
                        if len(m_meta["feature_names"]) == len(active_feature_names) and m_meta["is_leak_free"] == active_is_leak_free:
                            p_probs = aligned_model_probs(m_meta["model"], x_vec, m_meta["urgency_classes"])
                            peer_predictions[m_lbl] = predict_tier_from_probs(p_probs, m_meta["threshold"])
                    if len(set(peer_predictions.values())) > 1:
                        summary_str = "; ".join(f"{k.split(' (')[0]} -> {v}" for k, v in peer_predictions.items())
                        disagreement_note = f"Inherently interpretable vs. ensemble models disagree ({summary_str})."

                    q_warnings = list(st.session_state.quality_warnings)
                    conflicts = detect_misleading_conflicts(
                        urgency=urgency,
                        findings=selected_findings,
                        factors=factors,
                        confidence=confidence,
                        n_samples=sample_stat,
                        is_tree=is_tree,
                        is_leak_free=active_is_leak_free,
                        quality_warnings=q_warnings,
                        stability_score=stability_score,
                        disagreement_note=disagreement_note,
                        urgency_mapping=active_mapping,
                    )

                    st.session_state.input_values = x_vec
                    st.session_state.analysis_result = {
                        "case_id": f"CASE-{len(st.session_state.audit_log) + 1:03d}",
                        "urgency": urgency,
                        "probabilities": probs,
                        "confidence": confidence,
                        "decision_threshold": active_entry["threshold"],
                        "n_samples": sample_stat,
                        "is_tree": is_tree,
                        "is_leak_free": active_is_leak_free,
                        "path_steps": path_steps,
                        "age": age,
                        "gender": gender,
                        "view_position": view_position,
                        "findings": list(selected_findings),
                        "factors": factors,
                        "pixel_scores": pixel_scores,
                        "stability_score": stability_score,
                        "quality_warnings": q_warnings,
                        "disagreement_note": disagreement_note,
                        "peer_predictions": peer_predictions,
                        "conflicts": conflicts,
                        "conflicts_count": len(conflicts),
                        "model_label": selected_model_label,
                        "model_name": type(active_model).__name__,
                        "model_obj": active_model,
                        "feature_names": active_feature_names,
                        "decision": None,
                    }
                    st.rerun()
                except Exception as error:
                    st.info("Prediction could not be generated.")
                    st.exception(error)

    with right_col:
        result = st.session_state.analysis_result
        if result is None:
            st.markdown(render_tier_header_html("Awaiting X-ray"), unsafe_allow_html=True)
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-label">Explainable Diagnosis Assistant</div>
                    <p style="font-size:0.9rem;color:#1F2A24;margin:0 0 10px 0;">
                        Upload a chest radiograph on the left, verify metadata, and click <b>Analyse Case</b> to inspect:
                    </p>
                    <ul style="font-size:0.85rem;color:#4E5D55;margin:0;padding-left:18px;line-height:1.6;">
                        <li><b>Urgency Tier & Confidence:</b> Proxy urgency tier with class-weighted leaf score or ensemble model score.</li>
                        <li><b>Model Comparison:</b> Switch between Decision Tree (rule path) and Random Forest (post-hoc local explanation).</li>
                        <li><b>Clinician Explanation:</b> Decision path or local perturbation rationale with patient context.</li>
                        <li><b>Uncertainty & Conflict Checks:</b> Stability under feature-space perturbations, input quality warnings, and when explanations can mislead.</li>
                    </ul>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            urgency = result["urgency"]
            st.markdown(render_tier_header_html(urgency), unsafe_allow_html=True)
            st.markdown(
                render_hero_metric_html(
                    urgency,
                    result["confidence"],
                    result["n_samples"],
                    TIER_INSIGHTS.get(urgency, ""),
                    confidence_label="Leaf Class Score" if result["is_tree"] else "Model Score",
                    sample_note=(
                        f"n = {result['n_samples']} training cases"
                        if result["is_tree"]
                        else f"{result['n_samples']} trees (post-hoc local attribution)"
                    ),
                ),
                unsafe_allow_html=True,
            )

            audience = st.radio(
                "Explanation Audience",
                ["Clinician", "Patient", "Regulator"],
                horizontal=True,
                key="audience",
            )

            if audience == "Clinician":
                f_list = ", ".join(f.replace("_", " ") for f in result["findings"]) or "None noted"
                path_str = " → ".join(result["path_steps"]) if result["path_steps"] else "No split conditions"
                path_heading = (
                    f"Decision Path ({result['n_samples']} leaf samples)"
                    if result["is_tree"]
                    else f"Top Post-Hoc Local Perturbations ({result['n_samples']} trees)"
                )
                aud_html = (
                    f"<b>Technical Rationale ({result['model_name']}):</b> {result['age']}y "
                    f"{'Male' if result['gender']=='M' else 'Female'} ({result['view_position']} view), "
                    f"context findings: <i>{f_list}</i> · Urgent score threshold: {result.get('decision_threshold', 0.5):.2f}.<br>"
                    f"<b>{path_heading}:</b> <code>{escape(path_str)}</code>"
                )
            elif audience == "Patient":
                if urgency == "Urgent Review":
                    patient_msg = (
                        "This prototype flagged your chest X-ray for <b>Urgent Review</b>, meaning a doctor should "
                        "take a closer look sooner than a standard wait."
                    )
                else:
                    patient_msg = (
                        "This prototype placed your chest X-ray in <b>Routine Review</b>, meaning it did not flag "
                        "patterns for an expedited review. This does <b>not</b> confirm that your scan is normal or that you are healthy."
                    )
                aud_html = (
                    f"{patient_msg}<br><br>"
                    "<b>Important:</b> This result is not a medical diagnosis. Your doctor will review your X-ray "
                    "alongside your symptoms and medical history to make the final care decision."
                )
            else:
                eval_sum = (active_entry or {}).get("eval_summary") or {}
                eval_key = "decision_tree_validation" if result["is_tree"] else "random_forest_validation"
                m_vals = eval_sum.get(eval_key, {})
                if m_vals:
                    metrics_str = (
                        f"Accuracy {m_vals.get('Accuracy', 0.0) * 100:.2f}%, "
                        f"Precision {m_vals.get('Precision', 0.0) * 100:.2f}%, "
                        f"Recall {m_vals.get('Recall', 0.0) * 100:.2f}%, "
                        f"F1-score {m_vals.get('F1-score', 0.0) * 100:.2f}%"
                    )
                else:
                    metrics_str = "Saved evaluation metrics unavailable"
                val_n = eval_sum.get("val_sample_size", "N/A")
                train_n = eval_sum.get("train_sample_size", "N/A")
                exp_method = (
                    "Inherently interpretable rule path"
                    if result["is_tree"]
                    else "Post-hoc local baseline perturbation"
                )
                stab_str = (
                    f"{result['stability_score'] * 100:.0f}%"
                    if result.get("stability_score") is not None
                    else "N/A"
                )
                n_audit = len(st.session_state.audit_log)
                n_overrides = sum(1 for x in st.session_state.audit_log if x["clinician_action"] == "Override")
                aud_html = (
                    f"<b>Model & Governance:</b> Classifier <code>{result['model_name']}</code> | "
                    f"Dataset: NIH ChestX-ray14 (train n={train_n}, validation n={val_n}) | "
                    f"Features: {len(result['feature_names'])} | Threshold: {result.get('decision_threshold', 0.5):.2f} | "
                    f"Explanation: {exp_method}.<br>"
                    f"<b>Saved Validation Metrics ({eval_key.replace('_', ' ')}):</b> {metrics_str}.<br>"
                    f"<b>Stability & Audit:</b> Local stability {stab_str} | Session log: {n_audit} action(s), {n_overrides} override(s).<br>"
                    f"<b>Limitations:</b> Trained on rule-derived proxy urgency labels (not clinical urgency). "
                    f"Academic prototype only — not clinically validated."
                )

            st.markdown(
                f'<div class="glass-card" style="padding:14px 16px;"><div class="section-label">{audience} Explanation</div>'
                f'<div style="font-size:0.85rem;color:#1F2A24;line-height:1.5;">{aud_html}</div></div>',
                unsafe_allow_html=True,
            )

            st.markdown('<div class="section-label">Top Contributing Factors</div>', unsafe_allow_html=True)
            top_three = result["factors"][:3]
            if top_three:
                max_abs = max(abs(f["score"]) for f in top_three) or 1.0
                k_cols = st.columns(len(top_three), gap="small")
                for idx, item in enumerate(top_three):
                    with k_cols[idx]:
                        st.markdown(render_factor_tile_html(item, max_abs), unsafe_allow_html=True)
            else:
                st.info("No local factor attributions available.")

            st.markdown(
                render_uncertainty_card_html(
                    result["confidence"],
                    result["n_samples"],
                    is_tree=result["is_tree"],
                    quality_warnings=result["quality_warnings"],
                    stability_score=result["stability_score"],
                ),
                unsafe_allow_html=True,
            )

            st.markdown(render_mislead_card_html(result["conflicts"]), unsafe_allow_html=True)

            st.markdown('<div class="section-label">Clinician Review & Accountability</div>', unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3, gap="small")
            with b1:
                if st.button("Accept Prediction", type="primary", use_container_width=True):
                    st.session_state.audit_log.append({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "case_id": result["case_id"],
                        "model_variant": result["model_name"],
                        "model_prediction": urgency,
                        "clinician_action": "Accept",
                        "final_tier": urgency,
                        "reason": "Clinician accepted model urgency tier.",
                    })
                    result["decision"] = f"Accepted ({urgency})"

            with b2:
                with st.popover("Override with Reason", use_container_width=True):
                    target_tier = st.selectbox("Target Urgency Tier", TIER_ORDER, index=TIER_ORDER.index(urgency) if urgency in TIER_ORDER else 0)
                    reason_cat = st.selectbox(
                        "Primary Reason",
                        [
                            "Radiographic finding missed by model",
                            "Proxy label mismatch with clinical presentation",
                            "Artifact / AP projection bias",
                            "Unstable explanation or model disagreement",
                            "Other clinical judgment",
                        ],
                    )
                    reason_note = st.text_input("Clinical Note", placeholder="Optional details...")
                    if st.button("Confirm Override", type="primary", use_container_width=True):
                        full_reason = f"{reason_cat}: {reason_note}".strip(": ")
                        st.session_state.audit_log.append({
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                            "case_id": result["case_id"],
                            "model_variant": result["model_name"],
                            "model_prediction": urgency,
                            "clinician_action": "Override",
                            "final_tier": target_tier,
                            "reason": full_reason,
                        })
                        result["decision"] = f"Overridden to {target_tier}"
                        st.rerun()

            with b3:
                if st.button("Request Second Read", use_container_width=True):
                    st.session_state.audit_log.append({
                        "timestamp": datetime.now().strftime("%H:%M:%S"),
                        "case_id": result["case_id"],
                        "model_variant": result["model_name"],
                        "model_prediction": urgency,
                        "clinician_action": "Second Read",
                        "final_tier": "Pending Review",
                        "reason": "Clinician requested second read.",
                    })
                    result["decision"] = "Second Read Requested"

            if result.get("decision"):
                st.info(f"Recorded: **{result['decision']}**")

            with st.expander(f"Audit Log ({len(st.session_state.audit_log)} entries)", expanded=False):
                if st.session_state.audit_log:
                    st.dataframe(st.session_state.audit_log, use_container_width=True, hide_index=True)
                    st.download_button(
                        "Download Audit Log (CSV)",
                        data=audit_log_to_csv(st.session_state.audit_log),
                        file_name="meditriage_audit_log.csv",
                        mime="text/csv",
                    )
                else:
                    st.caption("No clinician actions logged yet.")

elif tab_key == "Explainability & Report":
    for key in ("case_age", "case_gender", "case_view", "case_findings"):
        if key in st.session_state:
            st.session_state[key] = st.session_state[key]
    st.markdown('<div class="tier-title" style="margin-bottom:12px;">Explainability & Case Report</div>', unsafe_allow_html=True)
    if saved_data is not None:
        summary = saved_data.get("eval_summary", {})
        if saved_data.get("verified_expert_evaluation"):
            st.markdown('<div class="section-label">Model Performance — Expert-Label Evaluation</div>', unsafe_allow_html=True)
            st.dataframe(format_performance(EXPERT_RESULTS), use_container_width=True, hide_index=True)
            st.caption("810 previously evaluated PA chest X-rays · Radiologist-reviewed findings mapped to urgency proxies, not clinical urgency labels. Precision, recall and F1 refer to Urgent Review.")
            with st.expander("Original NIH labels — same 810 images"):
                st.dataframe(format_performance(ORIGINAL_RESULTS), use_container_width=True, hide_index=True)
        else:
            st.info("Expert-label results are not displayed because the loaded checkpoint differs from the evaluated model. Re-evaluate this checkpoint before reporting expert scores.")

        validation_rows = []
        for label, key in (("Decision Tree", "decision_tree_validation"), ("Random Forest", "random_forest_validation")):
            scores = summary.get(key, {})
            if all(metric in scores for metric in PERFORMANCE_METRICS):
                validation_rows.append({"Model": label, **scores})
        if validation_rows:
            with st.expander("Validation performance — original NIH labels"):
                st.dataframe(format_performance(validation_rows), use_container_width=True, hide_index=True)
                st.caption(f"Validation images: {summary.get('val_sample_size', 'N/A')} · Original finding-based proxy labels.")
    result = st.session_state.analysis_result
    if result is None:
        st.info("Run an analysis in the **Triage Dashboard** tab first to populate the full explainability report.")
    else:
        c1, c2 = st.columns(2, gap="large")
        with c1:
            stab_txt = f"{result['stability_score']*100:.0f}%" if result["stability_score"] is not None else "N/A"
            peer_html = ""
            if len(result["peer_predictions"]) > 1:
                peer_str = " | ".join(f"{k.split(' (')[0]}: <b>{v}</b>" for k, v in result["peer_predictions"].items())
                peer_html = f"<p><b>Model Comparison:</b> {peer_str}</p>"
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="section-label">Case Summary</div>
                    <p><b>Case ID:</b> {result['case_id']}</p>
                    <p><b>Active Model:</b> {result['model_label']}</p>
                    <p><b>Predicted Tier:</b> {result['urgency']}</p>
                    <p><b>Confidence / Purity:</b> {result['confidence']*100:.1f}%</p>
                    <p><b>Feature-space Stability (σ=0.01):</b> {stab_txt}</p>
                    <p><b>Patient:</b> {result['age']}y {'Male' if result['gender']=='M' else 'Female'} · {result['view_position']}</p>
                    <p><b>Context Findings:</b> {', '.join(f.replace('_',' ') for f in result['findings']) or 'None'}</p>
                    {peer_html}
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown('<div class="glass-card"><div class="section-label">Local Factor Contributions</div>', unsafe_allow_html=True)
            st.dataframe(
                [{"Factor": f["feature"], "Signed Contribution": round(f["score"], 4)} for f in result["factors"]],
                use_container_width=True,
                hide_index=True,
            )
            st.markdown("</div>", unsafe_allow_html=True)

