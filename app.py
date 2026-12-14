import csv
from datetime import datetime
from io import StringIO
from pathlib import Path

import joblib
import numpy as np
import streamlit as st
from PIL import Image

from ui.components import (
    TIER_COLORS,
    TIER_ORDER,
    render_empty_hero_html,
    render_factor_tile_html,
    render_hero_metric_html,
    render_hero_xray_html,
    render_icon_rail_html,
    render_mislead_card_html,
    render_tier_header_html,
    render_topbar_html,
    render_uncertainty_card_html,
)
from ui.heatmap import build_attention_overlay
from ui.styles import APP_CSS

st.set_page_config(
    page_title="MediTriage | Explainable Chest X-ray Urgency Assistant",
    page_icon="🩺",
    layout="wide",
    initial_sidebar_state="collapsed",
)

PROJECT_DIR = Path(__file__).resolve().parent
MODEL_PATH = PROJECT_DIR / "models" / "urgency_model.pkl"

TIER_INSIGHTS = {
    "Normal": "No acute urgency signals detected by the proxy model; routine review pathway.",
    "Non-urgent": "Low immediate triage priority; suitable for standard scheduled clinical review.",
    "Urgent": "Elevated proxy urgency; warrants prompt radiological review over routine queue.",
    "Critical": "Highest proxy urgency tier; immediate clinical attention indicated.",
}

st.markdown(APP_CSS, unsafe_allow_html=True)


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


def build_input(image, patient_age, patient_gender, position, findings, names):
    """Build the exact 273-feature vector expected by models/urgency_model.pkl."""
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


def analyze_decision_path(model, input_values, feature_names, urgency_classes, predicted_urgency):
    """Extract signed factor contributions, decision path steps, and leaf sample count."""
    urgent_indices = [i for i, c in enumerate(urgency_classes) if str(c) in {"Urgent", "Critical"}]
    path_steps = []
    leaf_samples = 1

    if hasattr(model, "tree_") and hasattr(model, "decision_path"):
        tree = model.tree_
        node_indicator = model.decision_path(input_values)
        path_nodes = node_indicator.indices[node_indicator.indptr[0]: node_indicator.indptr[1]]
        leaf_node = int(path_nodes[-1])
        leaf_samples = int(np.sum(tree.value[leaf_node][0]))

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
            direction = "<=" if val <= threshold else ">"
            path_steps.append(f"{fname.replace('_', ' ')} ({val:.2f} {direction} {threshold:.2f})")

            if urgent_indices:
                curr_vals = tree.value[curr_node][0]
                next_vals = tree.value[next_node][0]
                curr_p = float(np.sum(curr_vals[urgent_indices]) / max(np.sum(curr_vals), 1e-9))
                next_p = float(np.sum(next_vals[urgent_indices]) / max(np.sum(next_vals), 1e-9))
                delta = next_p - curr_p
            else:
                delta = float(model.feature_importances_[feat_idx]) if hasattr(model, "feature_importances_") else 0.0

            contributions[fname] = contributions.get(fname, 0.0) + delta

        if contributions:
            sorted_items = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
            factors = [
                {"feature": k.replace("_", " "), "raw_name": k, "score": float(v)}
                for k, v in sorted_items
            ]
            return factors, path_steps, leaf_samples

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
        top_indices = [i for i in np.argsort(importances)[::-1] if importances[i] > 0][:6]
        sign = 1.0 if predicted_urgency in {"Urgent", "Critical"} else -1.0
        factors = [
            {"feature": feature_names[i].replace("_", " "), "raw_name": feature_names[i], "score": float(importances[i]) * sign}
            for i in top_indices
        ]
        return factors, path_steps, leaf_samples

    return [], path_steps, leaf_samples


def detect_misleading_conflicts(urgency, findings, factors, leaf_purity, n_samples):
    """Dynamically detect conflicts or caveats that illustrate how explanations can mislead."""
    conflicts = []
    high_acuity_findings = {"Pneumothorax", "Consolidation", "Edema", "Effusion", "Pneumonia", "Mass"}
    supplied_high = [f.replace("_", " ") for f in findings if f in high_acuity_findings]

    if urgency in {"Normal", "Non-urgent"} and supplied_high:
        conflicts.append(
            f"<b>Supplied finding vs. tier conflict:</b> You supplied <i>{', '.join(supplied_high)}</i>, "
            f"yet the model predicted <b>{urgency}</b> because the shallow tree split on other features."
        )

    toward_factors = [f["feature"] for f in factors[:3] if f["score"] > 0.01]
    if urgency == "Normal" and toward_factors:
        conflicts.append(
            f"<b>Directional conflict:</b> Top factor(s) <i>{', '.join(toward_factors)}</i> push toward Urgent, "
            "even though the final leaf resolved to <b>Normal</b>."
        )

    if leaf_purity >= 0.99 and n_samples < 40:
        conflicts.append(
            f"<b>Small-leaf overconfidence:</b> Leaf purity is {leaf_purity * 100:.0f}% based on only {n_samples} training cases."
        )

    conflicts.append(
        "<b>16×16 pixel compression & proxy labels:</b> Downsampling loses fine lesions, and NIH ChestX-ray14 labels are derived proxies rather than radiologist urgency grades."
    )
    return conflicts


def audit_log_to_csv(entries):
    buf = StringIO()
    writer = csv.DictWriter(
        buf,
        fieldnames=["timestamp", "case_id", "model_prediction", "clinician_action", "final_tier", "reason"],
    )
    writer.writeheader()
    for row in entries:
        writer.writerow(row)
    return buf.getvalue()


# Initialize session state
for key, default in {
    "analysis_result": None,
    "active_tab": "📊 Triage Dashboard",
    "audience": "Clinician",
    "show_overlay": True,
    "toast_dismissed": False,
    "audit_log": [],
    "uploaded_image": None,
    "input_values": None,
}.items():
    if key not in st.session_state:
        st.session_state[key] = default

saved_data = None
model_error = None
if MODEL_PATH.exists():
    try:
        saved_data = load_saved_model(str(MODEL_PATH))
    except Exception as error:
        model_error = str(error)

if saved_data is not None:
    feature_names = list(saved_data["feature_names"])
    urgency_classes = list(saved_data["urgency_classes"])
    finding_names = [
        name for name in feature_names
        if name not in {"Patient Age", "Gender", "View Position"} and not name.startswith("Pixel_")
    ]
    model_name = type(saved_data["model"]).__name__
else:
    feature_names = []
    urgency_classes = TIER_ORDER
    finding_names = []
    model_name = "Unavailable"

# Top Bar
st.markdown(render_topbar_html(model_name, saved_data is not None, model_error), unsafe_allow_html=True)

# Centered Pill Navigation
active_tab = st.radio(
    "Primary Navigation",
    ["📊 Triage Dashboard", "📄 Explainability & Report", "🧬 Model & Dataset"],
    horizontal=True,
    label_visibility="collapsed",
    key="active_tab",
)
tab_key = active_tab.split(" ", 1)[1]

# Left Icon Rail + Main Workspace
rail_col, main_col = st.columns([0.055, 0.945], gap="medium")

with rail_col:
    st.markdown(render_icon_rail_html(tab_key), unsafe_allow_html=True)

with main_col:
    if tab_key == "Triage Dashboard":
        hero_col, right_col = st.columns([0.45, 0.55], gap="large")

        with hero_col:
            # Hero X-ray visual or styled empty state
            current_img = st.session_state.uploaded_image
            result = st.session_state.analysis_result

            if current_img is not None:
                if saved_data is not None and st.session_state.show_overlay:
                    display_img = build_attention_overlay(
                        current_img,
                        saved_data["model"],
                        feature_names,
                        st.session_state.input_values,
                    )
                else:
                    display_img = current_img

                show_toast = result is not None and not st.session_state.toast_dismissed
                toast_title = None
                toast_body = None
                if show_toast:
                    purity = result["leaf_purity"]
                    if purity < 0.75 or result["conflicts_count"] > 1:
                        toast_title = f"{result['conflicts_count']} new insights"
                        toast_body = "Boundary uncertainty or factor conflict detected — second read recommended."
                    else:
                        toast_title = "1 new insight"
                        toast_body = f"Triage tier {result['urgency']} ready for clinician verification."

                st.markdown(
                    render_hero_xray_html(display_img, toast_title, toast_body, show_toast),
                    unsafe_allow_html=True,
                )

                ctrl_c1, ctrl_c2, ctrl_c3 = st.columns([0.46, 0.32, 0.22], gap="small")
                with ctrl_c1:
                    st.toggle("Show attention overlay", key="show_overlay")
                if show_toast:
                    with ctrl_c2:
                        if st.button("Request Second Read", key="toast_second_read", type="primary", use_container_width=True):
                            st.session_state.audit_log.append({
                                "timestamp": datetime.now().strftime("%H:%M:%S"),
                                "case_id": result["case_id"],
                                "model_prediction": result["urgency"],
                                "clinician_action": "Second Read",
                                "final_tier": "Pending Review",
                                "reason": "Requested from floating insight alert.",
                            })
                            result["decision"] = "Second Read Requested"
                            st.session_state.toast_dismissed = True
                            st.rerun()
                    with ctrl_c3:
                        if st.button("Dismiss", key="toast_dismiss", use_container_width=True):
                            st.session_state.toast_dismissed = True
                            st.rerun()
            else:
                st.markdown(render_empty_hero_html(), unsafe_allow_html=True)

            # Compact collapsible Case Intake panel
            with st.expander("Case Intake — Upload X-ray, Metadata & Findings", expanded=(current_img is None)):
                uploaded_file = st.file_uploader(
                    "Upload Chest X-ray (PNG, JPG, JPEG)",
                    type=["png", "jpg", "jpeg"],
                )
                if uploaded_file is not None:
                    try:
                        img = Image.open(uploaded_file).convert("RGB")
                        # Guardrail for very large images while keeping aspect ratio
                        if max(img.size) > 1600:
                            img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                        st.session_state.uploaded_image = img
                    except Exception:
                        st.error("The uploaded file is not a valid image.")

                m1, m2, m3 = st.columns(3, gap="small")
                with m1:
                    age = st.number_input("Age", min_value=1, max_value=120, value=45)
                with m2:
                    gender = st.selectbox("Gender", ["M", "F"], format_func=lambda v: "Male" if v == "M" else "Female")
                with m3:
                    view_position = st.selectbox("View", ["PA", "AP"])

                selected_findings = st.multiselect(
                    "Supplied Radiological Findings",
                    options=finding_names,
                    format_func=lambda v: v.replace("_", " "),
                    disabled=not bool(finding_names),
                    help="Findings already supplied for this case; not auto-detected from pixels.",
                )

                if saved_data is None:
                    st.warning("Predictions disabled until models/urgency_model.pkl is available.")

                if st.button("Analyse Case", type="primary", use_container_width=True, disabled=saved_data is None):
                    if st.session_state.uploaded_image is None:
                        st.error("Please upload a valid chest X-ray image first.")
                    else:
                        try:
                            model = saved_data["model"]
                            x_vec = build_input(
                                st.session_state.uploaded_image,
                                age,
                                gender,
                                view_position,
                                selected_findings,
                                feature_names,
                            )
                            expected = getattr(model, "n_features_in_", x_vec.shape[1])
                            if x_vec.shape[1] != expected:
                                raise ValueError(f"Model expects {expected} features, prepared {x_vec.shape[1]}.")

                            pred = model.predict(x_vec)[0]
                            if isinstance(pred, (np.integer, int)):
                                urgency = str(urgency_classes[int(pred)])
                            else:
                                urgency = str(pred)

                            probs = {}
                            if hasattr(model, "predict_proba"):
                                p_arr = model.predict_proba(x_vec)[0]
                                for idx, cname in enumerate(urgency_classes):
                                    if idx < len(p_arr):
                                        probs[str(cname)] = float(p_arr[idx])

                            leaf_purity = probs.get(urgency, 0.5)
                            factors, path_steps, leaf_samples = analyze_decision_path(
                                model, x_vec, feature_names, urgency_classes, urgency
                            )
                            conflicts = detect_misleading_conflicts(
                                urgency, selected_findings, factors, leaf_purity, leaf_samples
                            )

                            st.session_state.input_values = x_vec
                            st.session_state.toast_dismissed = False
                            st.session_state.analysis_result = {
                                "case_id": f"CASE-{len(st.session_state.audit_log) + 1:03d}",
                                "urgency": urgency,
                                "probabilities": probs,
                                "leaf_purity": leaf_purity,
                                "leaf_samples": leaf_samples,
                                "path_steps": path_steps,
                                "age": age,
                                "gender": gender,
                                "view_position": view_position,
                                "findings": list(selected_findings),
                                "factors": factors,
                                "conflicts": conflicts,
                                "conflicts_count": len(conflicts),
                                "model_name": model_name,
                                "decision": None,
                            }
                            st.rerun()
                        except Exception as error:
                            st.error("Prediction could not be generated.")
                            st.exception(error)

        with right_col:
            result = st.session_state.analysis_result
            if result is None:
                st.markdown(render_tier_header_html("Normal"), unsafe_allow_html=True)
                st.markdown(
                    """
                    <div class="glass-card">
                        <div class="section-label">Explainable Diagnosis Assistant</div>
                        <p style="font-size:0.9rem;color:#334155;margin:0 0 10px 0;">
                            Upload a chest radiograph in the Case Intake panel and click <b>Analyse Case</b> to inspect:
                        </p>
                        <ul style="font-size:0.85rem;color:#475569;margin:0;padding-left:18px;line-height:1.6;">
                            <li><b>Hero Urgency Card & Tier Bar:</b> Proxy urgency tier with leaf purity and sample count.</li>
                            <li><b>Audience Switcher:</b> Tailored explanations for <i>Clinician</i>, <i>Patient</i>, and <i>Regulator</i>.</li>
                            <li><b>Key Areas of Concern:</b> Signed factor tiles showing push toward or away from urgent.</li>
                            <li><b>Uncertainty & Conflict Checks:</b> Calibration caveats and when explanations can mislead.</li>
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
                        result["leaf_purity"],
                        result["leaf_samples"],
                        TIER_INSIGHTS.get(urgency, ""),
                    ),
                    unsafe_allow_html=True,
                )

                # Audience tabs (pill style)
                audience = st.radio(
                    "Explanation Audience",
                    ["Clinician", "Patient", "Regulator"],
                    horizontal=True,
                    label_visibility="collapsed",
                    key="audience",
                )

                if audience == "Clinician":
                    f_list = ", ".join(f.replace("_", " ") for f in result["findings"]) or "None supplied"
                    path_str = " → ".join(result["path_steps"]) if result["path_steps"] else "Root leaf"
                    aud_html = (
                        f"<b>Technical Rationale:</b> {result['age']}y {'Male' if result['gender']=='M' else 'Female'} "
                        f"({result['view_position']} view), supplied findings: <i>{f_list}</i>.<br>"
                        f"<b>Decision Path ({result['leaf_samples']} leaf samples):</b> <code>{path_str}</code>"
                    )
                elif audience == "Patient":
                    aud_html = (
                        f"<b>Plain-Language Summary:</b> {TIER_INSIGHTS.get(urgency, '')} "
                        "Your care team will review the X-ray and your symptoms to decide next steps. "
                        "<b>This is not a medical diagnosis.</b>"
                    )
                else:
                    n_overrides = sum(1 for x in st.session_state.audit_log if x["clinician_action"] == "Override")
                    aud_html = (
                        f"<b>Governance & Audit:</b> Model <code>{result['model_name']}</code> | 273 features "
                        f"(14 NIH findings + Age + Gender + View + 16×16 pixels) | Proxy-label training.<br>"
                        f"<b>Intended Use:</b> Academic explainability demonstration. <b>Non-Intended Use:</b> Autonomous clinical triage. "
                        f"<b>Logged Overrides:</b> {n_overrides}."
                    )

                st.markdown(
                    f'<div class="glass-card" style="padding:14px 16px;"><div class="section-label">{audience} Explanation</div>'
                    f'<div style="font-size:0.85rem;color:#0f172a;line-height:1.5;">{aud_html}</div></div>',
                    unsafe_allow_html=True,
                )

                # Key Areas of Concern (3 compact metric tiles)
                st.markdown('<div class="section-label">Key Areas of Concern (Top Contributing Factors)</div>', unsafe_allow_html=True)
                top_three = result["factors"][:3]
                if top_three:
                    max_abs = max(abs(f["score"]) for f in top_three) or 1.0
                    k_cols = st.columns(3, gap="small")
                    for idx, item in enumerate(top_three):
                        with k_cols[idx]:
                            st.markdown(render_factor_tile_html(item, max_abs), unsafe_allow_html=True)
                else:
                    st.info("No local factor attributions available.")

                # Uncertainty card
                st.markdown(
                    render_uncertainty_card_html(result["leaf_purity"], result["leaf_samples"]),
                    unsafe_allow_html=True,
                )

                # Why this explanation could mislead
                st.markdown(render_mislead_card_html(result["conflicts"]), unsafe_allow_html=True)

                # Clinician review and disagreement handling
                st.markdown('<div class="section-label">Clinician Review & Accountability</div>', unsafe_allow_html=True)
                b1, b2, b3 = st.columns(3, gap="small")
                with b1:
                    if st.button("Accept Prediction", type="primary", use_container_width=True):
                        st.session_state.audit_log.append({
                            "timestamp": datetime.now().strftime("%H:%M:%S"),
                            "case_id": result["case_id"],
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
                                "Radiographic finding missed by 16x16 model",
                                "Proxy label mismatch with clinical presentation",
                                "Artifact / AP projection bias",
                                "Other clinical judgment",
                            ],
                        )
                        reason_note = st.text_input("Clinical Note", placeholder="Optional details...")
                        if st.button("Confirm Override", type="primary", use_container_width=True):
                            full_reason = f"{reason_cat}: {reason_note}".strip(": ")
                            st.session_state.audit_log.append({
                                "timestamp": datetime.now().strftime("%H:%M:%S"),
                                "case_id": result["case_id"],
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
                            "model_prediction": urgency,
                            "clinician_action": "Second Read",
                            "final_tier": "Pending Review",
                            "reason": "Clinician requested second read.",
                        })
                        result["decision"] = "Second Read Requested"

                if result.get("decision"):
                    st.success(f"Recorded: **{result['decision']}**")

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
        st.markdown('<div class="tier-title" style="margin-bottom:12px;">Explainability & Case Report</div>', unsafe_allow_html=True)
        result = st.session_state.analysis_result
        if result is None:
            st.info("Run an analysis in the **Triage Dashboard** tab first to populate the full explainability report.")
        else:
            c1, c2 = st.columns(2, gap="large")
            with c1:
                st.markdown(
                    f"""
                    <div class="glass-card">
                        <div class="section-label">Case Summary</div>
                        <p><b>Case ID:</b> {result['case_id']}</p>
                        <p><b>Predicted Tier:</b> {result['urgency']}</p>
                        <p><b>Leaf Purity:</b> {result['leaf_purity']*100:.1f}% (n = {result['leaf_samples']})</p>
                        <p><b>Patient:</b> {result['age']}y {'Male' if result['gender']=='M' else 'Female'} · {result['view_position']}</p>
                        <p><b>Findings:</b> {', '.join(f.replace('_',' ') for f in result['findings']) or 'None'}</p>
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

    else:
        st.markdown('<div class="tier-title" style="margin-bottom:12px;">Model & Dataset Governance</div>', unsafe_allow_html=True)
        c1, c2 = st.columns(2, gap="large")
        with c1:
            st.markdown(
                f"""
                <div class="glass-card">
                    <div class="section-label">Saved Model Artifacts</div>
                    <p><b>Path:</b> <code>models/urgency_model.pkl</code></p>
                    <p><b>Classifier:</b> {model_name}</p>
                    <p><b>Features:</b> {len(feature_names)} (14 findings, Age, Gender, View, 256 pixels)</p>
                    <p><b>Classes:</b> {', '.join(urgency_classes)}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with c2:
            st.markdown(
                """
                <div class="glass-card">
                    <div class="section-label">Dataset & Limitations</div>
                    <p>Built on the <b>NIH ChestX-ray14</b> schema using derived proxy urgency labels.</p>
                    <p style="color:#9a3412;font-weight:600;margin-bottom:0;">
                        Academic demonstration only — not validated for clinical diagnosis or real patient triage.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
