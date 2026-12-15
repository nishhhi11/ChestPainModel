import csv
from datetime import datetime
from io import StringIO
from pathlib import Path

import cv2
import joblib
import numpy as np
import streamlit as st
from PIL import Image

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
MODEL_PATH = PROJECT_DIR / "models" / "urgency_model.pkl"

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
    "Pneumothorax": "Critical",
    "Edema": "Critical",
    "Consolidation": "Critical",
    "Effusion": "Urgent",
    "Pneumonia": "Urgent",
    "Mass": "Urgent",
    "Atelectasis": "Urgent",
    "Infiltration": "Urgent",
    "Cardiomegaly": "Non-urgent",
    "Nodule": "Non-urgent",
    "Emphysema": "Non-urgent",
    "Fibrosis": "Non-urgent",
    "Pleural_Thickening": "Non-urgent",
    "Hernia": "Non-urgent",
}

TIER_INSIGHTS = {
    "Normal": "No acute urgency signals detected by the proxy model; routine review pathway.",
    "Non-urgent": "Low immediate triage priority; suitable for standard scheduled clinical review.",
    "Urgent": "Elevated proxy urgency; warrants prompt radiological review over routine queue.",
    "Critical": "Highest proxy urgency tier; immediate clinical attention indicated.",
}

st.markdown(APP_CSS, unsafe_allow_html=True)


@st.cache_resource
def load_saved_model(path):
    """Load saved model artifact bundle and validate required schema fields."""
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


@st.cache_resource
def build_illustrative_prototype_bundle():
    """Build a deterministic leak-free DT + RF demo bundle over the 266 image/metadata features."""
    try:
        from sklearn.ensemble import RandomForestClassifier
        from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, precision_score, recall_score
        from sklearn.tree import DecisionTreeClassifier
    except Exception as exc:
        return None, str(exc)

    summary_names = [
        "Image Mean Intensity",
        "Image Contrast Std",
        "Upper Lung Mean",
        "Mid Lung Mean",
        "Lower Lung Mean",
        "Left-Right Asymmetry",
        "Edge Gradient Density",
    ]
    feat_names = ["Patient Age", "Gender", "View Position"] + summary_names + [f"Pixel_{i}" for i in range(256)]
    classes = list(TIER_ORDER)

    def make_split(n_rows: int, seed: int):
        rng = np.random.default_rng(seed)
        X_rows, y_rows = [], []
        ap_flags, genders, ages = [], [], []
        for idx in range(n_rows):
            cls_id = idx % 4
            age = float(np.clip(rng.normal(38 + cls_id * 9, 14), 18, 92))
            gender = 1.0 if rng.random() < 0.54 else 0.0
            view = 0.0 if (cls_id >= 2 and rng.random() < 0.65) or rng.random() < 0.30 else 1.0

            # Synthesize a 16x16 thoracic pattern reflecting tier-specific radiographic characteristics
            yy, xx = np.mgrid[0:16, 0:16]
            thorax = 0.34 + 0.14 * np.exp(-(((xx - 4.0) ** 2) / 9.0 + ((yy - 8.0) ** 2) / 28.0))
            thorax += 0.14 * np.exp(-(((xx - 11.0) ** 2) / 9.0 + ((yy - 8.0) ** 2) / 28.0))
            if cls_id == 1:  # Non-urgent: mild central enlargement
                thorax += 0.14 * np.exp(-(((xx - 7.5) ** 2) / 7.0 + ((yy - 10.5) ** 2) / 7.0))
            elif cls_id == 2:  # Urgent: unilateral lower-lung opacity
                side_x = 11.0 if rng.random() < 0.5 else 4.0
                thorax += 0.24 * np.exp(-(((xx - side_x) ** 2) / 8.0 + ((yy - 12.0) ** 2) / 8.0))
            elif cls_id == 3:  # Critical: strong asymmetric contrast & sharp edges
                side_x = 4.0 if rng.random() < 0.5 else 11.0
                thorax += 0.34 * np.exp(-(((xx - side_x) ** 2) / 10.0 + ((yy - 7.5) ** 2) / 20.0))
                thorax[:, int(side_x)] += 0.12

            gray_16 = np.clip(thorax + rng.normal(0.0, 0.045, size=(16, 16)), 0.0, 1.0).astype(np.float32)
            dx = np.abs(np.diff(gray_16, axis=1)).mean()
            dy = np.abs(np.diff(gray_16, axis=0)).mean()
            summary = np.array(
                [
                    float(np.mean(gray_16)),
                    float(np.std(gray_16)),
                    float(np.mean(gray_16[0:5, 2:14])),
                    float(np.mean(gray_16[5:11, 2:14])),
                    float(np.mean(gray_16[11:16, 2:14])),
                    float(abs(np.mean(gray_16[:, :8]) - np.mean(gray_16[:, 8:]))),
                    float(0.5 * (dx + dy)),
                ],
                dtype=np.float32,
            )
            row = np.concatenate([[age, gender, view], summary, gray_16.flatten()]).astype(np.float32)
            X_rows.append(row)
            y_rows.append(cls_id)
            ap_flags.append("PA" if view == 1.0 else "AP")
            genders.append("M" if gender == 1.0 else "F")
            ages.append(age)
        return np.vstack(X_rows), np.asarray(y_rows, dtype=np.int64), ap_flags, genders, ages

    X_tr, y_tr, _, _, _ = make_split(360, seed=42)
    X_te, y_te, te_views, te_genders, te_ages = make_split(120, seed=99)

    dt = DecisionTreeClassifier(max_depth=6, min_samples_leaf=8, random_state=42, class_weight="balanced")
    rf = RandomForestClassifier(n_estimators=50, max_depth=8, min_samples_leaf=5, random_state=42, class_weight="balanced")
    dt.fit(X_tr, y_tr)
    rf.fit(X_tr, y_tr)

    def eval_metrics(clf, threshold=None):
        probs = clf.predict_proba(X_te)
        preds = np.argmax(probs, axis=1)
        if threshold is not None:
            p_high = probs[:, 2] + probs[:, 3]
            esc = (p_high >= threshold) & (preds < 2)
            preds = preds.copy()
            preds[esc] = np.where(probs[esc, 3] >= probs[esc, 2], 3, 2)
        recalls = recall_score(y_te, preds, labels=[0, 1, 2, 3], average=None, zero_division=0)
        cm = confusion_matrix(y_te, preds, labels=[0, 1, 2, 3])
        tot = cm.sum()
        specs = []
        for idx in range(4):
            tp = cm[idx, idx]
            fp = cm[:, idx].sum() - tp
            fn = cm[idx, :].sum() - tp
            tn = tot - tp - fp - fn
            specs.append(float(tn / max(tn + fp, 1)))
        y_oh = np.eye(4, dtype=np.float64)[y_te]
        brier = float(np.mean(np.sum((probs - y_oh) ** 2, axis=1)))
        p_high = probs[:, 2] + probs[:, 3]
        y_high = (y_te >= 2).astype(int)
        bins = np.linspace(0.0, 1.0, 9)
        ece = 0.0
        for bi in range(8):
            mask = (p_high >= bins[bi]) & (p_high <= bins[bi + 1] if bi == 7 else p_high < bins[bi + 1])
            if np.any(mask):
                ece += (np.sum(mask) / len(y_high)) * abs(float(np.mean(y_high[mask])) - float(np.mean(p_high[mask])))
        return {
            "Macro-F1": float(f1_score(y_te, preds, labels=[0, 1, 2, 3], average="macro", zero_division=0)),
            "Critical Recall": float(recalls[3]),
            "Urgent Recall": float(recalls[2]),
            "Macro Specificity": float(np.mean(specs)),
            "Multiclass Brier": brier,
            "High-Acuity ECE": float(ece),
            "Accuracy (Secondary)": float(accuracy_score(y_te, preds)),
        }

    medians_tr = np.median(X_tr, axis=0).astype(np.float32)

    def eval_exp_quality(clf):
        stabs, faiths = [], []
        for row_i in range(min(12, len(X_te))):
            x_row = X_te[row_i: row_i + 1]
            probs_row = aligned_model_probs(clf, x_row, classes)
            tier_row = predict_tier_from_probs(probs_row, None)
            factors_row, _, _, _ = explain_case(clf, x_row, feat_names, classes, tier_row, medians_tr)
            stab = compute_local_stability(clf, x_row, feat_names, classes, tier_row, medians_tr, factors_row)
            if stab is not None:
                stabs.append(stab)
            p_orig = probs_row.get("Urgent", 0.0) + probs_row.get("Critical", 0.0)
            x_masked = x_row.copy()
            for f_item in factors_row[:3]:
                if f_item["raw_name"] in feat_names:
                    fi = feat_names.index(f_item["raw_name"])
                    x_masked[0, fi] = medians_tr[fi]
            p_m = aligned_model_probs(clf, x_masked, classes)
            faiths.append(abs(p_orig - (p_m.get("Urgent", 0.0) + p_m.get("Critical", 0.0))))
        return {
            "Consistency (Top-3 Jaccard)": 1.0,
            "Stability (sigma=0.01 Jaccard)": round(float(np.mean(stabs)) if stabs else 1.0, 4),
            "Faithfulness (Mean |ΔP_high|)": round(float(np.mean(faiths)) if faiths else 0.0, 4),
        }

    eval_summary = {
        "is_illustrative_demo": True,
        "urgent_threshold": 0.35,
        "decision_tree_test": eval_metrics(dt),
        "random_forest_test": eval_metrics(rf),
        "random_forest_tuned_test": eval_metrics(rf, threshold=0.35),
        "explanation_quality": {
            "Decision Tree": eval_exp_quality(dt),
            "Random Forest": eval_exp_quality(rf),
        },
        "subgroup_test": [
            {
                "Subgroup": f"View Position={v}",
                "Model": "Random Forest (Demo)",
                "n": sum(1 for tv in te_views if tv == v),
                "Macro-F1": round(float(f1_score(
                    y_te[[i for i, tv in enumerate(te_views) if tv == v]],
                    rf.predict(X_te[[i for i, tv in enumerate(te_views) if tv == v]]),
                    labels=[0, 1, 2, 3], average="macro", zero_division=0,
                )), 4),
            }
            for v in ("PA", "AP")
        ],
    }

    return {
        "model": rf,
        "dt_model": dt,
        "rf_model": rf,
        "feature_names": feat_names,
        "feature_medians": medians_tr,
        "urgency_classes": classes,
        "urgency_mapping": dict(DEFAULT_URGENCY_MAPPING),
        "leak_free": True,
        "urgent_threshold": 0.35,
        "eval_summary": eval_summary,
    }, None


def check_image_quality(image: Image.Image) -> list[str]:
    """Validate uploaded radiograph resolution, contrast, and aspect ratio."""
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


def compute_hog_features(gray_img: np.ndarray, cells: int = 4, bins: int = 9) -> np.ndarray:
    """Compute 4x4 cell, 9-bin gradient orientation histogram matching training."""
    gx = cv2.Sobel(gray_img, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(gray_img, cv2.CV_32F, 0, 1, ksize=3)
    mag = np.hypot(gx, gy)
    ang = np.rad2deg(np.arctan2(gy, gx)) % 180.0
    h, w = gray_img.shape
    ch, cw = h // cells, w // cells
    feats = []
    for r in range(cells):
        for c in range(cells):
            m_cell = mag[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            a_cell = ang[r * ch : (r + 1) * ch, c * cw : (c + 1) * cw]
            hist, _ = np.histogram(a_cell, bins=bins, range=(0.0, 180.0), weights=m_cell)
            feats.append(hist / (np.linalg.norm(hist) + 1e-6))
    return np.concatenate(feats).astype(np.float32)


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
    """Build exact feature vector aligned with the loaded model's feature_names."""
    has_hog = any(n.startswith("HOG_") for n in names)
    raw_gray = np.asarray(image.convert("L"), dtype=np.uint8)
    if has_hog:
        clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(cv2.resize(raw_gray, (128, 128), interpolation=cv2.INTER_AREA))
        gray_16 = cv2.resize(enhanced, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
    else:
        enhanced = None
        gray_16 = cv2.resize(raw_gray, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0

    dx = np.abs(np.diff(gray_16, axis=1)).mean()
    dy = np.abs(np.diff(gray_16, axis=0)).mean()

    values = {
        "Patient Age": float(patient_age),
        "Gender": {"M": 1.0, "F": 0.0}.get(patient_gender, -1.0),
        "View Position": {"PA": 1.0, "AP": 0.0}.get(position, -1.0),
        "Image Mean Intensity": float(np.mean(gray_16)),
        "Image Contrast Std": float(np.std(gray_16)),
        "Upper Lung Mean": float(np.mean(gray_16[0:5, 2:14])),
        "Mid Lung Mean": float(np.mean(gray_16[5:11, 2:14])),
        "Lower Lung Mean": float(np.mean(gray_16[11:16, 2:14])),
        "Left-Right Asymmetry": float(abs(np.mean(gray_16[:, :8]) - np.mean(gray_16[:, 8:]))),
        "Edge Gradient Density": float(0.5 * (dx + dy)),
    }

    if include_findings:
        for finding in findings:
            values[finding] = 1.0

    for index, pixel in enumerate(gray_16.flatten()):
        values[f"Pixel_{index}"] = float(pixel)

    if has_hog and enhanced is not None:
        for index, hval in enumerate(compute_hog_features(enhanced)):
            values[f"HOG_{index}"] = float(hval)

    row = []
    for idx, name in enumerate(names):
        if name in values:
            row.append(values[name])
        elif medians is not None and idx < len(medians):
            row.append(float(medians[idx]))
        else:
            row.append(0.0)
    return np.asarray([row], dtype=np.float32)


def aligned_model_probs(model, x_vec: np.ndarray, urgency_classes: list[str]) -> dict[str, float]:
    """Map predict_proba outputs cleanly onto urgency_classes."""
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


def predict_tier_from_probs(probs: dict[str, float], threshold: float | None = None) -> str:
    """Select predicted tier using argmax or an optional high-acuity escalation threshold."""
    base_tier = max(probs, key=probs.get)
    if threshold is None:
        return base_tier
    p_high = probs.get("Urgent", 0.0) + probs.get("Critical", 0.0)
    if p_high >= threshold and base_tier in {"Normal", "Non-urgent"}:
        return "Critical" if probs.get("Critical", 0.0) >= probs.get("Urgent", 0.0) else "Urgent"
    return base_tier


def analyze_decision_path(model, input_values, feature_names, urgency_classes, predicted_urgency):
    """Extract signed factor contributions, decision path steps, leaf sample count, and pixel attributions."""
    urgent_indices = [i for i, c in enumerate(urgency_classes) if str(c) in {"Urgent", "Critical"}]
    path_steps = []
    leaf_samples = 1
    pixel_scores = {}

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
            if fname.startswith("Pixel_"):
                pixel_scores[fname] = contributions[fname]

        if contributions:
            sorted_items = sorted(contributions.items(), key=lambda kv: abs(kv[1]), reverse=True)[:6]
            factors = [
                {"feature": k.replace("_", " "), "raw_name": k, "score": float(v)}
                for k, v in sorted_items
            ]
            return factors, path_steps, leaf_samples, pixel_scores

    if hasattr(model, "feature_importances_"):
        importances = np.asarray(model.feature_importances_)
        top_indices = [i for i in np.argsort(importances)[::-1] if importances[i] > 0][:6]
        sign = 1.0 if predicted_urgency in {"Urgent", "Critical"} else -1.0
        factors = [
            {"feature": feature_names[i].replace("_", " "), "raw_name": feature_names[i], "score": float(importances[i]) * sign}
            for i in top_indices
        ]
        return factors, path_steps, leaf_samples, pixel_scores

    return [], path_steps, leaf_samples, pixel_scores


def analyze_posthoc_local(model, input_values, feature_names, urgency_classes, medians):
    """Compute local baseline-perturbation attribution toward P(Urgent or Critical) for ensemble models."""
    base_probs = aligned_model_probs(model, input_values, urgency_classes)
    p_high_orig = base_probs.get("Urgent", 0.0) + base_probs.get("Critical", 0.0)

    baseline = medians if medians is not None and len(medians) == len(feature_names) else np.zeros(len(feature_names), dtype=np.float32)
    n_feats = len(feature_names)
    perturbed = np.repeat(input_values, n_feats, axis=0)
    for idx in range(n_feats):
        perturbed[idx, idx] = float(baseline[idx])

    raw_probs = model.predict_proba(perturbed)
    classes_attr = list(getattr(model, "classes_", list(range(len(urgency_classes)))))
    urgent_cols = [
        col for col, cls_val in enumerate(classes_attr)
        if (isinstance(cls_val, (np.integer, int)) and urgency_classes[int(cls_val)] in {"Urgent", "Critical"})
        or str(cls_val) in {"Urgent", "Critical"}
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
    steps = [f"{f['feature']} ({f['score']:+.3f} ΔP_high)" for f in top_factors[:4]]
    n_trees = int(getattr(model, "n_estimators", 1))
    return top_factors, steps, n_trees, pixel_scores


def explain_case(model, input_values, feature_names, urgency_classes, predicted_urgency, medians):
    """Dispatch inherent path explanation for single trees or post-hoc local perturbation for ensembles."""
    if hasattr(model, "tree_") and hasattr(model, "decision_path"):
        return analyze_decision_path(model, input_values, feature_names, urgency_classes, predicted_urgency)
    if hasattr(model, "predict_proba"):
        return analyze_posthoc_local(model, input_values, feature_names, urgency_classes, medians)
    return analyze_decision_path(model, input_values, feature_names, urgency_classes, predicted_urgency)


def compute_local_stability(model, input_values, feature_names, urgency_classes, predicted_urgency, medians, base_factors):
    """Measure top-3 factor Jaccard stability under tiny clinically insignificant pixel noise (sigma=0.01)."""
    pixel_indices = [i for i, name in enumerate(feature_names) if name.startswith("Pixel_") or name.startswith("HOG_")]
    if not pixel_indices or not base_factors:
        return None
    rng = np.random.default_rng(42)
    noisy = input_values.copy()
    noisy[0, pixel_indices] = np.clip(
        noisy[0, pixel_indices] + rng.normal(0.0, 0.01, size=len(pixel_indices)).astype(np.float32),
        0.0,
        1.0,
    )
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
    eval_source_note=None,
):
    """Dynamically detect conflicts, leakage risks, or caveats showing how explanations can mislead."""
    conflicts = []
    high_acuity_findings = {
        k for k, v in urgency_mapping.items() if v in {"Critical", "Urgent"}
    }
    supplied_high = [f.replace("_", " ") for f in findings if f in high_acuity_findings]

    if urgency in {"Normal", "Non-urgent"} and supplied_high:
        conflicts.append(
            f"<b>Clinical context vs. model tier conflict:</b> Clinician context notes <i>{', '.join(supplied_high)}</i>, "
            f"yet the model predicted <b>{urgency}</b>. Do not rely on the lower model tier to dismiss acute findings."
        )

    toward_factors = [f["feature"] for f in factors[:3] if f["score"] > 0.01]
    if urgency == "Normal" and toward_factors:
        conflicts.append(
            f"<b>Directional conflict:</b> Top factor(s) <i>{', '.join(toward_factors)}</i> push toward Urgent, "
            "even though the overall prediction resolved to <b>Normal</b>."
        )

    if is_tree and confidence >= 0.99 and n_samples < 40:
        conflicts.append(
            f"<b>Small-leaf overconfidence:</b> Leaf purity is {confidence * 100:.0f}% based on only {n_samples} training cases."
        )

    if stability_score is not None and stability_score < 0.67:
        conflicts.append(
            f"<b>Unstable local attribution ({stability_score * 100:.0f}% overlap):</b> "
            "Top contributing factors shift under minor pixel noise (<code>σ = 0.01</code>); treat rankings cautiously."
        )

    if disagreement_note:
        conflicts.append(f"<b>Model disagreement:</b> {disagreement_note}")

    if quality_warnings:
        conflicts.append(f"<b>Input quality caveat:</b> {'; '.join(quality_warnings)}")

    if not is_leak_free:
        conflicts.append(
            "<b>Legacy checkpoint target-leakage warning:</b> This <code>.pkl</code> file includes finding checkboxes inside <code>X</code>, "
            "so predictions can ignore X-ray pixels when findings are left unchecked. Re-run <code>NIH_model.ipynb</code> to generate the leak-free model."
        )

    if eval_source_note:
        conflicts.append(eval_source_note)

    conflicts.append(
        "<b>16×16 pixel compression & proxy labels:</b> Downsampling loses fine lesions, and NIH ChestX-ray14 labels are rule-derived proxies rather than radiologist urgency grades."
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


# Initialize session state
for key, default in {
    "analysis_result": None,
    "active_tab": "Triage Dashboard",
    "show_overlay": True,
    "toast_dismissed": False,
    "audit_log": [],
    "uploaded_image": None,
    "input_values": None,
    "quality_warnings": [],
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

saved_has_findings = False
saved_is_leak_free = False
if saved_data is not None:
    saved_feat_names = list(saved_data["feature_names"])
    saved_legacy_findings = [f for f in ALL_NIH_FINDINGS if f in saved_feat_names]
    saved_has_findings = len(saved_legacy_findings) > 0
    saved_is_leak_free = bool(saved_data.get("leak_free", not saved_has_findings)) and not saved_has_findings

has_full_nih_bundle = (
    saved_data is not None
    and saved_is_leak_free
    and "dt_model" in saved_data
    and "rf_model" in saved_data
)

demo_bundle, demo_error = (None, None) if has_full_nih_bundle else build_illustrative_prototype_bundle()

model_registry = {}
if has_full_nih_bundle:
    base_feats = list(saved_data["feature_names"])
    base_medians = np.asarray(saved_data["feature_medians"], dtype=np.float32) if "feature_medians" in saved_data else None
    base_classes = list(saved_data["urgency_classes"])
    base_mapping = dict(saved_data.get("urgency_mapping", DEFAULT_URGENCY_MAPPING))
    base_thresh = float(saved_data.get("urgent_threshold", 0.35))
    base_eval = saved_data.get("eval_summary")
    for lbl, m_key in [
        ("Decision Tree (Inherently Interpretable)", "dt_model"),
        ("Random Forest (Post-Hoc Local)", "rf_model"),
    ]:
        model_registry[lbl] = {
            "model": saved_data[m_key],
            "feature_names": base_feats,
            "medians": base_medians,
            "urgency_classes": base_classes,
            "urgency_mapping": base_mapping,
            "is_leak_free": True,
            "default_threshold": base_thresh,
            "eval_summary": base_eval,
            "is_demo_fallback": False,
        }
else:
    if demo_bundle is not None:
        d_feats = list(demo_bundle["feature_names"])
        d_medians = np.asarray(demo_bundle["feature_medians"], dtype=np.float32)
        d_classes = list(demo_bundle["urgency_classes"])
        d_mapping = dict(demo_bundle["urgency_mapping"])
        d_thresh = float(demo_bundle["urgent_threshold"])
        d_eval = demo_bundle["eval_summary"]
        for lbl, m_key in [
            ("Decision Tree (Inherently Interpretable · Demo)", "dt_model"),
            ("Random Forest (Post-Hoc Local · Demo)", "rf_model"),
        ]:
            model_registry[lbl] = {
                "model": demo_bundle[m_key],
                "feature_names": d_feats,
                "medians": d_medians,
                "urgency_classes": d_classes,
                "urgency_mapping": d_mapping,
                "is_leak_free": True,
                "default_threshold": d_thresh,
                "eval_summary": d_eval,
                "is_demo_fallback": True,
            }
    if saved_data is not None:
        s_feats = list(saved_data["feature_names"])
        s_medians = np.asarray(saved_data["feature_medians"], dtype=np.float32) if "feature_medians" in saved_data else None
        s_classes = list(saved_data["urgency_classes"])
        s_mapping = dict(saved_data.get("urgency_mapping", DEFAULT_URGENCY_MAPPING))
        base_m = saved_data["model"]
        legacy_lbl = (
            f"Legacy Checkpoint: {type(base_m).__name__} (Finding Inputs)"
            if not saved_is_leak_free
            else f"{type(base_m).__name__} (Saved Checkpoint)"
        )
        model_registry[legacy_lbl] = {
            "model": base_m,
            "feature_names": s_feats,
            "medians": s_medians,
            "urgency_classes": s_classes,
            "urgency_mapping": s_mapping,
            "is_leak_free": saved_is_leak_free,
            "default_threshold": float(saved_data.get("urgent_threshold", 0.35)) if saved_is_leak_free else None,
            "eval_summary": saved_data.get("eval_summary"),
            "is_demo_fallback": False,
        }

if model_registry:
    default_entry = next(iter(model_registry.values()))
    feature_names = default_entry["feature_names"]
    urgency_classes = default_entry["urgency_classes"]
    urgency_mapping = default_entry["urgency_mapping"]
    is_leak_free = default_entry["is_leak_free"]
    model_name = type(default_entry["model"]).__name__
else:
    feature_names = []
    urgency_classes = TIER_ORDER
    urgency_mapping = DEFAULT_URGENCY_MAPPING
    is_leak_free = False
    model_name = "Unavailable"

# Top Bar
st.markdown(render_topbar_html(), unsafe_allow_html=True)

# Left-Aligned Navigation Buttons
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

        uploaded_file = st.file_uploader(
            "Upload Chest X-ray (PNG, JPG, JPEG)",
            type=["png", "jpg", "jpeg"],
        )
        if uploaded_file is not None:
            try:
                img = Image.open(uploaded_file).convert("RGB")
                if max(img.size) > 1600:
                    img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
                st.session_state.uploaded_image = img
                st.session_state.quality_warnings = check_image_quality(img)
                current_img = img
            except Exception:
                st.info("The uploaded file is not a valid image.")

        model_options = list(model_registry.keys()) if model_registry else ["Unavailable"]
        selected_model_label = st.selectbox(
            "Model & Explanation Mode",
            options=model_options,
            disabled=not bool(model_registry),
            key="selected_model_label",
        )
        active_entry = model_registry.get(selected_model_label)
        active_is_leak_free = bool(active_entry["is_leak_free"]) if active_entry else False
        active_feature_names = active_entry["feature_names"] if active_entry else []
        active_medians = active_entry["medians"] if active_entry else None
        active_classes = active_entry["urgency_classes"] if active_entry else TIER_ORDER
        active_mapping = active_entry["urgency_mapping"] if active_entry else DEFAULT_URGENCY_MAPPING
        active_default_thresh = active_entry["default_threshold"] if active_entry else None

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
            if preview_model_obj is not None and st.session_state.show_overlay:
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
            st.toggle("Show attention overlay", key="show_overlay")
        else:
            st.markdown(render_hero_xray_html(None), unsafe_allow_html=True)

        if st.session_state.quality_warnings:
            st.info("Input Quality Flag: " + " ".join(st.session_state.quality_warnings))

        m1, m2, m3 = st.columns(3, gap="small")
        with m1:
            age = st.number_input("Age", min_value=1, max_value=120, value=45)
        with m2:
            gender = st.selectbox("Gender", ["M", "F"], format_func=lambda v: "Male" if v == "M" else "Female")
        with m3:
            view_position = st.selectbox("View", ["PA", "AP"])

        active_legacy_findings = [f for f in ALL_NIH_FINDINGS if f in active_feature_names]
        findings_label = (
            "Clinical Context Findings (Conflict Audit Only — NOT Model Inputs)"
            if active_is_leak_free
            else "Supplied Radiological Findings (Legacy Model Inputs)"
        )
        selected_findings = st.multiselect(
            findings_label,
            options=ALL_NIH_FINDINGS if active_is_leak_free else active_legacy_findings,
            format_func=lambda v: v.replace("_", " "),
            help=(
                "Used solely to check whether the image-only prediction contradicts clinician observations."
                if active_is_leak_free
                else "Legacy model reads these flags directly as predictive features."
            ),
        )

        use_safety_thresh = st.checkbox(
            "Apply safety-tuned high-acuity escalation threshold",
            value=bool(active_default_thresh is not None),
            disabled=not active_is_leak_free,
            help="Escalates to Urgent/Critical if P(Urgent) + P(Critical) meets the threshold.",
        )
        active_threshold = None
        if active_is_leak_free and use_safety_thresh:
            clamped_default = min(max(float(active_default_thresh or 0.35), 0.15), 0.70)
            active_threshold = st.slider(
                "Escalation Threshold P(Urgent + Critical)",
                min_value=0.15,
                max_value=0.70,
                value=clamped_default,
                step=0.05,
            )

        if not model_registry:
            st.info(f"Predictions unavailable: {demo_error or model_error or 'Install scikit-learn to enable inference.'}")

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
                    urgency = predict_tier_from_probs(probs, active_threshold)
                    confidence = probs.get(urgency, 0.5)
                    is_tree = hasattr(active_model, "tree_") and hasattr(active_model, "decision_path")

                    factors, path_steps, sample_stat, pixel_scores = explain_case(
                        active_model, x_vec, active_feature_names, active_classes, urgency, active_medians
                    )
                    stability_score = compute_local_stability(
                        active_model, x_vec, active_feature_names, active_classes, urgency, active_medians, factors
                    )

                    # Cross-check peer models sharing the same feature schema
                    disagreement_note = None
                    peer_predictions = {}
                    for m_lbl, m_meta in model_registry.items():
                        if len(m_meta["feature_names"]) == len(active_feature_names) and m_meta["is_leak_free"] == active_is_leak_free:
                            p_probs = aligned_model_probs(m_meta["model"], x_vec, m_meta["urgency_classes"])
                            peer_predictions[m_lbl] = predict_tier_from_probs(p_probs, active_threshold)
                    if len(set(peer_predictions.values())) > 1:
                        summary_str = "; ".join(f"{k.split(' (')[0]} -> {v}" for k, v in peer_predictions.items())
                        disagreement_note = f"Inherently interpretable vs. ensemble models disagree ({summary_str})."

                    demo_note = (
                        "<b>Illustrative demo weights:</b> Active model was fit on synthetic thoracic demo patterns (run <code>NIH_model.ipynb</code> with <code>dataset/</code> for real NIH-trained weights)."
                        if active_entry["is_demo_fallback"]
                        else None
                    )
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
                        eval_source_note=demo_note,
                    )

                    st.session_state.input_values = x_vec
                    st.session_state.analysis_result = {
                        "case_id": f"CASE-{len(st.session_state.audit_log) + 1:03d}",
                        "urgency": urgency,
                        "probabilities": probs,
                        "confidence": confidence,
                        "n_samples": sample_stat,
                        "is_tree": is_tree,
                        "is_leak_free": active_is_leak_free,
                        "is_demo_fallback": active_entry["is_demo_fallback"],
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
                        "threshold_used": active_threshold,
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
                        <li><b>Urgency Tier & Confidence:</b> Proxy urgency tier with leaf purity or ensemble probability.</li>
                        <li><b>Model Comparison:</b> Switch between Decision Tree (rule path) and Random Forest (post-hoc local explanation).</li>
                        <li><b>Clinician Explanation:</b> Decision path or local perturbation rationale with patient context.</li>
                        <li><b>Uncertainty & Conflict Checks:</b> Stability under noise, input quality warnings, and when explanations can mislead.</li>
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
                    confidence_label="Leaf Purity" if result["is_tree"] else "Ensemble Confidence",
                    sample_note=(
                        f"n = {result['n_samples']} training cases"
                        if result["is_tree"]
                        else f"{result['n_samples']} trees (post-hoc local attribution)"
                    ),
                ),
                unsafe_allow_html=True,
            )

            f_list = ", ".join(f.replace("_", " ") for f in result["findings"]) or "None noted"
            path_str = " → ".join(result["path_steps"]) if result["path_steps"] else "No split conditions"
            path_heading = (
                f"Decision Path ({result['n_samples']} leaf samples)"
                if result["is_tree"]
                else f"Top Post-Hoc Local Perturbations ({result['n_samples']} trees)"
            )
            thresh_str = (
                f" · Safety threshold P(high) ≥ {result['threshold_used']:.2f}"
                if result["threshold_used"] is not None
                else ""
            )
            aud_html = (
                f"<b>Technical Rationale ({result['model_name']}):</b> {result['age']}y "
                f"{'Male' if result['gender']=='M' else 'Female'} ({result['view_position']} view), "
                f"context findings: <i>{f_list}</i>{thresh_str}.<br>"
                f"<b>{path_heading}:</b> <code>{path_str}</code>"
            )

            st.markdown(
                f'<div class="glass-card" style="padding:14px 16px;"><div class="section-label">Clinician Explanation</div>'
                f'<div style="font-size:0.85rem;color:#1F2A24;line-height:1.5;">{aud_html}</div></div>',
                unsafe_allow_html=True,
            )

            st.markdown('<div class="section-label">Key Areas of Concern (Top Contributing Factors)</div>', unsafe_allow_html=True)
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
                            "Radiographic finding missed by 16x16 model",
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
    st.markdown('<div class="tier-title" style="margin-bottom:12px;">Explainability & Case Report</div>', unsafe_allow_html=True)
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
                    <p><b>Local Stability (σ=0.01):</b> {stab_txt}</p>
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
