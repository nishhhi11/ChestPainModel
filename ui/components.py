"""Reusable HTML component builders for MediTriage."""

from ui.heatmap import image_to_base64

TIER_ORDER = ["Normal", "Non-urgent", "Urgent", "Critical"]

TIER_COLORS = {
    "Normal": {"hex": "#3F6B57", "bg": "#F2F5F2"},
    "Non-urgent": {"hex": "#9C7A2E", "bg": "#FBF9F2"},
    "Urgent": {"hex": "#D97706", "bg": "#FFF8F1"},
    "Critical": {"hex": "#C53030", "bg": "#FEF5F5"},
}


def render_topbar_html():
    return (
        '<div class="mt-topbar">'
        '<div class="mt-brand">'
        '<div class="mt-logo"></div>'
        '<div>'
        '<div class="mt-brand-name">MediTriage</div>'
        '<div class="mt-brand-sub">Explainable Chest X-ray Urgency Assistant</div>'
        '</div>'
        '</div>'
        '</div>'
    )


def render_hero_xray_html(image=None):
    if image is None:
        return (
            '<div class="hero-xray-box">'
            '<div class="hero-xray-empty">X-ray preview — upload an image above</div>'
            '</div>'
        )
    b64 = image_to_base64(image)
    return (
        '<div class="hero-xray-box">'
        f'<img src="data:image/png;base64,{b64}" alt="Chest X-ray Preview" />'
        '</div>'
    )


def render_tier_header_html(urgency):
    if urgency not in TIER_ORDER:
        segs = "".join('<div class="tier-seg" style="background:#D8DFD9;"></div>' for _ in range(4))
        label = urgency or "Awaiting X-ray"
        return (
            '<div class="tier-header">'
            '<div class="tier-title">Thoracic Triage Assessment</div>'
            '<div class="tier-bar-pill">'
            '<span style="font-size:0.75rem;font-weight:700;color:#4E5D55;">Status</span>'
            f'<div class="tier-segs">{segs}</div>'
            f'<span style="font-size:0.8rem;font-weight:700;color:#4E5D55;">{label}</span>'
            '</div>'
            '</div>'
        )

    return (
        '<div class="tier-header">'
        '<div class="tier-title">Thoracic Triage Assessment</div>'
        '</div>'
    )


def render_hero_metric_html(
    urgency,
    confidence,
    n_samples,
    insight_line,
    confidence_label="Leaf Purity",
    sample_note=None,
):
    tc = TIER_COLORS.get(urgency, TIER_COLORS["Non-urgent"])
    note_text = sample_note if sample_note is not None else f"n = {n_samples} training cases"
    return (
        f'<div class="glass-card" style="border-left:3px solid {tc["hex"]};">'
        '<div class="hero-metric-row">'
        '<div class="tier-ring">'
        f'<div class="ring-badge" style="background:{tc["bg"]};color:{tc["hex"]};border:1px solid {tc["hex"]};">{urgency[0]}</div>'
        '<div>'
        '<div class="section-label" style="margin-bottom:2px;">Predicted Urgency Tier</div>'
        f'<div style="font-size:1.65rem;font-weight:700;color:{tc["hex"]};line-height:1.1;">{urgency}</div>'
        '</div>'
        '</div>'
        '<div style="text-align:right;">'
        f'<div class="section-label" style="margin-bottom:2px;">{confidence_label}</div>'
        f'<div style="font-size:1.3rem;font-weight:700;color:#1F2A24;font-variant-numeric:tabular-nums;">{confidence * 100:.1f}%</div>'
        f'<div style="font-size:0.75rem;color:#4E5D55;">{note_text}</div>'
        '</div>'
        '</div>'
        f'<div style="font-size:0.85rem;color:#1F2A24;margin-top:12px;padding-top:10px;border-top:1px solid #CFD6CE;">{insight_line}</div>'
        '</div>'
    )


def render_factor_tile_html(item, max_abs):
    score = item["score"]
    if abs(score) < 1e-4:
        status = "Neutral"
        status_color = "#4E5D55"
        marker_pct = 50.0
    elif score > 0:
        status = "Toward Urgent"
        status_color = "#3F6B57"
        marker_pct = 50.0 + min((score / max_abs) * 44.0, 44.0)
    else:
        status = "Away from Urgent"
        status_color = "#4E5D55"
        marker_pct = 50.0 - min((abs(score) / max_abs) * 44.0, 44.0)

    sign_str = f"{score:+.2f}"
    return (
        '<div class="factor-tile">'
        f'<div style="font-size:0.76rem;font-weight:700;color:#1F2A24;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="{item["feature"]}">{item["feature"]}</div>'
        f'<div class="factor-val" style="color:{status_color};">{sign_str}</div>'
        f'<div style="font-size:0.74rem;font-weight:600;color:{status_color};">{status}</div>'
        '<div class="scale-track">'
        f'<div class="scale-marker" style="left:{marker_pct:.1f}%;"></div>'
        '</div>'
        '</div>'
    )


def render_uncertainty_card_html(
    confidence,
    n_samples,
    is_tree=True,
    quality_warnings=None,
    stability_score=None,
):
    conservative_low = max(int(round(confidence * 100)) - (12 if n_samples < 50 else 6), 35)
    conservative_high = min(int(round(confidence * 100)) - 1, 96) if confidence >= 0.99 else int(round(confidence * 100))

    if quality_warnings:
        conf_label = "Input Quality Flagged — Human Review Required"
    elif confidence >= 0.85 and (not is_tree or n_samples >= 30):
        conf_label = "Moderate-to-High Reliability"
    elif confidence >= 0.65:
        conf_label = "Moderate Uncertainty"
    else:
        conf_label = "Low Confidence — Second Read Advised"

    metric_desc = (
        f"Leaf purity {confidence * 100:.1f}% (n similar training cases = {n_samples})"
        if is_tree
        else f"Ensemble class probability {confidence * 100:.1f}% ({n_samples} trees)"
    )
    stability_line = (
        f" · Explanation stability: {stability_score * 100:.0f}%"
        if stability_score is not None
        else ""
    )
    quality_html = ""
    if quality_warnings:
        joined = "; ".join(quality_warnings)
        quality_html = (
            '<div style="font-size:0.79rem;color:#3F6B57;margin-top:6px;">'
            f'<b>Input Quality Warning:</b> {joined}</div>'
        )

    caveat_text = (
        "Decision-tree leaf probabilities are uncalibrated and can be overconfident when a leaf has few samples or relies on proxy labels."
        if is_tree
        else "Random Forest probabilities reflect ensemble voting over proxy labels and are not calibrated clinical risk probabilities."
    )

    marker_pct = min(max(confidence * 100, 6), 94)
    return (
        '<div class="glass-card">'
        '<div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">'
        '<div class="section-label" style="margin:0;">Uncertainty & Calibration</div>'
        f'<span style="font-size:0.8rem;font-weight:700;color:#1F2A24;">{conf_label}</span>'
        '</div>'
        f'<div style="font-size:0.86rem;font-weight:600;color:#1F2A24;margin-top:6px;">{metric_desc} · Estimated range {conservative_low}%–{conservative_high}%{stability_line}</div>'
        '<div class="scale-track" style="margin-top:10px;">'
        f'<div class="scale-marker" style="left:{marker_pct:.1f}%;"></div>'
        '</div>'
        '<div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#4E5D55;margin-top:5px;">'
        '<span>High Uncertainty</span><span>Decision Boundary</span><span>Higher Consistency</span>'
        '</div>'
        f'{quality_html}'
        f'<div style="font-size:0.79rem;color:#4E5D55;margin-top:8px;"><b>Caveat:</b> {caveat_text}</div>'
        '</div>'
    )


def render_mislead_card_html(conflicts):
    items_html = "".join(f"<li>{c}</li>" for c in conflicts)
    return (
        '<div class="mislead-card">'
        '<div style="font-size:0.82rem;font-weight:700;color:#1F2A24;">Why This Explanation Could Mislead</div>'
        f'<ul style="margin:6px 0 0;padding-left:18px;font-size:0.8rem;color:#1F2A24;line-height:1.45;">{items_html}</ul>'
        '</div>'
    )
