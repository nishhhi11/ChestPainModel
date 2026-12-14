"""Reusable HTML component builders for MediTriage."""

from ui.heatmap import image_to_base64

TIER_ORDER = ["Normal", "Non-urgent", "Urgent", "Critical"]

TIER_COLORS = {
    "Normal": {"hex": "#3a9d8f", "bg": "#ecfdf5", "ring": "rgba(58, 157, 143, 0.18)"},
    "Non-urgent": {"hex": "#f0a33a", "bg": "#fffbeb", "ring": "rgba(240, 163, 58, 0.2)"},
    "Urgent": {"hex": "#ee7b30", "bg": "#fff7ed", "ring": "rgba(238, 123, 48, 0.22)"},
    "Critical": {"hex": "#d64545", "bg": "#fef2f2", "ring": "rgba(214, 69, 69, 0.22)"},
}


def render_topbar_html(model_name, model_ready, model_error, leak_free=True):
    if model_ready:
        status_pill = (
            f'<span class="mt-pill"><span class="mt-dot" style="background:#3a9d8f;"></span>'
            f'Model Ready · {model_name}</span>'
        )
    else:
        lbl = "Model Error" if model_error else "Model Missing"
        status_pill = (
            f'<span class="mt-pill"><span class="mt-dot" style="background:#d64545;"></span>'
            f'{lbl}</span>'
        )

    proto_badge = (
        '<span class="mt-pill">Leak-Free Prototype</span>'
        if leak_free
        else '<span class="mt-pill" style="color:#9a3412;border-color:rgba(214,69,69,0.28);">Legacy Checkpoint (Finding Inputs)</span>'
    )

    return f"""
    <div class="mt-topbar">
        <div class="mt-brand">
            <div class="mt-logo">🩺</div>
            <div>
                <div class="mt-brand-name">MediTriage</div>
                <div class="mt-brand-sub">Explainable Chest X-ray Urgency Assistant</div>
            </div>
        </div>
        <div class="mt-status-group">
            {status_pill}
            {proto_badge}
            <span class="mt-avatar" title="Clinician Reviewer">DR</span>
        </div>
    </div>
    """


def render_icon_rail_html(active_tab):
    items = [
        ("Triage Dashboard", "⊞", "Triage Dashboard"),
        ("Thoracic Viewer", "🫁", "Triage Dashboard"),
        ("Explainability & Report", "📄", "Explainability & Report"),
        ("Audit Log", "🕘", "Triage Dashboard"),
        ("Model & Dataset", "🧬", "Model & Dataset"),
        ("Settings", "⚙", "Model & Dataset"),
    ]
    rows = []
    for title, icon, target_tab in items:
        active_cls = "active" if (title == active_tab or (active_tab == "Triage Dashboard" and title == "Triage Dashboard")) else ""
        if active_tab != "Triage Dashboard" and title == active_tab:
            active_cls = "active"
        rows.append(f'<div class="mt-rail-item {active_cls}" title="{title}">{icon}</div>')
    return f'<div class="mt-rail">{"".join(rows)}</div>'


def render_empty_hero_html():
    silhouette_svg = (
        '<svg width="74" height="74" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<path d="M32 10V26M32 22C24 22 14 29 12 43C11 49 15 53 20 53C25 53 28 49 29 42V26'
        'M32 22C40 22 50 29 52 43C53 49 49 53 44 53C39 53 36 49 35 42V26" '
        'stroke="#2f5bd0" stroke-width="2.6" stroke-linecap="round" stroke-linejoin="round" opacity="0.75"/>'
        '</svg>'
    )
    return f"""
    <div class="empty-hero">
        {silhouette_svg}
        <div style="font-size:1.02rem;font-weight:750;color:#0f2547;margin-top:6px;">
            Upload a Chest Radiograph to Begin Triage
        </div>
        <div style="font-size:0.82rem;color:#475569;margin-top:4px;">
            PA or AP chest X-ray (PNG, JPG, JPEG) with optional clinical findings.
        </div>
        <div class="step-chips">
            <span class="step-chip">1 · Upload X-ray</span>
            <span class="step-chip">2 · Enter Metadata & Findings</span>
            <span class="step-chip">3 · Analyse & Review</span>
        </div>
    </div>
    """


def render_hero_xray_html(image, toast_title=None, toast_body=None, show_toast=False):
    b64 = image_to_base64(image)
    toast_html = ""
    if show_toast and toast_title:
        toast_html = f"""
        <div class="hero-insight-toast">
            <div class="toast-head">
                <span style="color:#2f5bd0;">✦</span>
                <span>{toast_title}</span>
            </div>
            <div class="toast-body">{toast_body}</div>
        </div>
        """

    return f"""
    <div class="hero-xray-box">
        <img src="data:image/png;base64,{b64}" alt="Chest X-ray Hero" />
        {toast_html}
        <div class="hero-zoom-controls" title="Visual zoom controls">
            <div class="zoom-btn">+</div>
            <div class="zoom-btn">−</div>
            <div class="zoom-btn">⛶</div>
        </div>
    </div>
    """


def render_tier_header_html(urgency):
    color = TIER_COLORS.get(urgency, TIER_COLORS["Non-urgent"])["hex"]
    active_idx = TIER_ORDER.index(urgency) if urgency in TIER_ORDER else 0
    segs = "".join(
        f'<div class="tier-seg" style="background:{color if i <= active_idx else "#e2e8f0"};"></div>'
        for i in range(4)
    )
    return f"""
    <div class="tier-header">
        <div class="tier-title">Thoracic Triage Assessment</div>
        <div class="tier-bar-pill">
            <span style="font-size:0.75rem;font-weight:700;color:#475569;">Triage Tier</span>
            <div class="tier-segs">{segs}</div>
            <span style="font-size:0.8rem;font-weight:800;color:{color};">{urgency}</span>
        </div>
    </div>
    """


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
    return f"""
    <div class="glass-card" style="border-left:4px solid {tc['hex']};">
        <div class="hero-metric-row">
            <div class="tier-ring">
                <div class="ring-badge" style="background:{tc['ring']};color:{tc['hex']};border:2px solid {tc['hex']};">
                    {urgency[0]}
                </div>
                <div>
                    <div class="section-label" style="margin-bottom:2px;">Predicted Urgency Tier</div>
                    <div style="font-size:1.75rem;font-weight:800;color:{tc['hex']};line-height:1.1;">
                        {urgency}
                    </div>
                </div>
            </div>
            <div style="text-align:right;">
                <div class="section-label" style="margin-bottom:2px;">{confidence_label}</div>
                <div style="font-size:1.35rem;font-weight:700;color:#0f2547;font-variant-numeric:tabular-nums;">
                    {confidence * 100:.1f}%
                </div>
                <div style="font-size:0.75rem;color:#475569;">{note_text}</div>
            </div>
        </div>
        <div style="font-size:0.86rem;color:#334155;margin-top:12px;padding-top:10px;border-top:1px solid rgba(15,37,71,0.07);">
            {insight_line}
        </div>
    </div>
    """


def render_factor_tile_html(item, max_abs):
    score = item["score"]
    if abs(score) < 1e-4:
        status = "Neutral"
        status_color = "#64748b"
        marker_pct = 50.0
    elif score > 0:
        status = "Toward Urgent"
        status_color = "#d64545"
        marker_pct = 50.0 + min((score / max_abs) * 44.0, 44.0)
    else:
        status = "Away from Urgent"
        status_color = "#3a9d8f"
        marker_pct = 50.0 - min((abs(score) / max_abs) * 44.0, 44.0)

    sign_str = f"{score:+.2f}"
    return f"""
    <div class="factor-tile">
        <div style="font-size:0.76rem;font-weight:700;color:#475569;white-space:nowrap;overflow:hidden;text-overflow:ellipsis;" title="{item['feature']}">
            {item['feature']}
        </div>
        <div class="factor-val" style="color:{status_color};">{sign_str}</div>
        <div style="font-size:0.74rem;font-weight:700;color:{status_color};">{status}</div>
        <div class="scale-track">
            <div class="scale-marker" style="left:{marker_pct:.1f}%;"></div>
        </div>
    </div>
    """


def render_uncertainty_card_html(
    confidence,
    n_samples,
    is_tree=True,
    quality_warnings=None,
    stability_score=None,
):
    # Conservative calibrated display so we never show a bare "100% confidence"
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
            f'<div style="font-size:0.79rem;color:#9a3412;margin-top:6px;">'
            f'<b>Input Quality Warning:</b> {joined}</div>'
        )

    caveat_text = (
        "Decision-tree leaf probabilities are uncalibrated and can be overconfident when a leaf has few samples or relies on proxy labels."
        if is_tree
        else "Random Forest probabilities reflect ensemble voting over proxy labels and are not calibrated clinical risk probabilities."
    )

    marker_pct = min(max(confidence * 100, 6), 94)
    return f"""
    <div class="glass-card">
        <div style="display:flex;justify-content:space-between;align-items:center;gap:8px;flex-wrap:wrap;">
            <div class="section-label" style="margin:0;">Uncertainty & Calibration</div>
            <span style="font-size:0.8rem;font-weight:700;color:#0f2547;">{conf_label}</span>
        </div>
        <div style="font-size:0.88rem;font-weight:600;color:#0f2547;margin-top:6px;">
            {metric_desc} · Estimated range {conservative_low}%–{conservative_high}%{stability_line}
        </div>
        <div class="scale-track" style="background:linear-gradient(90deg, #d64545 0%, #f0a33a 45%, #3a9d8f 100%);margin-top:10px;">
            <div class="scale-marker" style="left:{marker_pct:.1f}%;"></div>
        </div>
        <div style="display:flex;justify-content:space-between;font-size:0.72rem;color:#64748b;margin-top:5px;">
            <span>High Uncertainty</span>
            <span>Decision Boundary</span>
            <span>Higher Consistency</span>
        </div>
        {quality_html}
        <div style="font-size:0.79rem;color:#475569;margin-top:8px;">
            <b>Caveat:</b> {caveat_text}
        </div>
    </div>
    """


def render_mislead_card_html(conflicts):
    items_html = "".join(f"<li>{c}</li>" for c in conflicts)
    return f"""
    <div class="mislead-card">
        <div style="font-size:0.82rem;font-weight:800;color:#9a3412;">
            ⚠ Why This Explanation Could Mislead
        </div>
        <ul style="margin:6px 0 0;padding-left:18px;font-size:0.8rem;color:#7c2d12;line-height:1.45;">
            {items_html}
        </ul>
    </div>
    """
