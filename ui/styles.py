"""Design tokens and CSS overrides for MediTriage."""

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

:root {
    color-scheme: light;
    --navy: #0f2547;
    --primary-blue: #2f5bd0;
    --teal: #3a9d8f;
    --amber: #f0a33a;
    --orange: #ee7b30;
    --red: #d64545;
    --text-main: #0f172a;
    --text-muted: #475569;
    --card-border: rgba(15, 37, 71, 0.08);
    --card-shadow: 0 8px 30px rgba(15, 37, 71, 0.08);
}

#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}

.stApp, [data-testid="stAppViewContainer"] {
    background: radial-gradient(circle at 18% 15%, #1e3a8a 0%, #0f2a4a 48%, #0b1b3a 100%) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-main) !important;
}

/* Single large frosted-glass app frame */
section.main > div.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 1400px !important;
    margin: 1.5rem auto 2.25rem auto !important;
    padding: 1.5rem 1.75rem 2rem 1.75rem !important;
    background: rgba(255, 255, 255, 0.88) !important;
    backdrop-filter: blur(20px) !important;
    -webkit-backdrop-filter: blur(20px) !important;
    border-radius: 28px !important;
    border: 1px solid rgba(255, 255, 255, 0.55) !important;
    box-shadow: 0 24px 64px rgba(6, 15, 36, 0.45) !important;
}

/* Typography */
h1, h2, h3, h4, p, li, label, span,
[data-testid="stWidgetLabel"],
[data-testid="stWidgetLabel"] p,
[data-testid="stMarkdownContainer"] p,
[data-testid="stCaptionContainer"] p {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-main) !important;
}
[data-testid="stCaptionContainer"] p {
    color: var(--text-muted) !important;
    font-size: 0.82rem !important;
}

.section-label {
    font-size: 11px;
    font-weight: 700;
    text-transform: uppercase;
    letter-spacing: 0.08em;
    color: #64748b !important;
    margin-bottom: 8px;
}

/* Top bar */
.mt-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding-bottom: 14px;
    margin-bottom: 16px;
    border-bottom: 1px solid rgba(15, 37, 71, 0.08);
    flex-wrap: wrap;
}
.mt-brand {
    display: flex;
    align-items: center;
    gap: 10px;
}
.mt-logo {
    width: 38px;
    height: 38px;
    border-radius: 12px;
    background: linear-gradient(135deg, #0f2547, #2f5bd0);
    color: #ffffff;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 18px;
    box-shadow: 0 4px 12px rgba(47, 91, 208, 0.28);
}
.mt-brand-name {
    font-size: 1.12rem;
    font-weight: 800;
    color: #0f2547;
    line-height: 1.1;
}
.mt-brand-sub {
    font-size: 0.74rem;
    color: #475569;
}
.mt-status-group {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}
.mt-pill {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 6px 12px;
    border-radius: 999px;
    background: rgba(255, 255, 255, 0.85);
    border: 1px solid rgba(15, 37, 71, 0.1);
    font-size: 0.76rem;
    font-weight: 600;
    color: #0f172a;
}
.mt-dot {
    width: 8px;
    height: 8px;
    border-radius: 50%;
    display: inline-block;
}
.mt-avatar {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: linear-gradient(135deg, #2f5bd0, #3a9d8f);
    color: #ffffff;
    font-size: 0.78rem;
    font-weight: 700;
    display: inline-flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 3px 8px rgba(15, 37, 71, 0.15);
}

/* Left icon rail */
.mt-rail {
    display: flex;
    flex-direction: column;
    align-items: center;
    gap: 10px;
    padding: 12px 6px;
    background: rgba(255, 255, 255, 0.72);
    border: 1px solid var(--card-border);
    border-radius: 20px;
    box-shadow: var(--card-shadow);
}
.mt-rail-item {
    width: 40px;
    height: 40px;
    border-radius: 12px;
    display: flex;
    align-items: center;
    justify-content: center;
    color: #64748b;
    font-size: 16px;
    background: transparent;
}
.mt-rail-item.active {
    background: #0f2547;
    color: #ffffff;
    box-shadow: 0 4px 12px rgba(15, 37, 71, 0.25);
}

/* Centered pill navigation & audience pills */
div[data-testid="stRadio"] > div[role="radiogroup"] {
    display: flex;
    flex-direction: row;
    flex-wrap: wrap;
    gap: 4px;
    background: rgba(15, 37, 71, 0.06);
    border: 1px solid rgba(15, 37, 71, 0.08);
    padding: 4px;
    border-radius: 999px;
    width: fit-content;
    margin: 0 auto 12px auto;
}
div[data-testid="stRadio"] > div[role="radiogroup"] label {
    background: transparent !important;
    border-radius: 999px !important;
    padding: 6px 16px !important;
    margin: 0 !important;
    cursor: pointer;
}
div[data-testid="stRadio"] > div[role="radiogroup"] label > div:first-child {
    display: none !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"] label p {
    font-size: 0.84rem !important;
    font-weight: 600 !important;
    color: #475569 !important;
    margin: 0 !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) {
    background: #0f2547 !important;
    box-shadow: 0 3px 10px rgba(15, 37, 71, 0.2) !important;
}
div[data-testid="stRadio"] > div[role="radiogroup"] label:has(input:checked) p {
    color: #ffffff !important;
}

/* Glass cards */
.glass-card {
    background: rgba(255, 255, 255, 0.82);
    border: 1px solid var(--card-border);
    border-radius: 18px;
    padding: 20px;
    box-shadow: var(--card-shadow);
    margin-bottom: 14px;
}

/* Hero X-ray container with floating toast & zoom controls */
.hero-xray-box {
    position: relative;
    border-radius: 20px;
    overflow: hidden;
    background: radial-gradient(circle at center, #1a2738 0%, #09111d 100%);
    padding: 12px;
    box-shadow: 0 12px 32px rgba(15, 37, 71, 0.22);
    margin-bottom: 12px;
}
.hero-xray-box img {
    width: 100%;
    display: block;
    border-radius: 14px;
    object-fit: contain;
    max-height: 430px;
}
.hero-zoom-controls {
    position: absolute;
    right: 22px;
    bottom: 22px;
    display: flex;
    flex-direction: column;
    gap: 8px;
    z-index: 4;
}
.zoom-btn {
    width: 34px;
    height: 34px;
    border-radius: 50%;
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(8px);
    border: 1px solid rgba(15, 37, 71, 0.12);
    color: #0f2547;
    font-weight: 700;
    font-size: 14px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-shadow: 0 4px 12px rgba(0, 0, 0, 0.2);
}
.hero-insight-toast {
    position: absolute;
    left: 22px;
    bottom: 22px;
    max-width: 280px;
    background: rgba(255, 255, 255, 0.88);
    backdrop-filter: blur(14px);
    -webkit-backdrop-filter: blur(14px);
    border: 1px solid rgba(255, 255, 255, 0.7);
    border-radius: 16px;
    padding: 12px 14px;
    box-shadow: 0 10px 28px rgba(9, 17, 29, 0.28);
    z-index: 4;
}
.toast-head {
    display: flex;
    align-items: center;
    gap: 8px;
    font-weight: 700;
    font-size: 0.84rem;
    color: #0f2547;
}
.toast-body {
    font-size: 0.78rem;
    color: #334155;
    margin-top: 4px;
    line-height: 1.35;
}

/* Empty-state hero placeholder */
.empty-hero {
    background: linear-gradient(145deg, #f8fbff 0%, #eaf2fc 100%);
    border: 1.5px dashed rgba(47, 91, 208, 0.3);
    border-radius: 20px;
    padding: 28px 20px;
    text-align: center;
    margin-bottom: 12px;
}
.step-chips {
    display: flex;
    justify-content: center;
    gap: 8px;
    flex-wrap: wrap;
    margin-top: 14px;
}
.step-chip {
    background: #ffffff;
    border: 1px solid var(--card-border);
    border-radius: 999px;
    padding: 5px 11px;
    font-size: 0.75rem;
    font-weight: 600;
    color: #0f2547;
}

/* Tier header & 4-segment bar */
.tier-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    flex-wrap: wrap;
    gap: 10px;
    margin-bottom: 12px;
}
.tier-title {
    font-size: 1.24rem;
    font-weight: 800;
    color: #0f2547;
}
.tier-bar-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    background: #ffffff;
    border: 1px solid var(--card-border);
    border-radius: 999px;
    padding: 6px 12px;
}
.tier-segs {
    display: flex;
    gap: 4px;
    width: 128px;
}
.tier-seg {
    height: 6px;
    flex: 1;
    border-radius: 999px;
    background: #e2e8f0;
}

/* Hero metric card */
.hero-metric-row {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    flex-wrap: wrap;
}
.tier-ring {
    display: inline-flex;
    align-items: center;
    gap: 12px;
}
.ring-badge {
    width: 52px;
    height: 52px;
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 800;
    font-size: 1.05rem;
}

/* Key Areas of Concern factor tiles */
.factor-tile {
    background: rgba(255, 255, 255, 0.9);
    border: 1px solid var(--card-border);
    border-radius: 16px;
    padding: 14px;
    box-shadow: 0 4px 14px rgba(15, 37, 71, 0.05);
    height: 100%;
}
.factor-val {
    font-size: 1.2rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    margin: 4px 0;
}
.scale-track {
    position: relative;
    height: 8px;
    border-radius: 999px;
    background: linear-gradient(90deg, #3a9d8f 0%, #f0a33a 50%, #d64545 100%);
    margin-top: 8px;
}
.scale-marker {
    position: absolute;
    top: -4px;
    width: 15px;
    height: 15px;
    border-radius: 50%;
    background: #ffffff;
    border: 3px solid #0f2547;
    transform: translateX(-50%);
    box-shadow: 0 2px 5px rgba(0, 0, 0, 0.25);
}

/* Mislead / limitations callout */
.mislead-card {
    background: linear-gradient(135deg, #fffbeb 0%, #fff7ed 100%);
    border: 1px solid rgba(238, 123, 48, 0.35);
    border-left: 4px solid #ee7b30;
    border-radius: 16px;
    padding: 14px 16px;
    margin-top: 10px;
    margin-bottom: 12px;
}

/* Light-theme widget overrides */
[data-baseweb="input"] > div,
[data-baseweb="select"] > div,
[data-baseweb="textarea"] > div,
[data-testid="stNumberInput"] div[data-baseweb="input"] > div {
    background-color: #ffffff !important;
    border: 1px solid rgba(15, 37, 71, 0.16) !important;
    border-radius: 10px !important;
    color: #0f172a !important;
}
[data-baseweb="input"] input,
[data-baseweb="select"] input,
[data-baseweb="select"] span,
[data-baseweb="select"] div,
[data-baseweb="textarea"] textarea,
[data-testid="stNumberInput"] input {
    color: #0f172a !important;
    -webkit-text-fill-color: #0f172a !important;
    background-color: transparent !important;
}
[data-baseweb="select"] svg,
[data-testid="stNumberInput"] button svg {
    fill: #0f2547 !important;
    color: #0f2547 !important;
}
[data-testid="stNumberInput"] button {
    background-color: #f1f5f9 !important;
    color: #0f2547 !important;
}
ul[data-baseweb="menu"], [data-baseweb="popover"] > div {
    background-color: #ffffff !important;
    color: #0f172a !important;
}
ul[data-baseweb="menu"] li {
    color: #0f172a !important;
    background-color: #ffffff !important;
}
[data-baseweb="tag"] {
    background-color: #e0e7ff !important;
    color: #1e3a8a !important;
    border: 1px solid #c7d2fe !important;
}
[data-baseweb="tag"] span {
    color: #1e3a8a !important;
}

[data-testid="stFileUploader"] section {
    background: #ffffff !important;
    border: 1.5px dashed rgba(47, 91, 208, 0.35) !important;
    border-radius: 14px !important;
}
[data-testid="stFileUploader"] section * {
    color: #0f172a !important;
}
[data-testid="stFileUploader"] small {
    color: #475569 !important;
    opacity: 1 !important;
}
[data-testid="stFileUploader"] button {
    background-color: #eff6ff !important;
    color: #1e3a8a !important;
    border: 1px solid #bfdbfe !important;
    font-weight: 600 !important;
}

div.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #0f2547, #2f5bd0) !important;
    color: #ffffff !important;
    border: 0 !important;
    border-radius: 12px !important;
    font-weight: 700 !important;
    min-height: 2.65rem !important;
    box-shadow: 0 6px 16px rgba(47, 91, 208, 0.25) !important;
}
div.stButton > button[kind="primary"] p,
div.stButton > button[kind="primary"] span {
    color: #ffffff !important;
}
div.stButton > button[kind="secondary"] {
    background: #ffffff !important;
    color: #0f2547 !important;
    border: 1px solid rgba(15, 37, 71, 0.16) !important;
    border-radius: 12px !important;
    font-weight: 600 !important;
}
</style>
"""
