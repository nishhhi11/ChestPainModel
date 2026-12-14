"""Design tokens and CSS overrides for MediTriage."""

APP_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

:root {
    color-scheme: light;
    --bg-app: #E9EDE8;
    --card-bg: #FFFFFF;
    --text-main: #1F2A24;
    --text-muted: #4E5D55;
    --accent: #3F6B57;
    --border-thin: 1px solid #CFD6CE;
}

#MainMenu, footer, header[data-testid="stHeader"] {
    visibility: hidden;
    height: 0;
}

.stApp, [data-testid="stAppViewContainer"] {
    background: var(--bg-app) !important;
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif !important;
    color: var(--text-main) !important;
}

section.main > div.block-container,
[data-testid="stMainBlockContainer"] {
    max-width: 1320px !important;
    padding: 1.25rem 1.5rem 2rem 1.5rem !important;
}

/* Typography — never override Streamlit Material icon spans */
h1, h2, h3, h4, p, li,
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
    font-size: 0.78rem;
    font-weight: 700;
    color: var(--text-muted) !important;
    margin-bottom: 8px;
}

/* Top bar */
.mt-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 12px;
    margin-bottom: 14px;
    border-bottom: var(--border-thin);
}
.mt-brand {
    display: flex;
    align-items: center;
    gap: 10px;
}
.mt-logo {
    width: 10px;
    height: 32px;
    border-radius: 6px;
    background: var(--accent);
}
.mt-brand-name {
    font-size: 1.12rem;
    font-weight: 700;
    color: var(--text-main);
    line-height: 1.15;
}
.mt-brand-sub {
    font-size: 0.76rem;
    color: var(--text-muted);
}

/* Flat white cards with 6px corners, thin borders, and no overlap */
.glass-card {
    background: var(--card-bg);
    border: var(--border-thin);
    border-radius: 6px;
    padding: 16px;
    margin-bottom: 12px;
    box-shadow: none;
    box-sizing: border-box;
    width: 100%;
    overflow: hidden;
}

/* Black X-ray preview container */
.hero-xray-box {
    border-radius: 6px;
    border: var(--border-thin);
    overflow: hidden;
    background: #000000;
    padding: 8px;
    margin-bottom: 10px;
    min-height: 180px;
    display: flex;
    align-items: center;
    justify-content: center;
    box-sizing: border-box;
    width: 100%;
}
.hero-xray-box img {
    width: 100%;
    display: block;
    border-radius: 6px;
    object-fit: contain;
    max-height: 360px;
}
.hero-xray-empty {
    color: #B6C0BA;
    font-size: 0.84rem;
    font-weight: 500;
    padding: 48px 16px;
    text-align: center;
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
    font-size: 1.15rem;
    font-weight: 700;
    color: var(--text-main);
}
.tier-bar-pill {
    display: flex;
    align-items: center;
    gap: 8px;
    background: var(--card-bg);
    border: var(--border-thin);
    border-radius: 6px;
    padding: 6px 12px;
}
.tier-segs {
    display: flex;
    gap: 4px;
    width: 104px;
}
.tier-seg {
    height: 6px;
    flex: 1;
    border-radius: 6px;
    background: #D8DFD9;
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
    width: 44px;
    height: 44px;
    border-radius: 6px;
    display: flex;
    align-items: center;
    justify-content: center;
    font-weight: 700;
    font-size: 1rem;
}

/* Factor tiles — natural block flow prevents card overlap */
.factor-tile {
    background: var(--card-bg);
    border: var(--border-thin);
    border-radius: 6px;
    padding: 12px;
    margin-bottom: 12px;
    box-shadow: none;
    box-sizing: border-box;
    width: 100%;
    overflow: hidden;
}
.factor-val {
    font-size: 1.1rem;
    font-weight: 700;
    font-variant-numeric: tabular-nums;
    margin: 4px 0;
}
.scale-track {
    position: relative;
    height: 6px;
    border-radius: 6px;
    background: #D8DFD9;
    margin-top: 10px;
    margin-bottom: 4px;
}
.scale-marker {
    position: absolute;
    top: -4px;
    width: 12px;
    height: 12px;
    border-radius: 6px;
    background: var(--card-bg);
    border: 2px solid var(--text-main);
    transform: translateX(-50%);
}

/* Mislead / caveat callout */
.mislead-card {
    background: var(--card-bg);
    border: var(--border-thin);
    border-left: 3px solid var(--accent);
    border-radius: 6px;
    padding: 14px 16px;
    margin-bottom: 12px;
    box-shadow: none;
    box-sizing: border-box;
    width: 100%;
    overflow: hidden;
}

/* Flat widget overrides */
[data-baseweb="input"] > div,
[data-baseweb="select"] > div,
[data-baseweb="textarea"] > div,
[data-testid="stNumberInput"] div[data-baseweb="input"] > div {
    background-color: #FFFFFF !important;
    border: var(--border-thin) !important;
    border-radius: 6px !important;
    color: var(--text-main) !important;
    box-shadow: none !important;
}
[data-baseweb="input"] input,
[data-baseweb="select"] input,
[data-baseweb="select"] div,
[data-baseweb="textarea"] textarea,
[data-testid="stNumberInput"] input {
    color: var(--text-main) !important;
    -webkit-text-fill-color: var(--text-main) !important;
    background-color: transparent !important;
}
[data-baseweb="select"] svg,
[data-testid="stNumberInput"] button svg {
    fill: var(--text-main) !important;
    color: var(--text-main) !important;
}
[data-testid="stNumberInput"] button {
    background-color: #F4F6F3 !important;
    color: var(--text-main) !important;
}
ul[data-baseweb="menu"], [data-baseweb="popover"] > div {
    background-color: #FFFFFF !important;
    color: var(--text-main) !important;
    border: var(--border-thin) !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}
ul[data-baseweb="menu"] li {
    color: var(--text-main) !important;
    background-color: #FFFFFF !important;
}
[data-baseweb="tag"] {
    background-color: #E9EDE8 !important;
    color: var(--text-main) !important;
    border: var(--border-thin) !important;
    border-radius: 6px !important;
}
[data-baseweb="tag"] span {
    color: var(--text-main) !important;
}

[data-testid="stFileUploader"] section {
    background: #FFFFFF !important;
    border: var(--border-thin) !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}
[data-testid="stFileUploader"] small {
    color: var(--text-muted) !important;
    opacity: 1 !important;
}
[data-testid="stFileUploader"] button {
    background-color: var(--accent) !important;
    color: #FFFFFF !important;
    border: 0 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
}

div.stButton > button[kind="primary"] {
    background: var(--accent) !important;
    color: #FFFFFF !important;
    border: 0 !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    min-height: 2.5rem !important;
    box-shadow: none !important;
}
div.stButton > button[kind="primary"]:disabled {
    opacity: 0.45 !important;
    cursor: not-allowed !important;
}
div.stButton > button[kind="primary"] p {
    color: #FFFFFF !important;
}
div.stButton > button[kind="secondary"] {
    background: #FFFFFF !important;
    color: var(--text-main) !important;
    border: var(--border-thin) !important;
    border-radius: 6px !important;
    font-weight: 600 !important;
    box-shadow: none !important;
}

div[data-testid="stExpander"] {
    background: #FFFFFF !important;
    border: var(--border-thin) !important;
    border-radius: 6px !important;
    box-shadow: none !important;
}
</style>
"""
