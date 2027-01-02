"""
src/styles.py
Centralised CSS for the Fraud Detection Dashboard.
Import and call inject_global_css() at the top of each page.
"""

import base64
from pathlib import Path
import streamlit as st

# ── Palette (mirrors visualizations.py) ─────────────────────────────────────
PALETTE = {
    "fraud":   "#E88F86",
    "legit":   "#87ACC3",
    "accent":  "#90C9B3",
    "warn":    "#EFBA79",
    "bg":      "#101C24",
    "surface": "#192932",
    "surface2":"#14242D",
    "border":  "rgba(135,172,195,0.25)",
    "text":    "#F2F6F6",
    "muted":   "#ACBFC8",
}

GLOBAL_CSS = """
<style>
/* ── Google Font ──────────────────────────────────────────── */

html, body, [class*="css"], .stApp {
    font-family: system-ui, -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif !important;
}

/* ── Scrollbar ───────────────────────────────────────────── */
::-webkit-scrollbar { width: 6px; height: 6px; }
::-webkit-scrollbar-track { background: #14242D; }
::-webkit-scrollbar-thumb { background: rgba(135,172,195,0.5); border-radius: 3px; }

/* ── Sidebar ─────────────────────────────────────────────── */
[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #101C24 0%, #14242D 100%) !important;
    border-right: 1px solid rgba(135,172,195,0.15) !important;
}
[data-testid="stSidebar"] .stMarkdown h3 {
    color: #87ACC3;
    font-weight: 700;
    letter-spacing: -0.02em;
}

/* ── Main content background ─────────────────────────────── */
.stApp { background: #101C24; }

/* ── Metric cards ────────────────────────────────────────── */
[data-testid="metric-container"] {
    background: linear-gradient(135deg, #192932 0%, #14242D 100%);
    border: 1px solid rgba(135,172,195,0.25);
    border-radius: 16px;
    padding: 1.1rem 1.5rem;
    box-shadow: 0 4px 24px rgba(0,0,0,0.4), inset 0 1px 0 rgba(255,255,255,0.04);
    transition: box-shadow 0.2s ease, transform 0.2s ease;
}
[data-testid="metric-container"]:hover {
    box-shadow: 0 8px 32px rgba(135,172,195,0.2);
    transform: translateY(-2px);
}
[data-testid="metric-container"] [data-testid="stMetricLabel"] {
    font-size: 0.8rem !important;
    color: #ACBFC8 !important;
    font-weight: 500 !important;
    letter-spacing: 0.05em;
    text-transform: uppercase;
}
[data-testid="metric-container"] [data-testid="stMetricValue"] {
    font-size: 1.7rem !important;
    font-weight: 700 !important;
    color: #F2F6F6 !important;
}
[data-testid="metric-container"] [data-testid="stMetricDelta"] {
    font-size: 0.78rem !important;
}

/* ── Buttons ─────────────────────────────────────────────── */
.stButton > button[kind="primary"] {
    background: linear-gradient(135deg, #87ACC3, #5A52E0) !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    letter-spacing: 0.02em;
    box-shadow: 0 4px 15px rgba(135,172,195,0.4) !important;
    transition: all 0.2s ease !important;
}
.stButton > button[kind="primary"]:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 8px 25px rgba(135,172,195,0.6) !important;
}

/* ── Tabs ────────────────────────────────────────────────── */
[data-testid="stTabs"] button {
    border-radius: 8px 8px 0 0;
    font-weight: 600 !important;
    letter-spacing: 0.02em;
    transition: color 0.2s ease;
}
[data-testid="stTabs"] button[aria-selected="true"] {
    color: #87ACC3 !important;
    border-bottom: 2px solid #87ACC3 !important;
}

/* ── Expander ────────────────────────────────────────────── */
[data-testid="stExpander"] {
    background: linear-gradient(135deg, #192932, #14242D);
    border: 1px solid rgba(135,172,195,0.2);
    border-radius: 12px;
}
[data-testid="stExpander"] summary {
    font-weight: 600;
    color: #F2F6F6;
}

/* ── Info / Warning / Error boxes ────────────────────────── */
[data-testid="stAlert"] {
    border-radius: 12px !important;
    border-left-width: 4px !important;
}

/* ── Dataframe ───────────────────────────────────────────── */
[data-testid="stDataFrame"] iframe,
[data-testid="stDataFrameGlide"] {
    border-radius: 12px;
    border: 1px solid rgba(135,172,195,0.2);
}

/* ── Select / Slider ─────────────────────────────────────── */
[data-testid="stSlider"] .stSlider > div > div > div {
    background: #87ACC3;
}

/* ── Shared utility classes ──────────────────────────────── */
.hero {
    background: linear-gradient(135deg, #101C24 0%, #192932 50%, #0d1020 100%);
    border: 1px solid rgba(135,172,195,0.3);
    border-radius: 20px;
    padding: 2.5rem 3rem;
    margin-bottom: 2rem;
    box-shadow: 0 8px 40px rgba(135,172,195,0.12), inset 0 1px 0 rgba(255,255,255,0.04);
    position: relative;
    overflow: hidden;
}
.hero::before {
    content: '';
    position: absolute;
    top: -50%; left: -20%;
    width: 60%; height: 200%;
    background: radial-gradient(ellipse, rgba(135,172,195,0.08) 0%, transparent 70%);
    pointer-events: none;
}
.hero h1 {
    font-size: 2.6rem; font-weight: 650;
    color: #F2F6F6;
    margin: 0; letter-spacing: -0.03em; line-height: 1.1;
}
.hero p { color: #ACBFC8; font-size: 1.05rem; margin-top: 0.6rem; line-height: 1.6; }
.hero .hero-sub { color: #ACBFC8; }

.section-title {
    font-size: 1.2rem; font-weight: 700; color: #87ACC3;
    border-left: 4px solid #87ACC3; padding-left: 0.75rem;
    margin: 1.5rem 0 1rem 0; letter-spacing: -0.01em;
}

.badge {
    display: inline-flex; align-items: center; gap: 4px;
    background: rgba(135,172,195,0.15);
    border: 1px solid rgba(135,172,195,0.4);
    border-radius: 8px;
    padding: 0.25rem 0.75rem;
    font-size: 0.82rem; color: #87ACC3;
    margin: 0.2rem; font-weight: 500;
    transition: background 0.2s;
}
.badge:hover { background: rgba(135,172,195,0.25); }

.badge-green {
    background: rgba(144,201,179,0.15);
    border-color: rgba(144,201,179,0.4);
    color: #90C9B3;
}
.badge-red {
    background: rgba(232,143,134,0.15);
    border-color: rgba(232,143,134,0.4);
    color: #E88F86;
}

.card {
    background: linear-gradient(135deg, #192932 0%, #14242D 100%);
    border: 1px solid rgba(135,172,195,0.2);
    border-radius: 16px;
    padding: 1.5rem 2rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 20px rgba(0,0,0,0.3);
    transition: border-color 0.2s ease, box-shadow 0.2s ease;
}
.card:hover {
    border-color: rgba(135,172,195,0.4);
    box-shadow: 0 8px 32px rgba(135,172,195,0.1);
}

.card-accent {
    border-left: 4px solid #87ACC3;
}

.tag {
    display: inline-block;
    background: rgba(135,172,195,0.15);
    border: 1px solid rgba(135,172,195,0.35);
    border-radius: 6px;
    padding: 0.2rem 0.65rem;
    font-size: 0.78rem; color: #87ACC3;
    margin: 0.2rem; font-weight: 500;
}

.fraud-box {
    background: linear-gradient(135deg, rgba(232,143,134,0.15), rgba(232,143,134,0.05));
    border: 1px solid #E88F86;
    border-radius: 16px; padding: 1.5rem; text-align: center;

}
.safe-box {
    background: linear-gradient(135deg, rgba(135,172,195,0.15), rgba(135,172,195,0.05));
    border: 1px solid #87ACC3;
    border-radius: 16px; padding: 1.5rem; text-align: center;

}
@keyframes pulse-red {
    0%, 100% { box-shadow: 0 0 0 0 rgba(232,143,134,0.3); }
    50%       { box-shadow: 0 0 0 8px rgba(232,143,134,0); }
}
@keyframes pulse-blue {
    0%, 100% { box-shadow: 0 0 0 0 rgba(135,172,195,0.3); }
    50%       { box-shadow: 0 0 0 8px rgba(135,172,195,0); }
}
.prob-label { font-size: 2.5rem; font-weight: 800; margin: 0; letter-spacing: -0.02em; }

.stat-row {
    display: flex; gap: 1rem; flex-wrap: wrap; margin-bottom: 1rem;
}
.stat-pill {
    background: rgba(135,172,195,0.12);
    border: 1px solid rgba(135,172,195,0.3);
    border-radius: 50px;
    padding: 0.4rem 1rem;
    font-size: 0.85rem; color: #F2F6F6;
    font-weight: 500;
}

.footer {
    text-align: center;
    color: #A3B5BC;
    font-size: 0.78rem;
    padding: 2rem 0 1rem;
    border-top: 1px solid rgba(135,172,195,0.1);
    margin-top: 2rem;
}
/* FraudShield reviewer visual system */
.stApp { background:#101c24; }
[data-testid="stSidebar"] { background:#14242d!important;border-right:1px solid #334953!important; }
[data-testid="stSidebarNav"] { padding-top:.4rem; }
[data-testid="stSidebar"] a { color:#d7e3e8!important; }
[data-testid="stSidebar"] a[aria-current="page"] { background:#274653!important;border-radius:7px; }
[data-testid="stMainBlockContainer"] { padding-top:2.7rem; max-width:1350px; }
[data-testid="stMetric"],[data-testid="metric-container"] { min-width:0;background:#192932;border:1px solid #3c515a;border-radius:8px;padding:.9rem;box-shadow:none!important;transform:none!important; }
[data-testid="stMetricLabel"] p {font-size:.79rem;white-space:normal;color:#c1d2d8}
[data-testid="stMetricValue"] {font-size:clamp(1.4rem,2vw,2.0rem);font-weight:600;font-variant-numeric:tabular-nums}
[data-testid="stButton"] button,[data-testid="stPageLink"] a { min-height:44px; }
[data-testid="stPageLink"] a {border:1px solid #435b65;border-radius:8px;padding:.6rem .8rem;display:flex;color:#d9e9ed;background:#182e38}
[data-testid="stPageLink"] a:hover {background:#26434f;border-color:#87acc3}
a:focus-visible,button:focus-visible,input:focus-visible,textarea:focus-visible,select:focus-visible,summary:focus-visible {outline:3px solid #efba79!important;outline-offset:3px!important}
.risk-kicker {display:flex;align-items:center;justify-content:space-between;gap:10px;text-transform:uppercase;font-size:.74rem;color:#b7c9d1;letter-spacing:.14em;font-weight:620;margin-bottom:13px}
.risk-kicker span:last-child{color:#efba79}
.risk-hero {display:grid;grid-template-columns:minmax(0,1fr) minmax(220px,.65fr);padding:clamp(22px,3.2vw,38px);gap:25px;border:1px solid #42606c;background:#213b46;border-radius:10px;color:#eaf2ee;align-items:center;}
.risk-hero h1 {font-family:Georgia, "Times New Roman", serif!important;font-size:clamp(2.8rem,4.7vw,4.6rem);line-height:.98;letter-spacing:-.065em;color:#f3f4ed;font-weight:400;margin:.3rem 0 1rem;padding:0}
.risk-hero h1 em {color:#efba79;font-weight:400}
.risk-hero p{font-size:.94rem;line-height:1.65;color:#d1e0df;margin:0;max-width:440px}
.risk-hero .risk-eyebrow{font-size:.68rem;font-weight:700;letter-spacing:.16em;color:#b9d1da}
.risk-figure {background:#142c36;border:1px solid #4b6874;border-radius:8px;overflow:hidden;display:grid;justify-items:center;align-content:center;min-height:190px;padding:16px;gap:12px}
.risk-figure svg{max-width:100%;height:auto}
.risk-figure span{color:#cadce1;font-size:.72rem;text-align:center}
.risk-brand {display:flex;gap:12px;align-items:center;margin:.8rem 0 1.4rem}
.risk-brand img {width:44px;height:44px;flex:0 0 auto}
.risk-brand strong {font-size:1.08rem;font-weight:680;letter-spacing:-.04em;color:#f3f6f3}
.risk-brand small {display:block;font-size:.6rem;letter-spacing:.15em;color:#b5c8cf}
.section-title{font-size:1.3rem;font-weight:680;text-transform:none;color:#e4eff1;border-left:3px solid #efba79}
.hero,.card,[data-testid="stExpander"] {background:#192932;border-radius:9px;box-shadow:none!important;transform:none!important;}
.hero::before {display:none}
.stButton>button[kind="primary"] {background:#87acc3!important;color:#14242d!important;box-shadow:none!important;transform:none!important;}
.fraud-box,.safe-box {animation:none!important;background:#1d313a;border-radius:8px}
.stat-pill,.badge,.tag {border-radius:5px;font-size:.78rem;}
@media (max-width:700px) {
  [data-testid="stMainBlockContainer"]{padding:2.9rem .8rem 1rem!important;}
  .risk-hero {grid-template-columns:1fr;gap:14px;padding:22px;}
  .risk-figure {min-height:142px;padding:10px;}
  .risk-kicker {font-size:.64rem;letter-spacing:.08em;}
  .hero {padding:1.2rem;}
  .hero h1 {font-size:1.8rem;}
  [data-testid="stHorizontalBlock"] {flex-wrap:wrap!important;gap:.6rem!important;}
  [data-testid="stHorizontalBlock"] > [data-testid="stColumn"] {flex:1 1 100%!important;min-width:0!important;max-width:100%!important;}
}
@media (prefers-reduced-motion:reduce) {*,*::before,*::after{animation-duration:.01ms!important;animation-iteration-count:1!important;transition:none!important;}}
</style>
"""


def inject_global_css():
    """Inject the shared CSS into the current Streamlit page."""
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def render_brand():
    """Use a bundled original emblem without any external request."""
    asset = Path(__file__).resolve().parents[1] / "assets" / "fraudshield.svg"
    encoded = base64.b64encode(asset.read_bytes()).decode("ascii")
    st.markdown(
        f'<div class="risk-brand"><img src="data:image/svg+xml;base64,{encoded}" alt=""><div>'
        '<strong>FraudShield</strong><small>RISK INTELLIGENCE</small></div></div>',
        unsafe_allow_html=True,
    )


def section_title(text: str):
    """Render a styled section heading."""
    st.markdown(f'<p class="section-title">{text}</p>', unsafe_allow_html=True)


def footer():
    """Render the shared footer."""
    st.markdown(
        '<div class="footer">Janmejay Singh Rathore &nbsp;·&nbsp; '
        'FraudShield &nbsp;·&nbsp; Research workspace · Advisory only</div>',
        unsafe_allow_html=True,
    )
