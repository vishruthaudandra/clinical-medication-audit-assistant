# app.py — MedAudit
# Fixes: no fake nav links, waterfall chart, nudge override, audit export, drug interactions

import logging
import streamlit as st
import os, sys, json, html, textwrap
from datetime import datetime
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "src"))

from intake_agent import extract_profile, format_profile_summary
from librarian_agent import build_vector_db, retrieve_rules, retrieve_drug_labels, retrieve_grounding_evidence, retrieve_evidence, find_similar_cases
from verification_agent import verify_drugs, format_verification_summary, get_interactions, check_contraindications
from auditor_agent import audit, chat_with_report
from nudge_override_manager import override_manager

logger = logging.getLogger(__name__)

st.set_page_config(page_title="MedAudit", page_icon="", layout="wide",
                   initial_sidebar_state="collapsed")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=Playfair+Display:ital,wght@0,700;0,800;1,700;1,800&display=swap');

*, html, body, [class*="css"] { font-family: 'Inter', sans-serif; margin: 0; padding: 0; }
body, .main, .block-container {
    background-color: #0d1f2d !important;
    color: #BDDDFC; padding: 0 !important; max-width: 100% !important;
}
.block-container { padding: 0 !important; }

.nav {
    position: fixed; top: 0; left: 0; right: 0; z-index: 100;
    background: rgba(13,31,45,0.97); backdrop-filter: blur(8px);
    border-bottom: 1px solid #1e3545;
    display: flex; align-items: center; justify-content: space-between;
    padding: 0 2.5rem; height: 56px;
}
.nav-logo {
    font-family: 'Playfair Display', serif;
    font-size: 1.25rem; font-weight: 700;
    color: #BDDDFC; font-style: italic;
}
.nav-right { display: flex; align-items: center; gap: 1rem; }
.status-dot { width: 7px; height: 7px; border-radius: 50%; background: #88BDF2; display: inline-block; margin-right: 6px; }
.system-ready { font-size: 0.72rem; font-weight: 600; letter-spacing: 1.5px; color: #6A89A7; }

.landing {
    min-height: 100vh;
    background: radial-gradient(ellipse at 50% 30%, #1a3a4a 0%, #0d1f2d 60%);
    display: flex; flex-direction: column;
    align-items: center; justify-content: center;
    text-align: center; padding: 5rem 2rem 3rem;
    position: relative; overflow: hidden;
}
.landing-badge {
    border: 1px solid #2e4555; border-radius: 20px;
    padding: 0.35rem 1.2rem; font-size: 0.68rem; font-weight: 600;
    letter-spacing: 3px; color: #88BDF2; text-transform: uppercase;
    margin-bottom: 2rem; display: inline-block; background: rgba(30,53,69,0.5);
}
.landing-title {
    font-family: 'Playfair Display', serif;
    font-size: clamp(4rem, 10vw, 8rem); font-weight: 800;
    color: #BDDDFC; letter-spacing: -2px; line-height: 1; margin-bottom: 1.8rem;
}
.landing-title em { font-style: italic; color: #88BDF2; }
.landing-tagline { font-size: 1.3rem; font-weight: 300; color: #8ab0cc; max-width: 580px; line-height: 1.65; margin-bottom: 1rem; }
.landing-desc { font-size: 0.875rem; color: #4a6a80; max-width: 520px; line-height: 1.85; margin-bottom: 2.8rem; }
.landing-pills { display: flex; gap: 0.7rem; flex-wrap: wrap; justify-content: center; margin-bottom: 3rem; }
.pill { border: 1px solid #1e3545; border-radius: 6px; padding: 0.5rem 1.1rem; font-size: 0.78rem; color: #88BDF2; font-weight: 500; background: #152030; }
.ecg-wrap { position: absolute; bottom: 100px; left: 0; right: 0; opacity: 0.12; pointer-events: none; }
.hero-layout { width: min(1140px, 100%); display: grid; grid-template-columns: minmax(0, 1.15fr) minmax(320px, 0.85fr); gap: 2rem; align-items: center; z-index: 2; }
.hero-panel {
    background: linear-gradient(180deg, rgba(15,32,48,0.86), rgba(10,22,32,0.86));
    border: 1px solid rgba(136,189,242,0.16);
    border-radius: 22px;
    padding: 1.4rem;
    box-shadow: 0 24px 60px rgba(0,0,0,0.18);
    backdrop-filter: blur(10px);
}
.hero-quote {
    font-size: 0.92rem;
    line-height: 1.8;
    color: #BDDDFC;
    text-align: left;
}
.hero-metrics {
    display: grid;
    grid-template-columns: repeat(2, minmax(0, 1fr));
    gap: 0.75rem;
    margin-top: 1rem;
}
.metric-chip {
    background: rgba(13,31,45,0.72);
    border: 1px solid rgba(136,189,242,0.18);
    border-radius: 14px;
    padding: 0.95rem 1rem;
}
.metric-chip .metric-label {
    font-size: 0.6rem;
    letter-spacing: 2px;
    text-transform: uppercase;
    color: #6A89A7;
    margin-bottom: 0.3rem;
}
.metric-chip .metric-value {
    font-family: 'Playfair Display', serif;
    font-style: italic;
    font-size: 1.3rem;
    color: #BDDDFC;
    line-height: 1.15;
}
.metric-chip .metric-sub {
    font-size: 0.74rem;
    color: #88BDF2;
    line-height: 1.5;
    margin-top: 0.35rem;
}
.landing-footer {
    position: absolute; bottom: 0; left: 0; right: 0;
    border-top: 1px solid #1e3545; padding: 1.2rem 2.5rem;
    display: flex; align-items: center; justify-content: space-between;
}
.dashboard-intro {
    margin: 0 2rem 1.2rem;
    padding: 1rem 1.2rem;
    border: 1px solid rgba(136,189,242,0.16);
    border-radius: 18px;
    background: linear-gradient(180deg, rgba(15,32,48,0.92), rgba(10,22,32,0.82));
    box-shadow: 0 20px 44px rgba(0,0,0,0.14);
}
.dashboard-intro .intro-title {
    font-family: 'Playfair Display', serif;
    font-size: 1.45rem;
    color: #BDDDFC;
    line-height: 1.2;
    margin-bottom: 0.35rem;
}
.dashboard-intro .intro-sub {
    color: #6A89A7;
    font-size: 0.82rem;
    line-height: 1.7;
    max-width: 70ch;
}
.dashboard-intro .intro-stats {
    display: flex;
    gap: 0.6rem;
    flex-wrap: wrap;
    margin-top: 0.9rem;
}
.dashboard-intro .intro-pill {
    display: inline-flex;
    align-items: center;
    gap: 0.4rem;
    border-radius: 999px;
    border: 1px solid rgba(136,189,242,0.18);
    background: rgba(13,31,45,0.72);
    padding: 0.35rem 0.75rem;
    color: #BDDDFC;
    font-size: 0.72rem;
    letter-spacing: 0.5px;
}
.footer-logo { font-family: 'Playfair Display', serif; font-style: italic; font-size: 1rem; color: #BDDDFC; }
.footer-copy { font-size: 0.68rem; color: #2e4555; margin-top: 2px; }
.footer-links { display: flex; gap: 2rem; font-size: 0.7rem; font-weight: 600; letter-spacing: 1px; color: #4a6a80; text-transform: uppercase; }

.section-label { font-size: 0.62rem; font-weight: 700; letter-spacing: 2.4px; color: #6A89A7; text-transform: uppercase; margin-bottom: 6px; margin-top: 12px; }
.info-card { background: #0f2030; border: 1px solid #1e3545; border-radius: 10px; padding: 1rem 1.12rem; margin: 0.35rem 0; font-size: 0.85rem; color: #88BDF2; line-height: 1.74; }
.narrative-card { background: #0a1a28; border: 1px solid #1e3545; border-left: 3px solid #88BDF2; border-radius: 8px; padding: 1rem 1.2rem; margin: 0.5rem 0; font-size: 0.86rem; color: #BDDDFC; line-height: 1.78; }
.missing-card { background: #0f2030; border: 1px solid #2e4555; border-left: 3px solid #6A89A7; border-radius: 6px; padding: 0.68rem 1rem; margin: 0.28rem 0; font-size: 0.8rem; color: #88BDF2; line-height: 1.65; }
.contra-card { background: #150f25; border: 1px solid #2e2545; border-left: 3px solid #BDDDFC; border-radius: 6px; padding: 0.68rem 1rem; margin: 0.28rem 0; font-size: 0.8rem; color: #BDDDFC; line-height: 1.65; }
.interaction-card { background: #1a0f10; border: 1px solid #5a2a2a; border-left: 3px solid #c084c0; border-radius: 6px; padding: 0.75rem 1rem; margin: 0.3rem 0; font-size: 0.81rem; color: #e0b0e0; line-height: 1.68; }
.similar-card { background: #0f2030; border: 1px solid #1e3545; border-left: 3px solid #88BDF2; border-radius: 8px; padding: 0.95rem 1.1rem; margin: 0.4rem 0; font-size: 0.83rem; color: #88BDF2; line-height: 1.7; }

.contraindication-critical { background: #2a0f0f; border: 1px solid #8a2a2a; border-left: 3px solid #ff4444; border-radius: 6px; padding: 0.7rem 1rem; margin: 0.3rem 0; font-size: 0.8rem; color: #ff9999; }
.contraindication-high { background: #1f1410; border: 1px solid #6a4a2a; border-left: 3px solid #ff8844; border-radius: 6px; padding: 0.7rem 1rem; margin: 0.3rem 0; font-size: 0.8rem; color: #ffcc99; }
.contraindication-moderate { background: #141a10; border: 1px solid #3a4a2a; border-left: 3px solid #90c050; border-radius: 6px; padding: 0.7rem 1rem; margin: 0.3rem 0; font-size: 0.8rem; color: #c8e8a0; }
.protocol-caution-card { background: #0f2030; border: 1px solid #1e3545; border-left: 3px solid #88BDF2; border-radius: 6px; padding: 0.7rem 1rem; margin: 0.3rem 0; font-size: 0.8rem; color: #BDDDFC; }

.food-drug-card { background: #0f1a2a; border: 1px solid #2a4a5a; border-left: 3px solid #44aaff; border-radius: 6px; padding: 0.7rem 1rem; margin: 0.3rem 0; font-size: 0.8rem; color: #88ddff; }

.hallucination-low { background: #0a1a10; border: 1px solid #2a6a3a; border-left: 3px solid #44ff44; border-radius: 6px; padding: 0.8rem 1rem; margin: 0.5rem 0; font-size: 0.82rem; }
.hallucination-medium { background: #1a1410; border: 1px solid #6a5a2a; border-left: 3px solid #ffdd44; border-radius: 6px; padding: 0.8rem 1rem; margin: 0.5rem 0; font-size: 0.82rem; }
.hallucination-high { background: #2a1010; border: 1px solid #8a3a3a; border-left: 3px solid #ff4444; border-radius: 6px; padding: 0.8rem 1rem; margin: 0.5rem 0; font-size: 0.82rem; }

.verdict-yes     { background: #1a0818; border: 1.5px solid #c084c0; border-left: 4px solid #c084c0; border-radius: 10px; padding: 1.1rem 1.4rem; margin: 0.5rem 0; }
.verdict-no      { background: #081a10; border: 1.5px solid #88BDF2; border-left: 4px solid #88BDF2; border-radius: 10px; padding: 1.1rem 1.4rem; margin: 0.5rem 0; }
.verdict-possible{ background: #1a1220; border: 1.5px solid #9a9ad0; border-left: 4px solid #9a9ad0; border-radius: 10px; padding: 1.1rem 1.4rem; margin: 0.5rem 0; }

.verdict-panel { background: #0f2030; border: 1px solid #1e3545; border-left: 3px solid #88BDF2; border-radius: 10px; padding: 1.4rem 1.2rem; margin-bottom: 0.8rem; }
.verdict-label { font-size: 0.6rem; font-weight: 700; letter-spacing: 2.5px; color: #6A89A7; text-transform: uppercase; margin-bottom: 0.5rem; }
.verdict-value { font-family: 'Playfair Display', serif; font-style: italic; font-size: 2rem; font-weight: 700; color: #BDDDFC; line-height: 1.1; margin-bottom: 0.6rem; }
.verdict-detail { font-size: 0.78rem; color: #6A89A7; line-height: 1.5; }
.summary-strip { display: grid; grid-template-columns: minmax(0, 1.28fr) repeat(3, minmax(0, 1fr)); gap: 0.8rem; margin: 0.9rem 0 1.15rem; }
.summary-card { background: linear-gradient(180deg, #102233 0%, #0f2030 100%); border: 1px solid #1e3545; border-radius: 12px; padding: 1rem 1.05rem; border-top: 2px solid #1e3545; min-height: 112px; }
.summary-card.state-red { border-top-color: #ff4444; }
.summary-card.state-amber { border-top-color: #ffbe3c; }
.summary-card.state-green { border-top-color: #44cc88; }
.summary-card.state-blue { border-top-color: #88BDF2; }
.summary-label { font-size: 0.6rem; font-weight: 700; letter-spacing: 2px; color: #6A89A7; text-transform: uppercase; margin-bottom: 0.45rem; }
.summary-value { font-size: 1.03rem; font-weight: 700; color: #BDDDFC; line-height: 1.32; }
.summary-sub { font-size: 0.78rem; color: #6A89A7; line-height: 1.55; margin-top: 0.38rem; max-width: 64ch; }
.state-pill { display: inline-block; border-radius: 999px; padding: 0.28rem 0.7rem; font-size: 0.68rem; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; margin-bottom: 0.6rem; }
.state-pill.red { background: #2a0f18; color: #ff9cc9; border: 1px solid #6a2a45; }
.state-pill.amber { background: #2b210f; color: #ffdd88; border: 1px solid #6a532a; }
.state-pill.blue { background: #102030; color: #88BDF2; border: 1px solid #2a4a5a; }
.state-pill.green { background: #0f2418; color: #88f2b2; border: 1px solid #2a6a3f; }
.state-pill.neutral { background: #171d29; color: #9a9ad0; border: 1px solid #2e3a55; }
.criteria-card { background: #0d1b29; border: 1px solid #1e3545; border-radius: 10px; padding: 1rem 1rem; margin: 0.35rem 0; }
.criteria-row { display: flex; justify-content: space-between; align-items: center; gap: 0.8rem; padding: 0.56rem 0; border-bottom: 1px solid rgba(30,53,69,0.55); }
.criteria-row:last-child { border-bottom: none; }
.criteria-name { font-size: 0.84rem; color: #BDDDFC; line-height: 1.5; }
.criteria-status { font-size: 0.68rem; font-weight: 700; letter-spacing: 1px; text-transform: uppercase; }
.criteria-status.met { color: #88f2b2; }
.criteria-status.missing { color: #ff9cc9; }
.criteria-evidence { font-size: 0.74rem; color: #6A89A7; margin-top: 0.25rem; line-height: 1.55; }
.differential-card { background: #121b2b; border: 1px solid #1e3545; border-radius: 10px; padding: 0.95rem 1rem; margin: 0.35rem 0; }
.diff-row { display:flex; justify-content:space-between; align-items:center; gap: 1rem; margin: 0.32rem 0; }
.diff-name { font-size: 0.8rem; color: #BDDDFC; }
.diff-score { font-size: 0.72rem; font-weight: 700; color: #88BDF2; }

/* Nudge override modal */
.nudge-overlay {
    background: #0a1620ee; border: 1px solid #1e3545;
    border-left: 4px solid #c084c0; border-radius: 12px;
    padding: 1.6rem 1.8rem; margin: 1rem 0;
}
.nudge-title { font-size: 0.68rem; font-weight: 700; letter-spacing: 2px; color: #c084c0; text-transform: uppercase; margin-bottom: 0.6rem; }
.nudge-body { font-size: 0.88rem; color: #BDDDFC; line-height: 1.7; margin-bottom: 1rem; }
.nudge-stat { display: inline-block; background: #1a0a20; border: 1px solid #5a2a5a; border-radius: 4px; padding: 0.3rem 0.7rem; font-size: 0.76rem; color: #c084c0; margin: 0.2rem 0.3rem 0.2rem 0; }

.chat-section { background: #0f2030; border: 1px solid #1e3545; border-radius: 10px; margin-top: 0.5rem; overflow: hidden; }
.chat-header { padding: 0.95rem 1.3rem; border-bottom: 1px solid #1e3545; display: flex; align-items: center; justify-content: space-between; }
.chat-title { font-size: 0.9rem; font-weight: 600; color: #BDDDFC; display: flex; align-items: center; gap: 0.5rem; letter-spacing: 0.2px; }
.chat-title-dot { width: 16px; height: 16px; border-radius: 50%; background: linear-gradient(135deg, #88BDF2, #6A89A7); }
.chat-context { font-size: 0.68rem; color: #6A89A7; letter-spacing: 1px; }
.chat-messages { padding: 1.2rem 1.4rem; min-height: 180px; max-height: 320px; overflow-y: auto; }
.chat-msg-bot { background: #152030; border: 1px solid #1e3545; border-radius: 10px 10px 10px 2px; padding: 0.8rem 1.1rem; margin-bottom: 0.8rem; font-size: 0.83rem; color: #BDDDFC; line-height: 1.6; max-width: 78%; }
.chat-msg-meta { font-size: 0.68rem; color: #4a6a80; margin-top: 0.3rem; }
.chat-msg-user { background: #1e4a6a; border: 1px solid #2e5a7a; border-radius: 10px 10px 2px 10px; padding: 0.8rem 1.1rem; margin-bottom: 0.8rem; font-size: 0.83rem; color: #BDDDFC; line-height: 1.6; max-width: 78%; margin-left: auto; }
.chat-msg-user-meta { font-size: 0.68rem; color: #4a6a80; margin-top: 0.3rem; text-align: right; }

div[data-testid="stSidebar"] { display: none !important; }
.stButton > button { background: #88BDF2 !important; border: none !important; color: #0d1f2d !important; font-family: 'Inter', sans-serif !important; font-weight: 700 !important; font-size: 0.82rem !important; letter-spacing: 1.5px !important; padding: 0.65rem 1.8rem !important; border-radius: 6px !important; width: 100%; }
.stButton > button:hover { background: #BDDDFC !important; }
.stTextArea textarea { background-color: #0f2030 !important; color: #BDDDFC !important; border: 1px solid #1e3545 !important; border-radius: 8px !important; font-family: 'Inter', sans-serif !important; font-size: 0.85rem !important; }
.stTextInput > div > div > input { background: #0f2030 !important; border: 1px solid #1e3545 !important; border-radius: 6px !important; color: #BDDDFC !important; font-size: 0.84rem !important; }
.stSelectbox > div > div { background-color: #0f2030 !important; border-color: #1e3545 !important; color: #BDDDFC !important; border-radius: 6px !important; }
hr { border-color: #1e3545; }
[data-testid="stExpander"] { background: #0f2030 !important; border: 1px solid #1e3545 !important; border-radius: 8px !important; }
.stTabs [data-baseweb="tab-list"] { background: transparent; border-bottom: 1px solid #1e3545; }
.stTabs [data-baseweb="tab"] { color: #6A89A7 !important; font-family: 'Inter', sans-serif; font-size: 0.82rem; font-weight: 500; padding: 0.7rem 1.4rem; background: transparent !important; }
.stTabs [aria-selected="true"] { color: #BDDDFC !important; border-bottom: 2px solid #88BDF2 !important; }
.stRadio > div { flex-direction: row; gap: 0.5rem; }
.stRadio label { color: #88BDF2 !important; font-size: 0.82rem !important; }

@media (max-width: 1100px) {
    .summary-strip { grid-template-columns: repeat(2, minmax(0, 1fr)); }
    .nav, .landing-footer { padding: 0 1.2rem; }
    .chat-msg-bot, .chat-msg-user { max-width: 92%; }
}

@media (max-width: 720px) {
    .nav {
        height: auto;
        padding-top: 0.9rem;
        padding-bottom: 0.9rem;
        gap: 0.75rem;
        flex-direction: column;
        align-items: flex-start;
    }
    .landing {
        padding: 6rem 1.2rem 7rem;
    }
    .landing-title {
        font-size: clamp(3rem, 18vw, 5rem);
    }
    .landing-tagline, .landing-desc {
        max-width: 100%;
    }
    .landing-footer {
        flex-direction: column;
        align-items: flex-start;
        gap: 0.75rem;
    }
    .hero-layout {
        grid-template-columns: 1fr;
    }
    .hero-panel {
        width: 100%;
    }
    .hero-metrics {
        grid-template-columns: 1fr;
    }
    .dashboard-intro {
        margin: 0 1rem 1rem;
    }
    .page-shell {
        padding: 1rem 0.9rem 0;
    }
    .summary-strip {
        grid-template-columns: 1fr;
    }
    .verdict-value {
        font-size: 1.7rem;
    }
    .criteria-row {
        flex-direction: column;
        align-items: flex-start;
    }
    .chat-msg-bot, .chat-msg-user {
        max-width: 100%;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 0.65rem 0.85rem;
        font-size: 0.76rem;
    }
}
</style>
""", unsafe_allow_html=True)


def esc(value) -> str:
    return html.escape("" if value is None else str(value), quote=True)


def html_block(markup: str) -> str:
    return textwrap.dedent(markup).strip()


def smart_excerpt(text: str, limit: int = 180) -> str:
    value = "" if text is None else str(text).strip()
    if not value:
        return ""
    if len(value) <= limit:
        return value
    cutoff = value.rfind(" ", 0, limit)
    if cutoff < limit * 0.6:
        cutoff = limit
    return value[:cutoff].rstrip(" ,;:-") + "..."


# ── Session state ─────────────────────────────────────────────
for key, default in [
    ("page", "landing"),
    ("audit_result", None),
    ("audit_context", None),
    ("chat_history", []),
    ("nudge_override_done", False),
    ("nudge_reason", ""),
    ("audit_log", []),
    ("override_justification", {}),
    ("clinician_id", ""),
]:
    if key not in st.session_state:
        st.session_state[key] = default


@st.cache_resource(show_spinner=False)
def load_db():
    return build_vector_db(force_rebuild=False)

@st.cache_data
def load_cases():
    cases = {}
    nd = "data/clinical_notes"
    if os.path.exists(nd):
        for f in sorted(os.listdir(nd)):
            if f.endswith(".txt"):
                try:
                    with open(os.path.join(nd, f), "r", encoding="utf-8", errors="ignore") as fp:
                        cases[f] = fp.read().strip()
                except Exception as exc:
                    logger.warning("Could not load case file %s: %s", f, exc)
                    continue
    return cases


def get_confidence_band(confidence: int) -> dict:
    if confidence >= 80:
        return {"label": "High confidence", "class": "blue"}
    if confidence >= 60:
        return {"label": "Moderate confidence", "class": "amber"}
    if confidence >= 40:
        return {"label": "Low confidence", "class": "red"}
    return {"label": "Insufficient confidence", "class": "neutral"}


def get_recommendation_state(result: dict) -> dict:
    state = (result.get("recommendation_state") or "").lower()
    mapping = {
        "likely_violation": ("Likely safety concern", "red"),
        "positive_response": ("Positive treatment response noted", "green"),
        "review_required": ("Review recommended", "amber"),
        "possible_risk": ("Potential signal detected", "amber"),
        "likely_compliant": ("Clinically aligned", "green"),
        "insufficient_evidence": ("Not enough evidence", "neutral"),
    }
    if state in mapping:
        return {"label": mapping[state][0], "class": mapping[state][1], "state": state}
    violation = (result.get("violation") or "").lower()
    confidence = int(result.get("confidence", 0) or 0)
    if "yes" in violation and confidence >= 60:
        return {"label": "Likely safety concern", "class": "red", "state": "likely_violation"}
    if (result.get("recommendation_state") or "").lower() == "positive_response":
        return {"label": "Positive treatment response noted", "class": "green", "state": "positive_response"}
    if "no" in violation and confidence >= 60:
        return {"label": "Clinically aligned", "class": "green", "state": "likely_compliant"}
    if confidence < 40:
        return {"label": "Not enough evidence", "class": "neutral", "state": "insufficient_evidence"}
    return {"label": "Review recommended", "class": "amber", "state": "review_required"}


def get_completeness_score(result: dict, reasoning: dict) -> tuple[int, str]:
    missing = result.get("missing_info", []) or []
    penalty = min(len(missing) * 8, 32)
    score = max(0, min(100, 100 - penalty))
    return score, f"{len(missing)} key fields missing"


def build_timeline(reasoning: dict) -> list:
    timeline = []
    seen = set()
    for ev in reasoning.get("temporal_reasoning", {}).get("temporal_events", [])[:6]:
        label = ev.get("type", "event").replace("_", " ").title()
        when = ev.get("when") or "Timing not stated"
        event = ev.get("event") or "Clinical event"
        clause = ev.get("clause") or ev.get("sentence", "")
        key = (label, when, event, clause)
        if key in seen:
            continue
        seen.add(key)
        timeline.append({
            "label": label,
            "when": when,
            "event": event,
            "text": clause,
        })

    if not timeline:
        for idx, sentence in enumerate(reasoning.get("temporal_evidence", [])[:4], start=1):
            timeline.append({
                "label": f"Event {idx}",
                "when": "Timing not stated",
                "event": "Clinical event",
                "text": sentence,
            })
    return timeline


def format_temporal_summary(reasoning: dict, limit: int = 3) -> str:
    events = reasoning.get("temporal_reasoning", {}).get("temporal_events", [])
    if events:
        summary = []
        for ev in events[:limit]:
            when = ev.get("when") or "Timing not stated"
            event = ev.get("event") or ev.get("type", "event").replace("_", " ")
            clause = ev.get("clause") or ev.get("sentence", "")
            summary.append(f"{when}: {event} — {clause}")
        return " | ".join(summary)
    evidence = reasoning.get("temporal_evidence", [])[:limit]
    return " | ".join(evidence) if evidence else "None"


def generate_audit_pdf(result, ctx):
    """Generate a PDF audit trail using reportlab."""
    try:
        from reportlab.lib.pagesizes import A4
        from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
        from reportlab.lib import colors
        from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
        from reportlab.lib.units import cm
        import io

        buf = io.BytesIO()
        doc = SimpleDocTemplate(buf, pagesize=A4,
                                leftMargin=2*cm, rightMargin=2*cm,
                                topMargin=2*cm, bottomMargin=2*cm)
        styles = getSampleStyleSheet()
        story = []

        # Header
        header_style = ParagraphStyle("header", fontSize=20, fontName="Helvetica-Bold",
                                      textColor=colors.HexColor("#1a3a4a"), spaceAfter=4)
        sub_style    = ParagraphStyle("sub", fontSize=8, fontName="Helvetica",
                                      textColor=colors.HexColor("#6A89A7"), spaceAfter=16,
                                      letterSpacing=2)
        story.append(Paragraph("MedAudit", header_style))
        story.append(Paragraph("CLINICAL PROTOCOL COMPLIANCE AUDIT REPORT", sub_style))
        story.append(Paragraph(f"Generated: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}  |  Case: {ctx.get('selected','Manual input')}", sub_style))
        story.append(Spacer(1, 0.3*cm))

        # Verdict
        v_color = colors.HexColor("#c084c0") if "yes" in result.get("violation","").lower() \
             else colors.HexColor("#4a9e82") if "no"  in result.get("violation","").lower() \
             else colors.HexColor("#9a9ad0")
        verdict_style = ParagraphStyle("verdict", fontSize=14, fontName="Helvetica-Bold",
                                       textColor=v_color, spaceAfter=4)
        story.append(Paragraph(f"VIOLATION: {result.get('violation','Unknown').upper()}  |  SEVERITY: {result.get('severity','Unknown').upper()}  |  CONFIDENCE: {result.get('confidence','—')}%", verdict_style))
        story.append(Spacer(1, 0.4*cm))

        label_style = ParagraphStyle("lbl", fontSize=7, fontName="Helvetica-Bold",
                                     textColor=colors.HexColor("#6A89A7"), spaceBefore=10, spaceAfter=2, letterSpacing=1.5)
        body_style  = ParagraphStyle("body", fontSize=9, fontName="Helvetica",
                                     textColor=colors.HexColor("#2a3a4a"), leading=14, spaceAfter=6)

        for label, key in [
            ("EXPLANATION", "explanation"),
            ("RECOMMENDATION", "recommendation"),
            ("PROTOCOL REFERENCED", "protocol_referenced"),
            ("DRUGS AT RISK", None),
            ("FDA PRECEDENT", "fda_precedent"),
            ("SECOND OPINION", None),
        ]:
            story.append(Paragraph(label, label_style))
            if key:
                story.append(Paragraph(str(result.get(key, "N/A")), body_style))
            elif label == "DRUGS AT RISK":
                story.append(Paragraph(", ".join(result.get("drugs_at_risk", [])) or "None", body_style))
            elif label == "SECOND OPINION":
                agree = "Agrees" if result.get("second_opinion_agrees") else f"Disagrees — returned: {result.get('second_opinion_violation','?')}"
                story.append(Paragraph(agree, body_style))

        # Missing info
        missing = result.get("missing_info", [])
        if missing:
            story.append(Paragraph("MISSING INFORMATION FLAGS", label_style))
            for m in missing:
                story.append(Paragraph(f"  - {m}", body_style))

        reasoning = result.get("clinical_reasoning", {})
        if reasoning:
            story.append(Spacer(1, 0.2*cm))
            story.append(Paragraph("STRUCTURED CLINICAL REASONING", label_style))
            entities = reasoning.get("entities", {})
            adr = reasoning.get("adr_score", {})
            story.append(Paragraph(
                f"Drugs: {', '.join(entities.get('drugs', [])) or 'None'}<br>"
                f"Conditions: {', '.join(entities.get('conditions', [])) or 'None'}<br>"
                f"Symptoms: {', '.join(entities.get('symptoms', [])) or 'None'}<br>"
                f"Temporal cues: {format_temporal_summary(reasoning)}<br>"
                f"Naranjo-style label: {adr.get('label', 'Unassessable')} ({adr.get('score', 0)})",
                body_style
            ))
            protocol = reasoning.get("protocol_compliance", {})
            if protocol.get("violations"):
                story.append(Paragraph("PROTOCOL VIOLATIONS", label_style))
                for violation in protocol.get("violations", [])[:3]:
                    story.append(Paragraph(f"- {violation.get('drug', 'unknown')}: {violation.get('detail', '')}", body_style))
            if protocol.get("cautions"):
                story.append(Paragraph("PROTOCOL CAUTIONS", label_style))
                for caution in protocol.get("cautions", [])[:3]:
                    story.append(Paragraph(f"- {caution.get('drug', 'unknown')}: {caution.get('detail', '')}", body_style))

        # Drugs to Avoid (Contraindications)
        contraindications = result.get("contraindications", {"critical": [], "high": [], "moderate": []})
        all_contra = contraindications.get("critical", []) + contraindications.get("high", []) + contraindications.get("moderate", [])
        if all_contra:
            story.append(Spacer(1, 0.3*cm))
            story.append(Paragraph("DRUGS TO AVOID — CONTRAINDICATIONS", label_style))

            for level, level_name in [("critical", "CRITICAL"), ("high", "HIGH"), ("moderate", "MODERATE")]:
                for contra in contraindications.get(level, []):
                    contra_text = f"[{level_name}] {contra['drug'].upper()}: {contra['reason']} (Condition: {contra['condition']})"
                    story.append(Paragraph(contra_text, body_style))
        story.append(Spacer(1, 0.3*cm))
        story.append(Paragraph("CLINICAL GUIDANCE SOURCES", label_style))
        story.append(Paragraph("  |  ".join(sorted({r["source"] for r in ctx.get("rules", [])})) or "None", body_style))

        story.append(Paragraph("DRUG LABEL SOURCES", label_style))
        story.append(Paragraph("  |  ".join(sorted({r["source"] for r in ctx.get("drug_labels", [])})) or "None", body_style))

        story.append(Paragraph("REGULATORY SOURCES", label_style))
        story.append(Paragraph("  |  ".join(sorted({r["source"] for r in ctx.get("regulatory_evidence", [])})) or "None", body_style))

        # Nudge override
        if st.session_state.nudge_reason:
            story.append(Spacer(1, 0.4*cm))
            story.append(Paragraph("CLINICIAN OVERRIDE", label_style))
            story.append(Paragraph(f"Override logged at {datetime.now().strftime('%H:%M:%S')}", body_style))
            story.append(Paragraph(f"Stated reason: {st.session_state.nudge_reason}", body_style))

        # Sources
        story.append(Spacer(1, 0.4*cm))
        story.append(Paragraph("PROTOCOL SOURCES USED", label_style))
        story.append(Paragraph("  |  ".join(ctx.get("sources", [])) or "None", body_style))

        story.append(Spacer(1, 0.4*cm))
        story.append(Paragraph("CONFIDENCE COMPONENTS", label_style))
        components = result.get("confidence_components", {})
        for name, data in components.items():
            story.append(Paragraph(f"  {name}: {data['score']} / {data['max']}  —  {data['detail']}", body_style))

        story.append(Spacer(1, 0.6*cm))
        story.append(Paragraph("This report was generated automatically by MedAudit. It is intended as a clinical decision support tool and does not replace clinician judgement.", 
                                ParagraphStyle("disclaimer", fontSize=7, textColor=colors.HexColor("#9a9aa0"), fontName="Helvetica-Oblique", leading=10)))

        doc.build(story)
        return buf.getvalue()
    except Exception as e:
        return None


# ═══════════════════════════════════════════════════════════════
# LANDING PAGE
# ═══════════════════════════════════════════════════════════════
if st.session_state.page == "landing":

    st.markdown("""
    <div class="nav">
        <div class="nav-logo">MedAudit</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("""
    <div class="landing">
        <div class="landing-badge">Clinical AI System</div>
        <div class="hero-layout">
            <div>
                <div class="landing-title">Med<em>Audit</em></div>
                <div class="landing-tagline">
                    Automated clinical protocol compliance<br>and drug safety verification.
                </div>
                <div class="landing-desc">
                    Leveraging distributed intelligence to ensure every prescription and
                    procedure adheres to the latest global safety standards.
                    Transparent auditing for high-stakes healthcare environments.
                </div>
                <div class="landing-pills">
                    <div class="pill">Multi-Agent RAG</div>
                    <div class="pill">Live FDA Data</div>
                    <div class="pill">Confidence Scoring</div>
                    <div class="pill">Explainable AI</div>
                    <div class="pill">Contextual Chatbot</div>
                </div>
            </div>
            <div class="hero-panel">
                <div class="hero-quote">
                    One case, one grounded audit trail. Retrieval, reasoning, grounding, and
                    clinician override are all stitched into the same report.
                </div>
                <div class="hero-metrics">
                    <div class="metric-chip">
                        <div class="metric-label">Reasoning</div>
                        <div class="metric-value">Structured</div>
                        <div class="metric-sub">Protocol, evidence, and timeline stay linked.</div>
                    </div>
                    <div class="metric-chip">
                        <div class="metric-label">Grounding</div>
                        <div class="metric-value">Synonym-aware</div>
                        <div class="metric-sub">Paracetamol and acetaminophen normalize together.</div>
                    </div>
                    <div class="metric-chip">
                        <div class="metric-label">Safety</div>
                        <div class="metric-value">Human-led</div>
                        <div class="metric-sub">Overrides require a written, auditable rationale.</div>
                    </div>
                    <div class="metric-chip">
                        <div class="metric-label">Export</div>
                        <div class="metric-value">Audit-ready</div>
                        <div class="metric-sub">PDF, compliance text, and chat are aligned.</div>
                    </div>
                </div>
            </div>
        </div>
        <svg class="ecg-wrap" viewBox="0 0 1400 80" preserveAspectRatio="none" xmlns="http://www.w3.org/2000/svg">
            <polyline points="0,40 100,40 130,40 145,8 160,72 175,8 190,72 205,40 240,40
                360,40 390,40 405,8 420,72 435,8 450,72 465,40 500,40
                620,40 650,40 665,8 680,72 695,8 710,72 725,40 760,40
                880,40 910,40 925,8 940,72 955,8 970,72 985,40 1020,40
                1140,40 1170,40 1185,8 1200,72 1215,8 1230,72 1245,40 1400,40"
            fill="none" stroke="#88BDF2" stroke-width="1.8"/>
        </svg>
        <div class="landing-footer">
            <div>
                <div class="footer-logo">MedAudit</div>
        <div class="footer-copy">(c) 2024 MedAudit Clinical Editorial. All rights reserved.</div>
            </div>
            <div class="footer-links">
                <span>Ethics Policy</span>
                <span>Editorial Board</span>
                <span>Privacy</span>
                <span>Terms</span>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    col1, col2, col3 = st.columns([2.2, 1, 2.2])
    with col2:
        if st.button("ENTER SYSTEM"):
            st.session_state.page = "dashboard"
            st.rerun()


# ═══════════════════════════════════════════════════════════════
# DASHBOARD
# ═══════════════════════════════════════════════════════════════
else:
    cases = load_cases()

    st.markdown("""
    <div class="nav">
        <div class="nav-logo">MedAudit</div>
        <div class="nav-right">
            <span class="status-dot"></span>
            <span class="system-ready">SYSTEM READY</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div style="margin-top:64px;padding:1.5rem 2rem 0;">', unsafe_allow_html=True)
    st.markdown("""
    <div class="dashboard-intro">
        <div class="intro-title">Clinical audit workspace</div>
        <div class="intro-sub">
            Select a case or paste a note, then run the full MedAudit pipeline. The system will extract the patient profile,
            retrieve protocol and regulatory context, verify drug safety signals, score grounding, and produce a clinician-ready report.
        </div>
        <div class="intro-stats">
            <span class="intro-pill">Grounded reasoning</span>
            <span class="intro-pill">Protocol retrieval</span>
            <span class="intro-pill">Hallucination checks</span>
            <span class="intro-pill">Audit trail export</span>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Top controls
    col_case, col_mode, col_run = st.columns([2, 1.5, 0.8])
    with col_case:
        st.markdown('<p class="section-label">Case File</p>', unsafe_allow_html=True)
        if not cases:
            st.error("No case files found in data/clinical_notes/")
            selected, clinical_note = "", ""
        else:
            selected = st.selectbox("", list(cases.keys()), label_visibility="collapsed")
            clinical_note = cases.get(selected, "")
    with col_mode:
        st.markdown('<p class="section-label">Input Mode</p>', unsafe_allow_html=True)
        mode = st.radio("", ["Case Files", "Paste Note"], label_visibility="collapsed")
    with col_run:
        st.markdown('<div style="margin-top:22px;"></div>', unsafe_allow_html=True)
        run = st.button("RUN AUDIT")

    if mode == "Paste Note":
        st.markdown('<p class="section-label" style="margin-top:0.8rem;">Clinical Note</p>', unsafe_allow_html=True)
        clinical_note = st.text_area("", height=150,
            placeholder="A 45-year-old male patient was admitted with...",
            label_visibility="collapsed")
        selected = ""
    elif selected:
        with st.expander("Preview note"):
            st.markdown(f'<div style="font-size:0.82rem;color:#6A89A7;line-height:1.7;">{clinical_note[:500]}...</div>',
                        unsafe_allow_html=True)

    st.markdown('<hr style="margin:1rem 0;">', unsafe_allow_html=True)

    # ── Pipeline ──────────────────────────────────────────────
    if run and clinical_note.strip():
        collection = load_db()
        st.session_state.chat_history     = []
        st.session_state.nudge_override_done = False
        st.session_state.override_justification = {}
        st.session_state.nudge_reason     = ""

        with st.status("Intake Agent — extracting patient profile...", expanded=False) as s:
            profile = extract_profile(clinical_note)
            profile_summary = format_profile_summary(profile)
            s.update(label=f"Intake Agent — {profile.get('age','?')}yr {profile.get('gender','unknown')}, {len(profile['drugs'])} drug(s)", state="complete")

        with st.status("Librarian Agent — retrieving evidence...", expanded=False) as s:
            rules = retrieve_rules(collection, clinical_note[:800], k=6)
            sources = list(set(r["source"] for r in rules))

            drug_labels = retrieve_drug_labels(collection, clinical_note[:800], k=4)

            grounding_fallback = []
            if not drug_labels:
                grounding_fallback = retrieve_grounding_evidence(collection, clinical_note[:800], k=4)

            regulatory_query = clinical_note[:800]
            regulatory_sources = {"warning_letter", "fda_label"}
            regulatory_k = 4
            if any(drug.lower() == "minocycline" for drug in profile.get("drugs", [])):
                regulatory_query += " minocycline DRESS FDA safety labeling change prescribing information Solodyn Minocin Emrosi"
                regulatory_k = 10
            regulatory_evidence = retrieve_evidence(
                collection,
                regulatory_query,
                k=regulatory_k,
                source_types=regulatory_sources,
                source_priority=["fda_label", "warning_letter"],
            )
            if any(drug.lower() == "minocycline" for drug in profile.get("drugs", [])):
                dress_query = "minocycline DRESS FDA safety labeling change Solodyn Minocin Emrosi prescribing information"
                dress_hits = retrieve_evidence(
                    collection,
                    dress_query,
                    k=regulatory_k,
                    source_types=regulatory_sources,
                    source_priority=["fda_label", "warning_letter"],
                )
                merged = {}
                for item in regulatory_evidence + dress_hits:
                    key = (item["source"], item["type"], item["text"])
                    existing = merged.get(key)
                    if not existing or item["similarity"] > existing["similarity"]:
                        merged[key] = item
                preferred_sources = {
                    "minocycline_dress_labeling_change.html",
                    "minocycline_fda_safety_label.pdf",
                    "minocycline_solodyn_label.pdf",
                    "minocycline_minocin_label.pdf",
                    "minocycline_emrosi_label.pdf",
                }
                preferred = [
                    item for item in merged.values()
                    if item["source"] in preferred_sources
                ]
                preferred.sort(key=lambda item: (item["source"], -item["similarity"]))
                others = [
                    item for item in merged.values()
                    if item["source"] not in preferred_sources
                ]
                others.sort(key=lambda item: (0 if item["type"] == "fda_label" else 1, -item["similarity"], -item.get("lexical_overlap", 0)))
                regulatory_evidence = (preferred + others)[:4]
            reg_sources = list(set(r["source"] for r in regulatory_evidence))
            s.update(
                label=(
                    f"Librarian Agent — {len(rules)} guidance, "
                    f"{len(drug_labels)} labels, {len(regulatory_evidence)} regulatory chunks"
                ),
                state="complete",
            )

        with st.status("Verification Agent — openFDA + RxNorm interactions...", expanded=False) as s:
            drug_summary = "No drugs identified."
            raw_findings = {}
            contraindications = {"critical": [], "high": [], "moderate": []}
            if profile["drugs"]:
                raw_findings = verify_drugs(profile["drugs"][:4])
                drug_summary = format_verification_summary(dict(raw_findings))
                interactions = get_interactions(raw_findings)
                contraindications = check_contraindications(profile.get("conditions", []), profile["drugs"][:4])
                s.update(label=f"Verification Agent — {len(profile['drugs'][:4])} drug(s), {len(interactions)} interaction(s), {sum(len(v) for v in contraindications.values())} contraindication(s)", state="complete")
            else:
                s.update(label="Verification Agent — no drugs to verify", state="complete")

        with st.status("Auditor Agent — dual analysis...", expanded=False) as s:
            result = audit(
                clinical_note=clinical_note,
                patient_profile=profile,
                protocol_rules=rules,
                drug_findings=drug_summary,
                contraindications=contraindications,
                drug_labels=drug_labels,
                regulatory_evidence=regulatory_evidence
            )
            s.update(label="Auditor Agent — report ready", state="complete")

        # Log this audit
        st.session_state.audit_log.append({
            "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
            "case": selected or "manual",
            "violation": result.get("violation"),
            "severity": result.get("severity"),
            "confidence": result.get("confidence"),
        })

        st.session_state.audit_result = result
        st.session_state.audit_context = {
            "clinical_note":   clinical_note,
            "profile":         profile,
            "profile_summary": profile_summary,
            "rules":           rules,
            "drug_labels":     drug_labels,
            "grounding_fallback": grounding_fallback,
            "regulatory_evidence": regulatory_evidence,
            "drug_summary":    drug_summary,
            "interactions":    get_interactions(raw_findings),
            "contraindications": contraindications,
            "sources":         sources,
            "selected":        selected,
        }

    elif run and not clinical_note.strip():
        st.warning("Please select or paste a clinical note first.")

    # ── Report ────────────────────────────────────────────────
    if st.session_state.audit_result:
        result = st.session_state.audit_result
        ctx    = st.session_state.audit_context

        violation  = result.get("violation", "Unknown").lower()
        severity   = result.get("severity", "Unknown")
        confidence = result.get("confidence", 0)
        narrative  = result.get("confidence_narrative", "")
        components = result.get("confidence_components", {})
        interactions = ctx.get("interactions", [])
        reasoning = result.get("clinical_reasoning", {})
        decision = result.get("decision_model", {})
        recommendation = get_recommendation_state(result)
        confidence_band = get_confidence_band(int(confidence))
        completeness_score, completeness_detail = get_completeness_score(result, reasoning)
        timeline = build_timeline(reasoning)
        evidence_for = result.get("evidence_for", []) or []
        evidence_against = result.get("evidence_against", []) or []
        missing = result.get("missing_info", []) or []

        verdict_word = recommendation["label"]
        if recommendation["state"] == "likely_violation":
            verdict_border, v_color = "border-left-color:#c084c0", "#c084c0"
        elif recommendation["state"] == "likely_compliant":
            verdict_border, v_color = "border-left-color:#88BDF2", "#88BDF2"
        elif recommendation["state"] == "insufficient_evidence":
            verdict_border, v_color = "border-left-color:#6A89A7", "#6A89A7"
        else:
            verdict_border, v_color = "border-left-color:#9a9ad0", "#9a9ad0"

        agree_text  = "Second opinion agrees" if result.get("second_opinion_agrees") \
                      else f"Second opinion: {result.get('second_opinion_violation','?')}"
        agree_color = "#88BDF2" if result.get("second_opinion_agrees") else "#9a9ad0"

        action_text = "Document outcome" if recommendation["state"] == "positive_response" else ("Escalate review" if recommendation["class"] in ['red', 'amber'] else "Proceed")
        action_subtext = (
            "Treatment-success notes should stay visible, but they do not require a safety escalation."
            if recommendation["state"] == "positive_response"
            else "Contradictions and missing data stay visible before sign-off."
        )

        st.markdown(f"""
        <div class="summary-strip">
            <div class="summary-card state-{recommendation['class']}">
                <div class="summary-label">Case read</div>
                <div class="state-pill {recommendation['class']}">{recommendation['label']}</div>
                <div class="summary-value">{esc(result.get('recommendation_summary', 'Review required'))}</div>
                <div class="summary-sub">{esc(smart_excerpt(result.get('explanation',''), 160))}</div>
            </div>
            <div class="summary-card {'state-red' if confidence < 40 else 'state-amber' if confidence < 65 else 'state-blue'}">
                <div class="summary-label">Confidence</div>
                <div class="summary-value">{confidence}%</div>
                <div class="summary-sub">{confidence_band['label']}</div>
            </div>
            <div class="summary-card {'state-green' if completeness_score == 100 else 'state-amber'}">
                <div class="summary-label">Completeness</div>
                <div class="summary-value">{completeness_score}%</div>
                <div class="summary-sub">{completeness_detail}</div>
            </div>
            <div class="summary-card {'state-red' if recommendation['class'] in ['red','amber'] else 'state-green'}">
                <div class="summary-label">Next step</div>
                <div class="summary-value">{esc(action_text)}</div>
                <div class="summary-sub">{esc(action_subtext)}</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        left_col, right_col = st.columns([1.05, 3.95])

        with left_col:
            st.markdown(f"""
            <div class="verdict-panel" style="{verdict_border};">
                <div class="verdict-label">Audit State</div>
                <div class="state-pill {recommendation['class']}">{recommendation['label']}</div>
                <div class="verdict-value">{esc(verdict_word)}</div>
                <div class="verdict-detail">{esc(result.get('recommendation_summary', 'Review required'))}</div>
            </div>
            <div class="verdict-panel" style="border-left-color:#6A89A7;">
                <div class="verdict-label">Confidence / Severity</div>
                <div class="verdict-value" style="font-size:1.5rem;">{confidence}%</div>
                <div class="verdict-detail">{esc(confidence_band['label'])} | Severity {esc(severity)}</div>
            </div>
            <div class="verdict-panel" style="border-left-color:#6A89A7;">
                <div class="verdict-label">Signal Balance</div>
                <div class="verdict-detail">Supporting items: {len(evidence_for)}<br>Weakening items: {len(evidence_against)}<br>Missing fields: {len(missing)}</div>
            </div>
            <div class="info-card" style="margin-top:0.4rem;font-size:0.76rem;color:{agree_color};">
                {esc(agree_text)}<br>
                <span style="color:#4a6a80;font-size:0.7rem;">Decision model: {esc(decision.get('recommended_violation', 'Unknown'))} | delta {esc(decision.get('delta', 0))}</span>
            </div>
            """, unsafe_allow_html=True)

            # Export buttons
            st.markdown('<div style="margin-top:0.8rem;"></div>', unsafe_allow_html=True)
            pdf_bytes = generate_audit_pdf(result, ctx)
            if pdf_bytes:
                st.download_button(
                    label="Export Audit Report (PDF)",
                    data=pdf_bytes,
                    file_name=f"medaudit_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                    mime="application/pdf",
                    use_container_width=True
                )

        with right_col:
            if st.session_state.chat_history:
                tab_list = ["Ask MedAudit", "Review", "Confidence", "Timeline", "Similar Cases"]
            else:
                tab_list = ["Review", "Confidence", "Timeline", "Similar Cases", "Ask MedAudit"]
            tabs = st.tabs(tab_list)
            tab_map = {name: tab for name, tab in zip(tab_list, tabs)}

            # ── Tab 1: Report ─────────────────────────────────
            with tab_map["Review"]:
                c1, c2 = st.columns(2)
                with c1:
                    st.markdown('<p class="section-label">Patient Profile</p>', unsafe_allow_html=True)
                    st.markdown(f'<div class="info-card">{ctx["profile_summary"]}</div>', unsafe_allow_html=True)

                    support_section_label = "Positive-use evidence" if recommendation["state"] == "positive_response" else "Supporting evidence"
                    st.markdown(f'<p class="section-label">{support_section_label}</p>', unsafe_allow_html=True)
                    support_items = evidence_for[:3] if evidence_for else ["No direct support captured"]
                    support_html = '<div class="criteria-card">'
                    for e in support_items:
                        support_tag = "Positive use" if recommendation["state"] == "positive_response" else "Supports"
                        support_html += f'<div class="criteria-row"><div class="criteria-name">{esc(e)}</div><div class="criteria-status met">{support_tag}</div></div>'
                    support_html += '</div>'
                    st.markdown(html_block(support_html), unsafe_allow_html=True)

                    st.markdown('<p class="section-label">Guidance referenced</p>', unsafe_allow_html=True)
                    st.markdown(f'<div class="info-card">{esc(result.get("protocol_referenced","N/A"))}</div>', unsafe_allow_html=True)

                    st.markdown('<p class="section-label">Regulatory context</p>', unsafe_allow_html=True)
                    reg_sources = list(set(r["source"] for r in ctx.get("regulatory_evidence", [])))
                    reg_label = ", ".join(reg_sources) if reg_sources else "No warning letters retrieved"
                    st.markdown(f'<div class="info-card">{esc(reg_label)}</div>', unsafe_allow_html=True)

                    st.markdown(f'<p class="section-label">{"Medications in focus" if recommendation["state"] == "positive_response" else "Drugs in focus"}</p>', unsafe_allow_html=True)
                    drugs_val = ", ".join(result.get("drugs_at_risk", [])) or "None identified"
                    st.markdown(f'<div class="info-card">{esc(drugs_val)}</div>', unsafe_allow_html=True)

                    if interactions:
                        st.markdown('<p class="section-label">Drug-Drug Interactions (RxNorm)</p>', unsafe_allow_html=True)
                        for ix in interactions:
                            sev = ix.get("severity","").upper()
                            st.markdown(f'<div class="interaction-card"><b>[{esc(sev)}]</b> {esc(ix["drugs"])}<br><span style="color:#c0a0c0;">{esc(ix["description"])}</span></div>', unsafe_allow_html=True)

                    # ── Drugs to Avoid ──────────────────────────────
                    contraindications = result.get("contraindications", {"critical": [], "high": [], "moderate": []})
                    all_contra = contraindications.get("critical", []) + contraindications.get("high", []) + contraindications.get("moderate", [])

                    if all_contra:
                        st.markdown('<p class="section-label">Drugs to Avoid</p>', unsafe_allow_html=True)

                        # Critical contraindications
                        for contra in contraindications.get("critical", []):
                            st.markdown(f'<div class="contraindication-critical"><b>⚠ CRITICAL</b> — {esc(contra["drug"].upper())}<br><span style="color:#ff9999;font-size:0.75rem;">{esc(contra["reason"])}<br><i>Condition: {esc(contra["condition"])}</i></span></div>', unsafe_allow_html=True)

                        # High priority contraindications
                        for contra in contraindications.get("high", []):
                            st.markdown(f'<div class="contraindication-high"><b>! HIGH</b> — {esc(contra["drug"].upper())}<br><span style="color:#ffcc99;font-size:0.75rem;">{esc(contra["reason"])}<br><i>Condition: {esc(contra["condition"])}</i></span></div>', unsafe_allow_html=True)

                        # Moderate contraindications
                        for contra in contraindications.get("moderate", []):
                            st.markdown(f'<div class="contraindication-moderate"><b>~ MODERATE</b> — {esc(contra["drug"].upper())}<br><span style="color:#ffff99;font-size:0.75rem;">{esc(contra["reason"])}<br><i>Condition: {esc(contra["condition"])}</i></span></div>', unsafe_allow_html=True)

                    missing = result.get("missing_info", [])
                    if missing:
                        st.markdown('<p class="section-label">Missing Information</p>', unsafe_allow_html=True)
                        for m in missing:
                            st.markdown(f'<div class="missing-card">{esc(m)}</div>', unsafe_allow_html=True)

                    reasoning = result.get("clinical_reasoning", {})
                    if reasoning:
                        st.markdown('<p class="section-label">Structured Clinical Reasoning</p>', unsafe_allow_html=True)
                        entities = reasoning.get("entities", {})
                        adr = reasoning.get("adr_score", {})
                        temporal_text = format_temporal_summary(reasoning)
                        st.markdown(
                            html_block(f"""
                            <div class="info-card" style="font-size:0.8rem;line-height:1.7;">
                                <b>Drugs:</b> {esc(", ".join(entities.get("drugs", [])) or "None")}<br>
                                <b>Conditions:</b> {esc(", ".join(entities.get("conditions", [])) or "None")}<br>
                                <b>Symptoms:</b> {esc(", ".join(entities.get("symptoms", [])) or "None")}<br>
                                <b>Temporal cues:</b> {esc(temporal_text)}<br>
                                <b>Naranjo-style:</b> {esc(adr.get("label", "Unassessable"))} ({esc(adr.get("score", 0))})
                            </div>
                            """),
                            unsafe_allow_html=True
                        )
                        protocol = reasoning.get("protocol_compliance", {})
                        if protocol.get("violations"):
                            st.markdown('<div class="contraindication-critical"><b>Protocol Violations</b></div>', unsafe_allow_html=True)
                            for violation in protocol.get("violations", [])[:3]:
                                st.markdown(
                                    f'<div class="contraindication-critical">{esc(violation.get("drug", "unknown"))}: {esc(violation.get("detail", ""))}</div>',
                                    unsafe_allow_html=True
                                )
                        if protocol.get("cautions"):
                            st.markdown('<div class="protocol-caution-card"><b>Protocol Cautions</b></div>', unsafe_allow_html=True)
                            for caution in protocol.get("cautions", [])[:3]:
                                st.markdown(
                                    f'<div class="protocol-caution-card">{esc(caution.get("drug", "unknown"))}: {esc(caution.get("detail", ""))}</div>',
                                    unsafe_allow_html=True
                                )

                        differential = reasoning.get("differential_diagnosis", [])
                        if differential:
                            st.markdown('<p class="section-label">Differential Diagnosis</p>', unsafe_allow_html=True)
                            diff_html = '<div class="criteria-card">'
                            for dx in differential[:3]:
                                dx_name = dx.get("diagnosis", "unknown")
                                dx_score = dx.get("score", 0)
                                dx_evidence = ", ".join(dx.get("evidence", [])[:3]) or "No explicit evidence"
                                diff_html += (
                                    '<div class="criteria-row" style="align-items:flex-start;">'
                                    f'<div class="criteria-name" style="max-width:75%;">{esc(dx_name)}<br>'
                                    f'<span style="color:#7fb1d6;font-size:0.72rem;">{esc(dx_evidence)}</span></div>'
                                    f'<div class="criteria-status met">{esc(dx_score)}</div>'
                                    '</div>'
                                )
                            diff_html += '</div>'
                            st.markdown(html_block(diff_html), unsafe_allow_html=True)

                with c2:
                    st.markdown('<p class="section-label">Explanation</p>', unsafe_allow_html=True)
                    st.markdown(f'<div class="info-card">{esc(result.get("explanation","N/A"))}</div>', unsafe_allow_html=True)

                    st.markdown('<p class="section-label">Recommendation</p>', unsafe_allow_html=True)
                    st.markdown(f'<div class="info-card">{esc(result.get("recommendation","N/A"))}</div>', unsafe_allow_html=True)

                    st.markdown('<p class="section-label">FDA Label Evidence</p>', unsafe_allow_html=True)
                    label_sources = list(set(r["source"] for r in ctx.get("drug_labels", [])))
                    fallback_sources = list(set(r["source"] for r in ctx.get("grounding_fallback", [])))
                    if label_sources:
                        label_label = ", ".join(label_sources)
                    else:
                        label_label = "No FDA label evidence retrieved."
                        if fallback_sources:
                            fallback_label = ", ".join(fallback_sources)
                            label_label += f" Fallback grounding came from: {fallback_label}."
                        label_label += " The case was still justified from the note and protocol reasoning."
                    st.markdown(f'<div class="info-card">{esc(label_label)}</div>', unsafe_allow_html=True)

                    st.markdown('<p class="section-label">FDA Precedent</p>', unsafe_allow_html=True)
                    st.markdown(f'<div class="info-card">{esc(result.get("fda_precedent","None"))}</div>', unsafe_allow_html=True)

                    # ── Food-Drug Interactions ──────────────────────

                st.markdown('<p class="section-label">Sources Used</p>', unsafe_allow_html=True)
                st.markdown(f'<div class="info-card" style="color:#4a6a80;font-size:0.75rem;">{esc("  ·  ".join(ctx["sources"]) or "None")}</div>', unsafe_allow_html=True)
                if ctx.get("regulatory_evidence"):
                    st.markdown('<p class="section-label">Regulatory Sources Used</p>', unsafe_allow_html=True)
                    reg_sources = list(set(r["source"] for r in ctx["regulatory_evidence"]))
                    st.markdown(f'<div class="info-card" style="color:#4a6a80;font-size:0.75rem;">{esc("  ·  ".join(reg_sources) or "None")}</div>', unsafe_allow_html=True)

                st.markdown('<hr style="margin:1.2rem 0;">', unsafe_allow_html=True)

                if recommendation["class"] in ["red", "amber"]:
                    st.markdown('<p class="section-label">Clinician Override</p>', unsafe_allow_html=True)
                    if st.session_state.nudge_override_done:
                        j = st.session_state.override_justification
                        st.markdown(f"""
                        <div class="info-card" style="border-left:3px solid #88BDF2;font-size:0.8rem;">
                            <span style="color:#6A89A7;font-size:0.65rem;letter-spacing:1.5px;font-weight:700;">OVERRIDE LOGGED</span><br>
                            <span style="color:#BDDDFC;"><b>Clinician:</b> {esc(j.get('clinician_name', 'Unknown'))}</span><br>
                            <span style="color:#88BDF2;">Reason: {esc(j.get('alternative_diagnosis', '')[:100])}...</span><br>
                            <span style="font-size:0.7rem;color:#4a6a80;">All justification fields documented for audit trail.</span>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown("""
                        <div class="info-card" style="border-left:3px solid #88BDF2;">
                            If you want to proceed despite the recommendation, document your rationale below and then log the override.
                        </div>
                        """, unsafe_allow_html=True)

                        st.session_state.clinician_id = st.text_input(
                            "Your Name/Clinician ID *",
                            value=st.session_state.clinician_id,
                            placeholder="e.g., Dr. Smith or ID: 12345",
                            key="clinician_id_input"
                        )

                        oj_col1, oj_col2 = st.columns(2)
                        with oj_col1:
                            alt_diagnosis = st.text_area(
                                "Alternative Diagnosis/Reasoning *",
                                placeholder="What is your clinical rationale for proceeding?",
                                height=80,
                                key="alt_diagnosis"
                            )
                            risk_mitigation = st.text_area(
                                "Risk Mitigation Plan *",
                                placeholder="How will you monitor/mitigate the identified risks?",
                                height=80,
                                key="risk_mitigation"
                            )

                        with oj_col2:
                            monitoring = st.text_area(
                                "Monitoring/Follow-up Plan *",
                                placeholder="What follow-up will you implement?",
                                height=80,
                                key="monitoring_plan"
                            )
                            patient_context = st.text_area(
                                "Additional Patient Context *",
                                placeholder="Any clinical context not captured in the note?",
                                height=80,
                                key="patient_context"
                            )

                        ov_col1, ov_col2, ov_col3 = st.columns([2, 1, 1])
                        with ov_col1:
                            st.markdown('<div style="font-size:0.72rem;color:#4a6a80;margin-top:1rem;">* All fields required for audit trail accountability</div>', unsafe_allow_html=True)
                        with ov_col3:
                            if st.button("Log Override & Proceed", use_container_width=True):
                                justification = {
                                    "alternative_diagnosis": alt_diagnosis,
                                    "risk_mitigation": risk_mitigation,
                                    "monitoring_plan": monitoring,
                                    "patient_context": patient_context,
                                    "clinical_judgment": alt_diagnosis,
                                    "clinician_name": st.session_state.clinician_id,
                                }
                                is_valid, issues = override_manager.validate_justification(justification)
                                if not is_valid:
                                    for issue in issues:
                                        st.error(f"✗ {issue}")
                                else:
                                    override_entry = override_manager.record_override(
                                        case_name=selected or "manual",
                                        audit_result=result,
                                        justification=justification,
                                        clinician_id=st.session_state.clinician_id
                                    )
                                    st.session_state.nudge_override_done = True
                                    st.session_state.override_justification = justification
                                    st.session_state.nudge_reason = alt_diagnosis
                                    st.success(f"✓ Override logged | Hash: {override_entry['audit_trail_hash']}")
                                    st.rerun()

                with st.expander("Raw audit output"):
                    st.code(result.get("raw",""), language="text")
                    if result.get("raw2"):
                        st.caption("Second opinion run:")
                        st.code(result.get("raw2",""), language="text")

            # ── Tab 2: Confidence — Waterfall chart ───────────
            with tab_map["Confidence"]:
                import plotly.graph_objects as go

                st.markdown('<p class="section-label">Overall Confidence</p>', unsafe_allow_html=True)

                gauge_color = "#c084c0" if confidence < 40 else "#9a9ad0" if confidence < 65 else "#88BDF2"
                fig_gauge = go.Figure(go.Indicator(
                    mode="gauge+number",
                    value=confidence,
                    number={"suffix": "%", "font": {"size": 44, "color": "#BDDDFC", "family": "Inter"}},
                    gauge={
                        "axis": {"range": [0,100], "tickfont": {"size":9,"color":"#4a6a80"}, "tickcolor":"#1e3545"},
                        "bar": {"color": gauge_color, "thickness": 0.22},
                        "bgcolor": "#0f2030", "borderwidth": 0,
                        "steps": [
                            {"range":[0,40], "color":"#150a20"},
                            {"range":[40,65],"color":"#101525"},
                            {"range":[65,100],"color":"#0a1a28"},
                        ],
                    }
                ))
                fig_gauge.update_layout(height=220, margin=dict(t=20,b=10,l=20,r=20),
                                        paper_bgcolor="#0d1f2d", font_family="Inter")
                st.plotly_chart(fig_gauge, use_container_width=True)

                # XAI narrative
                if narrative:
                    st.markdown('<p class="section-label">Why This Score</p>', unsafe_allow_html=True)
                    st.markdown(f'<div class="narrative-card">{esc(narrative)}</div>', unsafe_allow_html=True)

                # Waterfall chart — replaces radar
                if components:
                    st.markdown('<p class="section-label">Score Breakdown — How Each Factor Contributes</p>', unsafe_allow_html=True)
                    st.markdown("""
                    <div style="font-size:0.76rem;color:#4a6a80;margin-bottom:0.8rem;line-height:1.6;">
                        Read left to right: each bar shows how much a factor adds to or subtracts from the final confidence score.
                        Green bars boost confidence. Red bars reduce it. The rightmost bar is the final score.
                    </div>
                    """, unsafe_allow_html=True)

                    labels = list(components.keys())
                    scores = [components[k]["score"] for k in labels]
                    details = [components[k]["detail"] for k in labels]

                    # Build waterfall
                    wf_labels = labels + ["Final Score"]
                    wf_vals   = scores + [confidence]
                    wf_measure= ["relative"] * len(labels) + ["total"]
                    wf_text   = [f"{'+' if s>=0 else ''}{s}" for s in scores] + [f"{confidence}%"]
                    wf_colors = ["#88BDF2" if s >= 0 else "#c084c0" for s in scores] + ["#BDDDFC"]

                    fig_wf = go.Figure(go.Waterfall(
                        orientation="v",
                        measure=wf_measure,
                        x=wf_labels,
                        y=wf_vals,
                        text=wf_text,
                        textposition="outside",
                        textfont={"size": 11, "color": "#BDDDFC", "family": "Inter"},
                        connector={"line": {"color": "#1e3545", "width": 1, "dash": "dot"}},
                        increasing={"marker": {"color": "#88BDF2"}},
                        decreasing={"marker": {"color": "#c084c0"}},
                        totals={"marker": {"color": "#BDDDFC"}},
                    ))
                    fig_wf.update_layout(
                        height=320,
                        margin=dict(t=30, b=10, l=20, r=20),
                        paper_bgcolor="#0d1f2d",
                        plot_bgcolor="#0d1f2d",
                        xaxis=dict(tickfont={"size":10,"color":"#6A89A7","family":"Inter"}, gridcolor="#1e3545"),
                        yaxis=dict(tickfont={"size":9,"color":"#4a6a80"}, gridcolor="#1e3545", zerolinecolor="#2e4555"),
                        font_family="Inter",
                        showlegend=False,
                        waterfallgroupgap=0.5,
                    )
                    st.plotly_chart(fig_wf, use_container_width=True)

                    # Metric progress bars (like Stitch design)
                    st.markdown('<p class="section-label">Metric Distribution</p>', unsafe_allow_html=True)
                    pos_components = {k: v for k, v in components.items() if v["max"] > 0}
                    bars_html = '<div class="info-card" style="padding:1rem 1.4rem;">'
                    for name, data in pos_components.items():
                        pct = int(min(max(data["score"], 0), data["max"]) / data["max"] * 100)
                        bar_color = "#88BDF2" if pct >= 60 else "#9a9ad0" if pct >= 30 else "#c084c0"
                        bars_html += f"""
                        <div style="display:flex;align-items:center;justify-content:space-between;margin-bottom:1rem;">
                            <div style="font-size:0.79rem;color:#BDDDFC;width:160px;">{name}</div>
                            <div style="flex:1;height:4px;background:#1e3545;border-radius:2px;margin:0 1rem;">
                                <div style="width:{pct}%;height:4px;border-radius:2px;background:{bar_color};"></div>
                            </div>
                            <div style="font-size:0.76rem;color:#6A89A7;width:36px;text-align:right;">{pct}%</div>
                        </div>
                        <div style="font-size:0.72rem;color:#4a6a80;margin-top:-0.7rem;margin-bottom:0.8rem;padding-left:0;">{data["detail"]}</div>"""
                    bars_html += '</div>'
                    st.markdown(bars_html, unsafe_allow_html=True)

                # Component guide
                st.markdown('<p class="section-label">Component Guide</p>', unsafe_allow_html=True)
                st.markdown("""
                <div class="info-card" style="font-size:0.78rem;line-height:1.95;color:#6A89A7;">
                    <span style="color:#88BDF2;font-weight:600;">Protocol Match</span>
                    — How many protocol chunks matched this case and from how many distinct source files. More independent sources agreeing = stronger grounding. <b>Max 30pts</b><br>
                    <span style="color:#88BDF2;font-weight:600;">Drug Risk Signal</span>
                    — Based on openFDA data: boxed warning = 25pts (highest FDA alert level), adverse events found = 15pts, clean data = 8pts. <b>Max 25pts</b><br>
                    <span style="color:#c084c0;font-weight:600;">Data Completeness</span>
                    — Deducted 5pts for each missing critical field (drug dose, patient age, gender, allergy history). Missing data means the audit cannot be fully verified. <b>Up to -20pts</b><br>
                    <span style="color:#c084c0;font-weight:600;">Contradiction</span>
                    — Deducted 5pts for each protocol rule found that argues against the violation. Contradictory evidence reduces certainty. <b>Up to -10pts</b><br>
                    <span style="color:#88BDF2;font-weight:600;">Second Opinion</span>
                    — The LLM ran twice with the same inputs. Full agreement = 25pts. Partial agreement = 10-15pts. Disagreement hard-caps the overall score at 50%. <b>Max 25pts</b>
                </div>
                """, unsafe_allow_html=True)

            # ── Tab 3: Similar Cases ──────────────────────────
            with tab_map["Timeline"]:
                st.markdown('<p class="section-label">Clinical Timeline</p>', unsafe_allow_html=True)
                st.markdown('<div style="font-size:0.77rem;color:#4a6a80;margin-bottom:1rem;">Key temporal cues extracted from the note. This helps verify onset, dechallenge, and recovery before final sign-off.</div>', unsafe_allow_html=True)
                if timeline:
                    for item in timeline:
                        st.markdown(f"""
                        <div class="criteria-card">
                            <div class="criteria-row" style="padding-top:0;align-items:flex-start;">
                                <div>
                                    <div class="criteria-name">{esc(item['label'])}</div>
                                    <div class="criteria-evidence"><b>When:</b> {esc(item.get('when', 'Timing not stated'))}<br><b>Event:</b> {esc(item.get('event', 'Clinical event'))}<br>{esc(item['text'])}</div>
                                </div>
                                <div class="criteria-status met">Temporal</div>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.markdown('<div class="info-card" style="color:#4a6a80;">No temporal events were detected in the note.</div>', unsafe_allow_html=True)

            with tab_map["Similar Cases"]:
                st.markdown('<p class="section-label">Similar Cases</p>', unsafe_allow_html=True)
                st.markdown('<div style="font-size:0.77rem;color:#4a6a80;margin-bottom:1rem;">Semantically similar clinical notes from your case database, ranked by similarity.</div>', unsafe_allow_html=True)
                similar = find_similar_cases(ctx["clinical_note"], current_filename=ctx["selected"], top_k=3)
                if similar:
                    for s in similar:
                        st.markdown(f"""
                        <div class="similar-card">
                            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.4rem;">
                                <span style="font-weight:600;color:#BDDDFC;">{esc(s['filename'])}</span>
                                <span style="font-size:0.75rem;color:#88BDF2;font-weight:600;">{s['similarity']}% match</span>
                            </div>
                            <div style="font-size:0.79rem;color:#6A89A7;line-height:1.6;">{esc(s['preview'])}...</div>
                        </div>
                        """, unsafe_allow_html=True)
                else:
                    st.markdown('<div class="info-card" style="color:#4a6a80;">No similar cases found in the database.</div>', unsafe_allow_html=True)

            # ── Tab 4: Chatbot ────────────────────────────────
            with tab_map["Ask MedAudit"]:
                case_id = ctx.get("selected","CURRENT CASE").replace(".txt","").upper()
                st.markdown(f"""
                <div class="chat-section">
                    <div class="chat-header">
                        <div class="chat-title">
                            <div class="chat-title-dot"></div>
                            Clinical Assistant
                        </div>
                        <div class="chat-context">CONTEXT: {case_id}</div>
                    </div>
                """, unsafe_allow_html=True)

                if not st.session_state.chat_history:
                    st.markdown(html_block("""
                    <div class="chat-messages">
                        <div class="chat-msg-bot">
                            I have analyzed the current audit file. Ask me anything about the findings, or provide additional clinical details to refine the verdict.
                            <div class="chat-msg-meta">Assistant</div>
                        </div>
                    </div>
                    """), unsafe_allow_html=True)
                else:
                    msgs_html = '<div class="chat-messages">'
                    for msg in st.session_state.chat_history:
                        content = esc(msg["content"]).replace("\n", "<br>")
                        if msg["role"] == "user":
                            msgs_html += f'<div style="text-align:right;"><div class="chat-msg-user">{content}<div class="chat-msg-user-meta">You</div></div></div>'
                        else:
                            msgs_html += f'<div class="chat-msg-bot">{content}<div class="chat-msg-meta">Assistant</div></div>'
                    msgs_html += '</div>'
                    st.markdown(html_block(msgs_html), unsafe_allow_html=True)

                st.markdown('</div>', unsafe_allow_html=True)

                q_col, btn_col = st.columns([5, 1])
                with q_col:
                    user_q = st.text_input("", placeholder="Query audit database...",
                                           label_visibility="collapsed", key="chat_input")
                with btn_col:
                    ask = st.button("Send")

                cl1, cl2, cl3 = st.columns([1, 1, 4])
                with cl1:
                    if st.button("Clear"):
                        st.session_state.chat_history = []
                        st.rerun()

                if ask and user_q.strip():
                    with st.spinner(""):
                        answer = chat_with_report(
                            question=user_q,
                            clinical_note=ctx["clinical_note"],
                            audit_result=result,
                            protocol_rules=ctx["rules"],
                            drug_findings=ctx["drug_summary"],
                            chat_history=st.session_state.chat_history,
                            drug_labels=ctx.get("drug_labels", []),
                            regulatory_evidence=ctx.get("regulatory_evidence", [])
                        )
                    st.session_state.chat_history.append({"role": "user", "content": user_q})
                    st.session_state.chat_history.append({"role": "assistant", "content": answer})
                    st.rerun()

            # ── Tab 5: Metrics (Evaluation Mode) ───────────────
            if False and "Metrics" in tab_map:
                pass

    st.markdown('</div>', unsafe_allow_html=True)
