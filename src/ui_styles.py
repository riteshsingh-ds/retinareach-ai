"""Healthcare SaaS CSS Design System & Brand Header for RetinaReach."""
import streamlit as st
from src.config import (
    DEVELOPER_COURSE,
    DEVELOPER_GRADUATION,
    DEVELOPER_NAME,
    INSTITUTION_LOCATION,
    INSTITUTION_NAME,
    PROJECT_FULL_TITLE,
    PROJECT_NAME,
)

RETINAREACH_SVG_LOGO = (
    '<svg width="42" height="42" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<defs><linearGradient id="rrGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">'
    '<stop offset="0%" stop-color="#0EA5E9"/><stop offset="100%" stop-color="#14B8A6"/>'
    '</linearGradient></defs>'
    '<rect x="2" y="2" width="60" height="60" rx="14" fill="#0B1B34" stroke="url(#rrGrad)" stroke-width="2.5"/>'
    '<path d="M12 32C18 20 46 20 52 32C46 44 18 44 12 32Z" stroke="url(#rrGrad)" stroke-width="2.8" fill="rgba(14,165,233,0.08)"/>'
    '<circle cx="32" cy="32" r="8.5" fill="url(#rrGrad)"/>'
    '<circle cx="32" cy="32" r="3.5" fill="#071324"/>'
    '<circle cx="35" cy="29" r="1.5" fill="#FFFFFF"/>'
    '</svg>'
)


def inject_custom_css():
    """Inject RetinaReach's deep-navy, midnight-blue, medical-teal CSS design system."""
    st.markdown(
        """<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
}

.stApp {
    background: linear-gradient(165deg, #061121 0%, #091930 55%, #050D1A 100%);
    color: #F1F5F9;
}

section[data-testid="stSidebar"] {
    background: linear-gradient(180deg, #081529 0%, #050E1D 100%);
    border-right: 1px solid rgba(20, 184, 166, 0.18);
}

.rr-brand-box {
    display: flex;
    align-items: center;
    gap: 12px;
    padding: 0.75rem 0.85rem;
    border-radius: 12px;
    background: linear-gradient(135deg, rgba(14, 165, 233, 0.12), rgba(13, 148, 136, 0.10));
    border: 1px solid rgba(56, 189, 248, 0.25);
    margin-bottom: 0.75rem;
}

.rr-nav-group {
    font-size: 0.70rem;
    font-weight: 700;
    letter-spacing: 0.09em;
    text-transform: uppercase;
    color: #64748B;
    margin: 0.85rem 0 0.25rem 0.15rem;
}

.rr-card {
    background: linear-gradient(145deg, rgba(14, 30, 56, 0.88), rgba(9, 21, 41, 0.94));
    border: 1px solid rgba(56, 189, 248, 0.18);
    border-radius: 14px;
    padding: 1.2rem 1.35rem;
    margin-bottom: 1rem;
    box-shadow: 0 4px 20px rgba(2, 12, 27, 0.45);
    transition: transform 0.2s ease, border-color 0.2s ease, box-shadow 0.2s ease;
}

.rr-card:hover {
    transform: translateY(-1px);
    border-color: rgba(20, 184, 166, 0.45);
    box-shadow: 0 8px 26px rgba(2, 12, 27, 0.6);
}

.rr-hero {
    background: linear-gradient(125deg, rgba(14, 165, 233, 0.14) 0%, rgba(13, 148, 136, 0.12) 50%, rgba(11, 25, 48, 0.92) 100%);
    border: 1px solid rgba(56, 189, 248, 0.28);
    border-radius: 16px;
    padding: 1.65rem 1.9rem;
    margin-bottom: 1.25rem;
    box-shadow: 0 6px 28px rgba(2, 12, 27, 0.5);
}

.rr-kpi {
    background: linear-gradient(160deg, rgba(13, 30, 56, 0.92), rgba(7, 18, 35, 0.96));
    border: 1px solid rgba(20, 184, 166, 0.22);
    border-radius: 12px;
    padding: 1rem 1.15rem;
    transition: border-color 0.2s ease;
}

.rr-kpi:hover {
    border-color: rgba(56, 189, 248, 0.45);
}

.rr-kpi-label {
    font-size: 0.74rem;
    font-weight: 600;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    color: #94A3B8;
    margin-bottom: 0.25rem;
}

.rr-kpi-value {
    font-size: 1.7rem;
    font-weight: 800;
    color: #F8FAFC;
    line-height: 1.15;
}

.rr-kpi-sub {
    font-size: 0.76rem;
    color: #2DD4BF;
    margin-top: 0.25rem;
}

.stButton > button {
    border-radius: 9px;
    font-weight: 600;
    min-height: 2.65rem;
    border: 1px solid rgba(56, 189, 248, 0.35);
    background: linear-gradient(135deg, #0369A1 0%, #0D9488 100%);
    color: #FFFFFF;
    box-shadow: 0 2px 12px rgba(14, 165, 233, 0.20);
    transition: all 0.2s ease;
}

.stButton > button:hover {
    box-shadow: 0 4px 18px rgba(20, 184, 166, 0.38);
    transform: translateY(-1px);
    border-color: #5EEAD4;
}

.rr-badge {
    display: inline-block;
    padding: 0.22rem 0.6rem;
    border-radius: 999px;
    font-size: 0.74rem;
    font-weight: 600;
    letter-spacing: 0.02em;
}

.rr-placeholder {
    background: rgba(15, 23, 42, 0.75);
    border: 1px dashed rgba(148, 163, 184, 0.35);
    border-radius: 10px;
    padding: 1.1rem 0.75rem;
    text-align: center;
    color: #94A3B8;
    font-size: 0.80rem;
}

.rr-disclaimer {
    background: rgba(127, 29, 29, 0.20);
    border: 1px solid rgba(248, 113, 113, 0.40);
    border-radius: 10px;
    padding: 0.75rem 1rem;
    font-size: 0.83rem;
    color: #FECACA;
    margin-top: 0.85rem;
}

.rr-footer {
    margin-top: 2.2rem;
    padding: 1rem 1.2rem;
    border-top: 1px solid rgba(148, 163, 184, 0.18);
    text-align: center;
    font-size: 0.80rem;
    color: #94A3B8;
}

@media (max-width: 768px) {
    .rr-hero { padding: 1.15rem 1.2rem; }
    .rr-kpi-value { font-size: 1.4rem; }
}
</style>""",
        unsafe_allow_html=True,
    )


def render_brand_header():
    """Render sidebar brand identity using zero-indentation HTML so Markdown never treats it as code."""
    html = (
        '<div class="rr-brand-box">'
        f'{RETINAREACH_SVG_LOGO}'
        '<div>'
        f'<div style="font-size:1.12rem;font-weight:800;color:#F8FAFC;line-height:1.2;">{PROJECT_NAME}</div>'
        f'<div style="font-size:0.70rem;color:#2DD4BF;font-weight:600;line-height:1.3;">{INSTITUTION_NAME}</div>'
        '<div style="font-size:0.68rem;color:#94A3B8;">Bhopal, Madhya Pradesh</div>'
        '</div>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)


def render_footer():
    html = (
        '<div class="rr-footer">'
        f'<strong>{PROJECT_NAME}</strong> — {PROJECT_FULL_TITLE}<br/>'
        f'{INSTITUTION_NAME}, {INSTITUTION_LOCATION} | Developer: <strong>{DEVELOPER_NAME}</strong> '
        f'({DEVELOPER_COURSE}, Expected Graduation {DEVELOPER_GRADUATION})<br/>'
        '<span style="color:#F87171;">Research &amp; Educational Prototype Only — Not a Clinically Validated Diagnostic Device</span>'
        '</div>'
    )
    st.markdown(html, unsafe_allow_html=True)
