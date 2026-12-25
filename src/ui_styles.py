"""Premium Healthcare SaaS CSS Design System & Custom SVG Branding for RetinaReach."""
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

RETINAREACH_SVG_LOGO = """
<svg width="46" height="46" viewBox="0 0 64 64" fill="none" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="rrGrad" x1="0" y1="0" x2="64" y2="64" gradientUnits="userSpaceOnUse">
      <stop offset="0%" stop-color="#0EA5E9"/>
      <stop offset="100%" stop-color="#14B8A6"/>
    </linearGradient>
  </defs>
  <rect x="2" y="2" width="60" height="60" rx="16" fill="#0B1B34" stroke="url(#rrGrad)" stroke-width="2.5"/>
  <path d="M12 32C18 20 46 20 52 32C46 44 18 44 12 32Z" stroke="url(#rrGrad)" stroke-width="2.8" fill="rgba(14,165,233,0.08)"/>
  <circle cx="32" cy="32" r="8.5" fill="url(#rrGrad)"/>
  <circle cx="32" cy="32" r="3.5" fill="#071324"/>
  <circle cx="35" cy="29" r="1.5" fill="#FFFFFF"/>
</svg>
"""


def inject_custom_css():
    """Inject RetinaReach's deep-navy, medical-teal, illuminated CSS design system."""
    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        html, body, [class*="css"] {
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }

        .stApp {
            background: radial-gradient(circle at 15% 10%, #0E2444 0%, #071324 55%, #040B16 100%);
            color: #F1F5F9;
        }

        /* Sidebar styling */
        section[data-testid="stSidebar"] {
            background: linear-gradient(180deg, #09172C 0%, #06101F 100%);
            border-right: 1px solid rgba(20, 184, 166, 0.22);
        }

        /* Illuminated glassmorphic cards */
        .rr-card {
            background: linear-gradient(145deg, rgba(16, 35, 64, 0.85), rgba(10, 23, 44, 0.92));
            border: 1px solid rgba(14, 165, 233, 0.25);
            border-radius: 16px;
            padding: 1.25rem 1.4rem;
            margin-bottom: 1rem;
            box-shadow: 0 4px 24px rgba(2, 12, 27, 0.55), 0 0 18px rgba(14, 165, 233, 0.08);
            transition: transform 0.25s ease, box-shadow 0.25s ease, border-color 0.25s ease;
        }
        .rr-card:hover {
            transform: translateY(-2px);
            border-color: rgba(20, 184, 166, 0.55);
            box-shadow: 0 8px 30px rgba(2, 12, 27, 0.7), 0 0 24px rgba(20, 184, 166, 0.18);
        }

        /* Animated gradient hero banner */
        .rr-hero {
            background: linear-gradient(120deg, rgba(14, 165, 233, 0.16), rgba(20, 184, 166, 0.14), rgba(15, 23, 42, 0.9));
            background-size: 200% 200%;
            animation: rrGradientShift 9s ease infinite;
            border: 1px solid rgba(56, 189, 248, 0.35);
            border-radius: 20px;
            padding: 1.8rem 2rem;
            margin-bottom: 1.4rem;
            box-shadow: 0 0 32px rgba(14, 165, 233, 0.15);
        }
        @keyframes rrGradientShift {
            0% { background-position: 0% 50%; }
            50% { background-position: 100% 50%; }
            100% { background-position: 0% 50%; }
        }

        /* Stat KPI card */
        .rr-kpi {
            background: linear-gradient(160deg, rgba(15, 34, 62, 0.9), rgba(8, 20, 38, 0.95));
            border: 1px solid rgba(20, 184, 166, 0.3);
            border-radius: 14px;
            padding: 1rem 1.2rem;
            text-align: left;
            box-shadow: 0 0 16px rgba(20, 184, 166, 0.09);
            transition: all 0.25s ease;
        }
        .rr-kpi:hover {
            border-color: #38BDF8;
            box-shadow: 0 0 22px rgba(56, 189, 248, 0.22);
        }
        .rr-kpi-label {
            font-size: 0.78rem;
            text-transform: uppercase;
            letter-spacing: 0.06em;
            color: #94A3B8;
            margin-bottom: 0.25rem;
        }
        .rr-kpi-value {
            font-size: 1.75rem;
            font-weight: 800;
            color: #F8FAFC;
            line-height: 1.15;
        }
        .rr-kpi-sub {
            font-size: 0.78rem;
            color: #2DD4BF;
            margin-top: 0.25rem;
        }

        /* Buttons with subtle glow (tablet-friendly sizing) */
        .stButton > button {
            border-radius: 10px;
            font-weight: 600;
            min-height: 2.7rem;
            border: 1px solid rgba(56, 189, 248, 0.4);
            background: linear-gradient(135deg, #0284C7 0%, #0D9488 100%);
            color: #FFFFFF;
            box-shadow: 0 0 14px rgba(14, 165, 233, 0.25);
            transition: all 0.22s ease;
        }
        .stButton > button:hover {
            box-shadow: 0 0 22px rgba(20, 184, 166, 0.5);
            transform: translateY(-1px);
            border-color: #5EEAD4;
        }

        /* Badges */
        .rr-badge {
            display: inline-block;
            padding: 0.25rem 0.65rem;
            border-radius: 999px;
            font-size: 0.76rem;
            font-weight: 600;
            letter-spacing: 0.02em;
        }

        /* Disclaimer box */
        .rr-disclaimer {
            background: rgba(127, 29, 29, 0.22);
            border: 1px solid rgba(248, 113, 113, 0.45);
            border-radius: 12px;
            padding: 0.75rem 1rem;
            font-size: 0.84rem;
            color: #FECACA;
            margin-top: 0.8rem;
        }

        /* Footer */
        .rr-footer {
            margin-top: 2.5rem;
            padding: 1rem 1.2rem;
            border-top: 1px solid rgba(148, 163, 184, 0.2);
            text-align: center;
            font-size: 0.82rem;
            color: #94A3B8;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_brand_header():
    st.markdown(
        f"""
        <div style="display:flex;align-items:center;gap:14px;margin-bottom:0.8rem;">
            {RETINAREACH_SVG_LOGO}
            <div>
                <div style="font-size:1.25rem;font-weight:800;color:#F8FAFC;letter-spacing:-0.01em;">
                    {PROJECT_NAME}
                </div>
                <div style="font-size:0.78rem;color:#2DD4BF;font-weight:600;">
                    {INSTITUTION_NAME} • Bhopal
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_footer():
    st.markdown(
        f"""
        <div class="rr-footer">
            <strong>{PROJECT_NAME}</strong> — {PROJECT_FULL_TITLE}<br/>
            {INSTITUTION_NAME}, {INSTITUTION_LOCATION} | Developer: <strong>{DEVELOPER_NAME}</strong> ({DEVELOPER_COURSE}, Class of {DEVELOPER_GRADUATION})<br/>
            <span style="color:#F87171;">Research &amp; Educational Prototype Only — Not a Clinically Validated Diagnostic Device</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
