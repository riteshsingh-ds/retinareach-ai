"""RetinaReach — Diabetic Retinopathy Screening Aid for Rural Camps.

Main Streamlit multi-page application entry point.
"""
import streamlit as st

st.set_page_config(
    page_title="RetinaReach | DR Screening Aid",
    page_icon="👁️",
    layout="wide",
    initial_sidebar_state="expanded",
)

from src.auth import init_auth_session, login_user, logout_user, ROLE_ADMIN, ROLE_WORKER
from src.config import DEVELOPER_NAME, INSTITUTION_SHORT, PROJECT_NAME
from src.database import init_db
from src.i18n import t
from src.pages.about_page import render_about_page
from src.pages.ai_screening_page import render_ai_screening_page
from src.pages.analytics_page import render_analytics_page
from src.pages.dashboard_page import render_dashboard_page
from src.pages.gemini_page import render_gemini_page
from src.pages.home_page import render_home_page
from src.pages.live_camp_page import render_live_camp_page
from src.pages.patient_camp_page import render_patient_camp_page
from src.pages.presentation_page import render_presentation_page
from src.pages.reports_page import render_reports_page
from src.ui_styles import inject_custom_css, render_brand_header, render_footer


def main():
    inject_custom_css()
    init_db()
    init_auth_session()

    st.session_state.setdefault("nav_page", "Home")
    st.session_state.setdefault("lang", "en")

    with st.sidebar:
        render_brand_header()
        lang_choice = st.radio(
            "Language / भाषा",
            ["en", "hi"],
            horizontal=True,
            format_func=lambda x: "English" if x == "en" else "हिन्दी",
        )
        st.session_state["lang"] = lang_choice

        pages = [
            ("Home", t("nav_home", lang_choice)),
            ("Dashboard", t("nav_dashboard", lang_choice)),
            ("AI Screening", t("nav_ai_screening", lang_choice)),
            ("Live Camp", t("nav_live_camp", lang_choice)),
            ("Patients & Camps", t("nav_patients", lang_choice)),
            ("Gemini Assistant", t("nav_gemini", lang_choice)),
            ("Camp Analytics", t("nav_analytics", lang_choice)),
            ("Report Center", t("nav_reports", lang_choice)),
            ("Presentation Mode", t("nav_presentation", lang_choice)),
            ("About Project", t("nav_about", lang_choice)),
        ]
        page_keys = [p[0] for p in pages]
        page_labels = {p[0]: p[1] for p in pages}

        st.markdown('<div class="rr-nav-group">Clinical &amp; Screening</div>', unsafe_allow_html=True)
        selected = st.radio(
            "Navigation",
            page_keys,
            index=page_keys.index(st.session_state["nav_page"]) if st.session_state["nav_page"] in page_keys else 0,
            format_func=lambda k: page_labels[k],
            label_visibility="collapsed",
        )
        st.session_state["nav_page"] = selected

        st.markdown("---")
        st.markdown("#### Operator Access")
        if st.session_state.get("auth_role"):
            st.success(f"Signed in: **{st.session_state['auth_user']}** ({st.session_state['auth_role']})")
            if st.button("Sign Out", width="stretch"):
                logout_user()
                st.rerun()
        else:
            with st.expander("Sign In (Worker / Admin)"):
                role_sel = st.selectbox("Role", [ROLE_WORKER, ROLE_ADMIN])
                op_name = st.text_input("Operator Name", placeholder="e.g. Camp Officer")
                passcode = st.text_input(
                    "Passcode",
                    type="password",
                    help="Demo defaults: camp@tit2029 (Worker), admin@tit2029 (Admin)",
                )
                if st.button("Sign In", width="stretch"):
                    if login_user(role_sel, op_name, passcode):
                        st.success("Authenticated.")
                        st.rerun()
                    else:
                        st.error("Invalid passcode.")

        st.caption(f"{PROJECT_NAME} • {INSTITUTION_SHORT} • {DEVELOPER_NAME}")

    page_map = {
        "Home": render_home_page,
        "Dashboard": render_dashboard_page,
        "AI Screening": render_ai_screening_page,
        "Live Camp": render_live_camp_page,
        "Patients & Camps": render_patient_camp_page,
        "Gemini Assistant": render_gemini_page,
        "Camp Analytics": render_analytics_page,
        "Report Center": render_reports_page,
        "Presentation Mode": render_presentation_page,
        "About Project": render_about_page,
    }
    page_map[selected](lang_choice)
    render_footer()


if __name__ == "__main__":
    main()
