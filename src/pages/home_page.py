"""Page 1: Home / Landing Page for RetinaReach."""
import streamlit as st
from src.camera_adapter import get_sample_retinal_images
from src.config import (
    DEVELOPER_COURSE,
    DEVELOPER_GRADUATION,
    DEVELOPER_NAME,
    DR_CLASSES,
    INSTITUTION_LOCATION,
    INSTITUTION_NAME,
    PROJECT_FULL_TITLE,
    PROJECT_NAME,
)
from src.i18n import t


def render_home_page(lang: str = "en"):
    st.markdown(
        f"""
        <div class="rr-hero">
            <div style="font-size:0.82rem;font-weight:700;letter-spacing:0.08em;color:#2DD4BF;text-transform:uppercase;">
                {INSTITUTION_NAME} • {INSTITUTION_LOCATION}
            </div>
            <h1 style="margin:0.35rem 0 0.4rem 0;font-size:2.35rem;font-weight:800;color:#F8FAFC;">
                {PROJECT_NAME}
            </h1>
            <div style="font-size:1.15rem;color:#BAE6FD;font-weight:500;margin-bottom:0.8rem;">
                {t("app_subtitle", lang)}
            </div>
            <p style="color:#CBD5E1;max-width:840px;line-height:1.55;margin-bottom:0;">
                An AI-powered retinal fundus screening support platform designed to help rural health camp workers
                screen diabetic patients for signs of Diabetic Retinopathy (DR), validate image quality on-site,
                and prioritize urgent ophthalmology referrals.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # Quick Navigation Buttons
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button("🔬 " + t("nav_ai_screening", lang), use_container_width=True):
            st.session_state["nav_page"] = "AI Screening"
            st.rerun()
    with c2:
        if st.button("📷 " + t("nav_live_camp", lang), use_container_width=True):
            st.session_state["nav_page"] = "Live Camp"
            st.rerun()
    with c3:
        if st.button("🤖 " + t("nav_gemini", lang), use_container_width=True):
            st.session_state["nav_page"] = "Gemini Assistant"
            st.rerun()
    with c4:
        if st.button("🎓 " + t("nav_presentation", lang), use_container_width=True):
            st.session_state["nav_page"] = "Presentation Mode"
            st.rerun()

    st.markdown("### Problem Statement & Project Objectives")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            """
            <div class="rr-card">
                <h4 style="color:#38BDF8;margin-top:0;">Rural Healthcare Challenge</h4>
                <p style="color:#CBD5E1;font-size:0.92rem;line-height:1.55;">
                Diabetic Retinopathy is a leading cause of preventable blindness. In rural Madhya Pradesh and across India,
                ophthalmologists are scarce while diabetes prevalence continues to rise. Without early retinal screening,
                patients often present only after irreversible vision loss.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="rr-card">
                <h4 style="color:#2DD4BF;margin-top:0;">How RetinaReach Works</h4>
                <ol style="color:#CBD5E1;font-size:0.92rem;line-height:1.55;padding-left:1.2rem;margin-bottom:0;">
                    <li>Capture or upload Right (OD) &amp; Left (OS) retinal fundus images.</li>
                    <li>Automated quality &amp; field-of-view check rejects blurry/unsuitable images.</li>
                    <li>EfficientNetB0 classifies 5 DR stages with Grad-CAM visual attention.</li>
                    <li>Generate bilingual PDF reports &amp; queue records locally for camp follow-up.</li>
                </ol>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Five-Class Diabetic Retinopathy Grading Scale")
    cols = st.columns(5)
    samples = get_sample_retinal_images()
    for idx, col in enumerate(cols):
        info = DR_CLASSES[idx]
        with col:
            st.markdown(
                f"""
                <div class="rr-card" style="border-top:3px solid {info['color']};padding:0.9rem;">
                    <div style="font-size:0.75rem;color:#94A3B8;font-weight:700;">CLASS {idx}</div>
                    <div style="font-size:0.95rem;font-weight:700;color:#F8FAFC;margin:0.2rem 0;">{info['short']}</div>
                    <span class="rr-badge" style="background:{info['color']}22;color:{info['color']};border:1px solid {info['color']}55;">
                        {info['badge']}
                    </span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            matching = [s for s in samples if f"sample_class{idx}_" in s.name]
            if matching:
                st.image(str(matching[0]), caption=f"Sample Class {idx} (Educational)", use_container_width=True)

    st.markdown("### Technology Stack & Project Credits")
    tcol1, tcol2 = st.columns([1.3, 1])
    with tcol1:
        st.markdown(
            """
            <div class="rr-card">
                <h4 style="color:#38BDF8;margin-top:0;">Core Technology Stack</h4>
                <p style="color:#CBD5E1;font-size:0.9rem;line-height:1.6;">
                <strong>Deep Learning:</strong> TensorFlow / Keras (EfficientNetB0 Transfer Learning + Baseline CNN)<br/>
                <strong>Computer Vision:</strong> OpenCV (CLAHE, border cropping, Laplacian blur &amp; FOV checks), Grad-CAM<br/>
                <strong>Application &amp; Analytics:</strong> Streamlit, Plotly, ReportLab PDF, SQLite (PostgreSQL-ready)<br/>
                <strong>Educational AI:</strong> Google Gemini API (<code>google-genai</code> SDK) in English &amp; Hindi
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with tcol2:
        st.markdown(
            f"""
            <div class="rr-card" style="border-color:rgba(45,212,191,0.4);">
                <h4 style="color:#2DD4BF;margin-top:0;">Institution &amp; Developer Credits</h4>
                <p style="color:#E2E8F0;font-size:0.9rem;line-height:1.6;margin-bottom:0;">
                    <strong>Institution:</strong> {INSTITUTION_NAME}<br/>
                    <strong>Location:</strong> {INSTITUTION_LOCATION}<br/>
                    <strong>Developer:</strong> {DEVELOPER_NAME}<br/>
                    <strong>Program:</strong> {DEVELOPER_COURSE}<br/>
                    <strong>Expected Graduation:</strong> {DEVELOPER_GRADUATION}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
