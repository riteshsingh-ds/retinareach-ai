"""Page 1: Executive Home Dashboard for RetinaReach."""
import base64
import streamlit as st
from src.camera_adapter import get_sample_retinal_images
from src.config import (
    DEVELOPER_COURSE,
    DEVELOPER_GRADUATION,
    DEVELOPER_NAME,
    DR_CLASSES,
    INSTITUTION_LOCATION,
    INSTITUTION_NAME,
    PROJECT_NAME,
)
from src.database import get_camps, get_screenings
from src.i18n import t


def render_home_page(lang: str = "en"):
    st.markdown(
        '<div class="rr-hero">'
        f'<div style="font-size:0.78rem;font-weight:700;letter-spacing:0.08em;color:#2DD4BF;text-transform:uppercase;">'
        f'{INSTITUTION_NAME} • {INSTITUTION_LOCATION}</div>'
        f'<h1 style="margin:0.35rem 0 0.35rem 0;font-size:2.25rem;font-weight:800;color:#F8FAFC;">{PROJECT_NAME}</h1>'
        f'<div style="font-size:1.1rem;color:#BAE6FD;font-weight:500;margin-bottom:0.75rem;">{t("app_subtitle", lang)}</div>'
        '<p style="color:#CBD5E1;max-width:860px;line-height:1.55;margin-bottom:0;">'
        'An AI-powered retinal fundus screening support platform built to help rural health camp workers '
        'screen diabetic patients for signs of Diabetic Retinopathy (DR), validate image quality on-site, '
        'and prioritize ophthalmology referrals.'
        '</p></div>',
        unsafe_allow_html=True,
    )

    # Real Application Metrics (from SQLite database)
    df = get_screenings()
    camps_df = get_camps()
    total_screenings = len(df)
    total_patients = int(df["patient_ref_id"].nunique()) if not df.empty else 0
    referrals = int(df[df["predicted_class"].fillna(0) >= 2].shape[0]) if not df.empty else 0

    k1, k2, k3, k4 = st.columns(4)
    for col, lbl, val, sub in [
        (k1, "Screening Records", str(total_screenings), "Stored in local SQLite"),
        (k2, "Patients Screened", str(total_patients), "Anonymous reference IDs"),
        (k3, "Registered Camps", str(len(camps_df)), "Active & completed camps"),
        (k4, "Referrals Flagged", str(referrals), "Moderate / Severe / Proliferative"),
    ]:
        with col:
            st.markdown(
                f'<div class="rr-kpi">'
                f'<div class="rr-kpi-label">{lbl}</div>'
                f'<div class="rr-kpi-value">{val}</div>'
                f'<div class="rr-kpi-sub">{sub}</div>'
                f'</div>',
                unsafe_allow_html=True,
            )

    st.markdown("<br/>", unsafe_allow_html=True)

    # Quick Action Navigation
    c1, c2, c3, c4 = st.columns(4)
    with c1:
        if st.button(t("nav_ai_screening", lang), width="stretch"):
            st.session_state["nav_page"] = "AI Screening"
            st.rerun()
    with c2:
        if st.button(t("nav_live_camp", lang), width="stretch"):
            st.session_state["nav_page"] = "Live Camp"
            st.rerun()
    with c3:
        if st.button(t("nav_gemini", lang), width="stretch"):
            st.session_state["nav_page"] = "Gemini Assistant"
            st.rerun()
    with c4:
        if st.button(t("nav_presentation", lang), width="stretch"):
            st.session_state["nav_page"] = "Presentation Mode"
            st.rerun()

    st.markdown("### Clinical Problem & Screening Workflow")
    col_a, col_b = st.columns(2)
    with col_a:
        st.markdown(
            '<div class="rr-card">'
            '<h4 style="color:#38BDF8;margin-top:0;">Rural Healthcare Challenge</h4>'
            '<p style="color:#CBD5E1;font-size:0.92rem;line-height:1.58;margin-bottom:0;">'
            'Diabetic Retinopathy is a leading cause of preventable blindness. In rural communities, '
            'specialist ophthalmologists are scarce while diabetes prevalence continues to rise. Without early '
            'retinal screening, patients often present only after irreversible vision loss.'
            '</p></div>',
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            '<div class="rr-card">'
            '<h4 style="color:#2DD4BF;margin-top:0;">How RetinaReach Works</h4>'
            '<ol style="color:#CBD5E1;font-size:0.92rem;line-height:1.58;padding-left:1.2rem;margin-bottom:0;">'
            '<li>Capture or upload Right (OD) and Left (OS) retinal fundus images.</li>'
            '<li>Automated quality and field-of-view check rejects blurry or non-retinal images.</li>'
            '<li>EfficientNetB0 classifies 5 DR stages with Grad-CAM visual attention.</li>'
            '<li>Generate bilingual PDF reports and queue records locally for camp follow-up.</li>'
            '</ol></div>',
            unsafe_allow_html=True,
        )

    st.markdown("### Five-Class Diabetic Retinopathy Grading Scale")
    st.caption("Educational reference examples from the dataset. Actual patient screening is performed in AI Screening or Live Retinal Screening Center.")
    cols = st.columns(5)
    samples = get_sample_retinal_images()
    for idx, col in enumerate(cols):
        info = DR_CLASSES[idx]
        with col:
            st.markdown(
                f'<div class="rr-card" style="border-top:3px solid {info["color"]};padding:0.9rem;">'
                f'<div style="font-size:0.74rem;color:#94A3B8;font-weight:700;">CLASS {idx}</div>'
                f'<div style="font-size:0.95rem;font-weight:700;color:#F8FAFC;margin:0.2rem 0;">{info["short"]}</div>'
                f'<span class="rr-badge" style="background:{info["color"]}22;color:{info["color"]};border:1px solid {info["color"]}55;">'
                f'{info["badge"]}</span></div>',
                unsafe_allow_html=True,
            )
            matching = [
                s for s in samples
                if s.exists() and (
                    s.stem == f"sample_class{idx}" or s.name.startswith(f"sample_class{idx}_")
                )
            ]
            # Prefer exact sample_class{idx}.{jpg,jpeg,png} first
            matching.sort(key=lambda p: (0 if p.stem == f"sample_class{idx}" else 1, p.name))
            rendered = False
            if matching:
                try:
                    chosen = matching[0]
                    ext = chosen.suffix.lower()
                    mime = "image/jpeg" if ext in (".jpg", ".jpeg") else "image/png"
                    b64 = base64.b64encode(chosen.read_bytes()).decode("ascii")
                    st.markdown(
                        f'<div style="text-align:center;">'
                        f'<img src="data:{mime};base64,{b64}" alt="Sample Class {idx}" '
                        f'style="width:100%;border-radius:10px;border:1px solid rgba(56,189,248,0.22);"/>'
                        f'<div style="font-size:0.75rem;color:#94A3B8;margin-top:0.3rem;">Sample Class {idx} (Educational)</div>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )
                    rendered = True
                except Exception:
                    rendered = False
            if not rendered:
                st.markdown(
                    f'<div class="rr-placeholder">Sample Class {idx}<br/>({info["short"]})</div>',
                    unsafe_allow_html=True,
                )

    st.markdown("### Technology Stack & Project Credits")
    tcol1, tcol2 = st.columns([1.3, 1])
    with tcol1:
        st.markdown(
            '<div class="rr-card">'
            '<h4 style="color:#38BDF8;margin-top:0;">Core Technology Stack</h4>'
            '<p style="color:#CBD5E1;font-size:0.9rem;line-height:1.6;margin-bottom:0;">'
            '<strong>Deep Learning:</strong> TensorFlow / Keras (EfficientNetB0 Transfer Learning + Baseline CNN)<br/>'
            '<strong>Computer Vision:</strong> OpenCV (CLAHE, border cropping, Laplacian blur &amp; FOV checks), Grad-CAM<br/>'
            '<strong>Application &amp; Analytics:</strong> Streamlit, Plotly, ReportLab PDF, SQLite (PostgreSQL-ready)<br/>'
            '<strong>Educational AI:</strong> Google Gemini API (<code>google-genai</code> SDK) in English &amp; Hindi'
            '</p></div>',
            unsafe_allow_html=True,
        )
    with tcol2:
        st.markdown(
            f'<div class="rr-card" style="border-color:rgba(45,212,191,0.35);">'
            '<h4 style="color:#2DD4BF;margin-top:0;">Institution &amp; Developer Credits</h4>'
            f'<p style="color:#E2E8F0;font-size:0.9rem;line-height:1.6;margin-bottom:0;">'
            f'<strong>Institution:</strong> {INSTITUTION_NAME}<br/>'
            f'<strong>Location:</strong> {INSTITUTION_LOCATION}<br/>'
            f'<strong>Developer:</strong> {DEVELOPER_NAME}<br/>'
            f'<strong>Program:</strong> {DEVELOPER_COURSE}<br/>'
            f'<strong>Expected Graduation:</strong> {DEVELOPER_GRADUATION}'
            '</p></div>',
            unsafe_allow_html=True,
        )
