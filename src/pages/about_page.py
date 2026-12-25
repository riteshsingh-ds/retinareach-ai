"""Page 9: About Project — Documentation, Architecture, Limitations & Institution Credits."""
import streamlit as st
from src.config import (
    DEVELOPER_COURSE,
    DEVELOPER_GRADUATION,
    DEVELOPER_NAME,
    INSTITUTION_LOCATION,
    INSTITUTION_NAME,
    MEDICAL_DISCLAIMER,
    PROJECT_FULL_TITLE,
    PROJECT_NAME,
)


def render_about_page(lang: str = "en"):
    st.markdown(f"## ℹ️ About {PROJECT_NAME}")
    st.caption(f"{PROJECT_FULL_TITLE} — {INSTITUTION_NAME}, {INSTITUTION_LOCATION}")

    c1, c2 = st.columns(2)
    with c1:
        st.markdown(
            """
            <div class="rr-card">
                <h4 style="color:#38BDF8;margin-top:0;">Problem Statement &amp; Rural Challenges</h4>
                <p style="color:#CBD5E1;font-size:0.92rem;line-height:1.6;">
                Rural health camps often lack specialist eye doctors and standardized retinal triage tools.
                RetinaReach assists camp workers by validating retinal image quality on-site, running
                EfficientNetB0 5-class screening independently for Right (OD) and Left (OS) eyes,
                and generating bilingual referral reports.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with c2:
        st.markdown(
            f"""
            <div class="rr-card" style="border-color:rgba(45,212,191,0.45);">
                <h4 style="color:#2DD4BF;margin-top:0;">Developer &amp; Institution Profile</h4>
                <p style="color:#E2E8F0;font-size:0.92rem;line-height:1.65;">
                    <strong>Developer:</strong> {DEVELOPER_NAME}<br/>
                    <strong>Course:</strong> {DEVELOPER_COURSE}<br/>
                    <strong>Institution:</strong> {INSTITUTION_NAME}, {INSTITUTION_LOCATION}<br/>
                    <strong>Expected Graduation:</strong> {DEVELOPER_GRADUATION}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### Limitations & Responsible AI Notice")
    st.markdown(
        """
        <div class="rr-card">
            <ul style="color:#CBD5E1;font-size:0.92rem;line-height:1.7;margin-bottom:0;">
                <li><strong>Not a Medical Device:</strong> Built for academic research, technical demonstration, and rural healthcare workflow prototyping.</li>
                <li><strong>No Single-Threshold Safety Claim:</strong> Model confidence percentages reflect softmax probabilities, not clinical certainty.</li>
                <li><strong>Camera Hardware Constraint:</strong> Standard laptop webcams cannot image the retina; clinical fundus optics are required for real screening.</li>
                <li><strong>Data Governance:</strong> Real patient deployment requires ethics approval, encrypted storage, informed consent, and regulatory compliance.</li>
            </ul>
        </div>
        """,
        unsafe_allow_html=True,
    )

    st.markdown(f'<div class="rr-disclaimer">{MEDICAL_DISCLAIMER}</div>', unsafe_allow_html=True)
