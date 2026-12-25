"""Page 3: Bilateral AI Screening (OD & OS) with Quality Gate, Grad-CAM & PDF Report."""
import plotly.graph_objects as go
import streamlit as st

from src.config import DR_CLASSES, MEDICAL_DISCLAIMER
from src.database import get_camps, log_audit, register_patient, save_screening_record
from src.gradcam import generate_gradcam
from src.i18n import t
from src.model_pipeline import RetinaReachPredictor
from src.pdf_report import generate_screening_pdf
from src.preprocessing import load_image_rgb
from src.quality_check import assess_retinal_quality, validate_uploaded_file


@st.cache_resource(show_spinner="Loading RetinaReach AI model...")
def _get_predictor(model_type: str) -> RetinaReachPredictor:
    return RetinaReachPredictor(model_type=model_type)


def _render_single_eye_panel(
    eye_side: str,
    predictor: RetinaReachPredictor,
    lang: str,
):
    side_title = t("right_eye", lang) if eye_side == "OD" else t("left_eye", lang)
    st.markdown(f"#### {side_title}")

    uploaded = st.file_uploader(
        f"Upload {side_title} Fundus Image",
        type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"],
        key=f"upload_{eye_side}",
    )

    if uploaded is None:
        st.caption("Awaiting retinal fundus image upload.")
        return None

    raw_bytes = uploaded.getvalue()
    valid_file, file_msg = validate_uploaded_file(uploaded.name, len(raw_bytes))
    if not valid_file:
        st.error(file_msg)
        return None

    rgb = load_image_rgb(raw_bytes)
    st.image(rgb, caption=f"{side_title} — {uploaded.name}", use_container_width=True)

    known_hashes = st.session_state.setdefault("session_image_hashes", set())
    q_res = assess_retinal_quality(rgb, known_hashes=known_hashes, raw_bytes=raw_bytes)

    state = q_res["acquisition_state"]
    if q_res["passed"]:
        st.success(f"Quality Status: **{state}**")
    elif state == "Retake recommended":
        st.warning(f"Quality Status: **{state}** — {q_res['message']}")
    else:
        st.error(f"Quality Status: **{state}** — {q_res['message']}")

    with st.expander("Quality Metrics & Checks"):
        st.json(q_res["metrics"])
        if q_res["issues"]:
            for iss in q_res["issues"]:
                st.write(f"- {iss}")

    if not q_res["passed"]:
        return {
            "eye_side": eye_side,
            "quality_state": state,
            "prediction": None,
            "image": rgb,
        }

    if q_res.get("image_hash"):
        known_hashes.add(q_res["image_hash"])

    if not predictor.is_ready:
        st.warning(predictor.load_error)
        return {
            "eye_side": eye_side,
            "quality_state": state,
            "prediction": None,
            "image": rgb,
        }

    pred = predictor.predict(rgb)
    cls_id = pred["predicted_class"]
    color = pred["color"]

    st.markdown(
        f"""
        <div class="rr-card" style="border-left:4px solid {color};">
            <div style="font-size:0.78rem;color:#94A3B8;">PREDICTED CATEGORY ({side_title})</div>
            <div style="font-size:1.35rem;font-weight:800;color:#F8FAFC;">
                Class {cls_id}: {pred['predicted_label']}
            </div>
            <div style="margin-top:0.3rem;">
                <span class="rr-badge" style="background:{color}25;color:{color};border:1px solid {color};">
                    {pred['severity_badge']}
                </span>
                <span style="margin-left:0.6rem;font-size:0.86rem;color:#CBD5E1;">
                    Model Confidence: <strong>{pred['confidence_pct']:.2f}%</strong> • {pred['inference_time_ms']} ms
                </span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.caption(t("confidence_note", lang))
    st.info(pred["referral_guidance"] if lang == "en" else pred["referral_guidance_hi"])

    # 5-class probability bar chart
    labels = list(pred["probabilities_pct"].keys())
    vals = list(pred["probabilities_pct"].values())
    fig = go.Figure(
        go.Bar(
            x=vals,
            y=labels,
            orientation="h",
            marker_color=[DR_CLASSES[i]["color"] for i in range(5)],
            text=[f"{v:.1f}%" for v in vals],
            textposition="auto",
        )
    )
    fig.update_layout(
        title=f"{side_title} — 5-Class Probability Distribution",
        xaxis_title="Probability (%)",
        xaxis=dict(range=[0, 100]),
        height=270,
        margin=dict(l=10, r=10, t=35, b=10),
        template="plotly_dark",
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    st.plotly_chart(fig, use_container_width=True)

    # Grad-CAM Explainability
    with st.expander(f"Explainable AI — Grad-CAM ({side_title})"):
        gcam = generate_gradcam(
            predictor.model,
            rgb,
            class_index=cls_id,
            mode=predictor.model_type,
        )
        if gcam["supported"]:
            gc1, gc2, gc3 = st.columns(3)
            gc1.image(gcam["original"], caption="Original (224x224)", use_container_width=True)
            gc2.image(gcam["heatmap"], caption="Grad-CAM Heatmap", use_container_width=True)
            gc3.image(gcam["overlay"], caption="Overlay", use_container_width=True)
            st.caption(gcam["explanation"])
        else:
            st.warning(gcam["reason"])

    return {
        "eye_side": eye_side,
        "quality_state": state,
        "prediction": pred,
        "image": rgb,
    }


def render_ai_screening_page(lang: str = "en"):
    st.markdown("## " + t("nav_ai_screening", lang))
    st.caption("Upload Right Eye (OD) and/or Left Eye (OS) retinal fundus images for independent quality validation, 5-class DR screening, Grad-CAM explainability, and combined bilateral PDF reporting.")

    camps_df = get_camps()
    camp_options = {f"{r['camp_name']} ({r['camp_id']})": r["camp_id"] for _, r in camps_df.iterrows()} if not camps_df.empty else {"Default Camp": None}

    with st.container():
        m1, m2, m3, m4 = st.columns(4)
        with m1:
            model_choice = st.selectbox(
                "Model Architecture",
                ["hf_efficientnet", "efficientnet", "baseline"],
                format_func=lambda x: (
                    "EfficientNetB0 (Hugging Face)"
                    if x == "hf_efficientnet"
                    else ("EfficientNetB0 (Local)" if x == "efficientnet" else "Baseline 4-Block CNN")
                ),
            )
        with m2:
            patient_ref = st.text_input("Anonymous Patient Ref ID", placeholder="Auto-generated if blank")
        with m3:
            camp_label = st.selectbox("Screening Camp", list(camp_options.keys()))
            selected_camp_id = camp_options[camp_label]
        with m4:
            age_group = st.selectbox("Age Group", ["18-34", "35-44", "45-54", "55-64", "65+"])

    c_gen, c_yrs, c_cons = st.columns([1, 1, 2])
    with c_gen:
        gender = st.selectbox("Gender", ["M", "F", "Other"])
    with c_yrs:
        dm_years = st.number_input("Diabetes Duration (yrs)", min_value=0, max_value=70, value=5)
    with c_cons:
        consent_ok = st.checkbox(t("consent_label", lang), value=False)

    predictor = _get_predictor(model_choice)
    if not predictor.is_ready:
        st.warning(predictor.load_error)

    st.markdown("---")
    col_od, col_os = st.columns(2)
    with col_od:
        od_res = _render_single_eye_panel("OD", predictor, lang)
    with col_os:
        os_res = _render_single_eye_panel("OS", predictor, lang)

    eye_results = [r for r in (od_res, os_res) if r is not None]
    if eye_results:
        st.markdown("---")
        b1, b2 = st.columns(2)
        with b1:
            if st.button("💾 Save Bilateral Screening Record to Local Queue", use_container_width=True):
                if not consent_ok:
                    st.error("Please confirm patient consent before saving screening records.")
                else:
                    pid = register_patient(patient_ref, age_group, gender, dm_years, selected_camp_id, consent_confirmed=True)
                    saved_ids = []
                    for er in eye_results:
                        sid = save_screening_record(
                            patient_ref_id=pid,
                            camp_id=selected_camp_id,
                            eye_side=er["eye_side"],
                            quality_state=er["quality_state"],
                            prediction=er["prediction"],
                            source_mode="AI Screening Upload",
                        )
                        er["screening_id"] = sid
                        saved_ids.append(f"{er['eye_side']}:{sid}")
                    log_audit(
                        st.session_state.get("auth_role") or "Guest",
                        st.session_state.get("auth_user") or "Guest",
                        "SAVE_SCREENING",
                        target_id=pid,
                        details=", ".join(saved_ids),
                    )
                    st.success(f"Saved under Patient Ref **{pid}** ({', '.join(saved_ids)}). Status: Queued (Local SQLite).")

        with b2:
            pdf_bytes = generate_screening_pdf(
                patient_ref_id=patient_ref.strip() or "SESSION-TEMP-PT",
                camp_name=camp_label,
                screening_date="Today",
                eye_results=eye_results,
            )
            st.download_button(
                "📄 Download Combined Screening PDF Report",
                data=pdf_bytes,
                file_name=f"RetinaReach_Report_{(patient_ref.strip() or 'temp')}.pdf",
                mime="application/pdf",
                use_container_width=True,
            )

    st.markdown(f'<div class="rr-disclaimer">{MEDICAL_DISCLAIMER}</div>', unsafe_allow_html=True)
