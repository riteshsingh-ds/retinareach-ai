"""Professional Presentation Mode for College Demonstrations (TIT Bhopal)."""
import streamlit as st
from src.camera_adapter import get_sample_retinal_images
from src.config import (
    DEVELOPER_COURSE,
    DEVELOPER_GRADUATION,
    DEVELOPER_NAME,
    DR_CLASSES,
    INSTITUTION_LOCATION,
    INSTITUTION_NAME,
    MODEL_DIR,
    PROJECT_FULL_TITLE,
    PROJECT_NAME,
)
from src.model_pipeline import load_model_metadata

SLIDES = [
    "1. Title & Identity",
    "2. Real-World Problem & Rural Challenge",
    "3. Proposed RetinaReach Solution",
    "4. System Architecture Diagram",
    "5. Dataset Explanation",
    "6. Model Methodology",
    "7. Five DR Severity Levels",
    "8. Model Evaluation & Comparison",
    "9. Live Retinal Screening Workflow",
    "10. Grad-CAM Explainable AI",
    "11. Gemini Educational Assistant",
    "12. Camp Analytics & Offline Queue",
    "13. Limitations & Clinical Safety",
    "14. Future Scope",
    "15. Developer & Institution Credits",
]


def render_presentation_page(lang: str = "en"):
    st.markdown("## 🎓 Presentation Mode — Project Showcase")
    st.session_state.setdefault("pres_slide_idx", 0)

    c_prev, c_sel, c_next = st.columns([1, 3, 1])
    with c_prev:
        if st.button("◀ Previous", use_container_width=True):
            st.session_state["pres_slide_idx"] = max(0, st.session_state["pres_slide_idx"] - 1)
    with c_sel:
        idx = st.selectbox(
            "Slide",
            range(len(SLIDES)),
            index=st.session_state["pres_slide_idx"],
            format_func=lambda i: SLIDES[i],
            label_visibility="collapsed",
        )
        st.session_state["pres_slide_idx"] = idx
    with c_next:
        if st.button("Next ▶", use_container_width=True):
            st.session_state["pres_slide_idx"] = min(len(SLIDES) - 1, st.session_state["pres_slide_idx"] + 1)

    slide = st.session_state["pres_slide_idx"]
    st.progress((slide + 1) / len(SLIDES))

    if slide == 0:
        st.markdown(
            f"""
            <div class="rr-hero" style="text-align:center;padding:2.6rem;">
                <div style="color:#2DD4BF;font-weight:700;letter-spacing:0.1em;">{INSTITUTION_NAME} • {INSTITUTION_LOCATION}</div>
                <h1 style="font-size:3rem;margin:0.5rem 0;color:#F8FAFC;">{PROJECT_NAME}</h1>
                <h3 style="color:#BAE6FD;font-weight:500;">{PROJECT_FULL_TITLE}</h3>
                <p style="color:#CBD5E1;margin-top:1.2rem;">
                    Presented by <strong>{DEVELOPER_NAME}</strong> • {DEVELOPER_COURSE} (Class of {DEVELOPER_GRADUATION})
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 1:
        st.markdown(
            """
            <div class="rr-card">
                <h3 style="color:#38BDF8;">Real-World Problem &amp; Rural Healthcare Challenge</h3>
                <ul style="font-size:1.05rem;line-height:1.8;color:#E2E8F0;">
                    <li>Diabetic Retinopathy (DR) damages retinal blood vessels and causes preventable blindness.</li>
                    <li>Early stages (Mild/Moderate NPDR) are often asymptomatic — patients do not seek care in time.</li>
                    <li>Rural camps lack on-site ophthalmologists and specialized grading infrastructure.</li>
                    <li>Poorly captured or blurry fundus images waste specialist review capacity.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 2:
        st.markdown(
            """
            <div class="rr-card">
                <h3 style="color:#2DD4BF;">Proposed RetinaReach Solution</h3>
                <ul style="font-size:1.05rem;line-height:1.8;color:#E2E8F0;">
                    <li><strong>On-Site Quality Gate:</strong> Rejects blurry, dark, overexposed, or non-retinal images before AI prediction.</li>
                    <li><strong>Bilateral (OD/OS) AI Triage:</strong> EfficientNetB0 classifies 5 DR stages independently for each eye.</li>
                    <li><strong>Explainable AI &amp; Bilingual Support:</strong> Grad-CAM heatmaps + English/Hindi UI &amp; Gemini education.</li>
                    <li><strong>Offline-Friendly Camp Queue:</strong> Local SQLite storage + PDF referral reports.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 3:
        st.markdown("### System Architecture Diagram")
        st.graphviz_chart(
            """
            digraph G {
                rankdir=LR;
                bgcolor="transparent";
                node [shape=box, style="rounded,filled", fillcolor="#0D1E36", color="#0EA5E9", fontcolor="#F8FAFC"];
                edge [color="#2DD4BF"];
                A [label="Fundus Camera / Upload\n(OD & OS)"];
                B [label="Quality & FOV Gate\n(Blur, Brightness, Contrast)"];
                C [label="OpenCV Preprocessing\n(Crop + CLAHE + 224x224)"];
                D [label="EfficientNetB0\n5-Class Classifier"];
                E [label="Grad-CAM\nExplainability"];
                F [label="SQLite Queue &\nPDF Referral Report"];
                G [label="Gemini Educational\nAssistant (EN/HI)"];
                A -> B -> C -> D;
                D -> E;
                D -> F;
                F -> G;
            }
            """
        )
    elif slide == 4:
        st.markdown(
            """
            <div class="rr-card">
                <h3 style="color:#38BDF8;">Dataset Explanation</h3>
                <p style="font-size:1.02rem;line-height:1.7;color:#E2E8F0;">
                    <strong>Source:</strong> Diabetic Retinopathy Resized Fundus Dataset (<code>trainLabels.csv</code> + <code>colored_images</code>)<br/>
                    <strong>Total Verified Images:</strong> 35,126 PNG fundus images across 17,563 unique patients (left &amp; right eyes).<br/>
                    <strong>Class Distribution:</strong> Class 0 (25,810) | Class 1 (2,443) | Class 2 (5,292) | Class 3 (873) | Class 4 (708).<br/>
                    <strong>Leakage Prevention:</strong> Patient-level <code>GroupShuffleSplit</code> ensures both eyes of a patient stay in the same split.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 5:
        st.markdown(
            """
            <div class="rr-card">
                <h3 style="color:#2DD4BF;">Model Methodology</h3>
                <ul style="font-size:1.02rem;line-height:1.8;color:#E2E8F0;">
                    <li><strong>Preprocessing:</strong> Black-border cropping, LAB-space CLAHE illumination normalization, 224×224 resizing.</li>
                    <li><strong>Primary Model:</strong> EfficientNetB0 (ImageNet transfer learning) + GAP + BatchNorm + Dropout + Dense(256) + Softmax(5).</li>
                    <li><strong>Comparison Model:</strong> Custom 4-Block Baseline CNN (Conv2D + BatchNorm + MaxPool + GAP).</li>
                    <li><strong>Imbalance Handling:</strong> Patient-grouped balanced sampling + balanced class weights + EarlyStopping + ReduceLROnPlateau.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 6:
        from PIL import Image
        cols = st.columns(5)
        samples = get_sample_retinal_images()
        for i, c in enumerate(cols):
            info = DR_CLASSES[i]
            with c:
                st.markdown(f"**Class {i}: {info['short']}**")
                st.caption(info["badge"])
                m = [s for s in samples if f"sample_class{i}_" in s.name and s.exists()]
                if m:
                    try:
                        st.image(Image.open(m[0]).convert("RGB"), width="stretch")
                    except Exception:
                        st.markdown(f'<div class="rr-placeholder">Sample Class {i}</div>', unsafe_allow_html=True)
                else:
                    st.markdown(f'<div class="rr-placeholder">Sample Class {i}</div>', unsafe_allow_html=True)
    elif slide == 7:
        meta = load_model_metadata()
        comp = meta.get("comparison", {})
        if comp:
            st.json({"EfficientNetB0": {k: comp["primary"].get(k) for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro_ovr")}, "Baseline_CNN": {k: comp["baseline"].get(k) for k in ("accuracy", "precision_macro", "recall_macro", "f1_macro", "roc_auc_macro_ovr")}})
            cm_p = MODEL_DIR / "confusion_matrix.png"
            if cm_p.exists():
                st.image(str(cm_p), width=480)
        else:
            st.info("Run `python -m src.train` to populate real model evaluation metrics.")
    elif slide == 8:
        st.markdown(
            """
            <div class="rr-card">
                <h3 style="color:#38BDF8;">Live Retinal Screening Center</h3>
                <p style="font-size:1.02rem;line-height:1.7;color:#E2E8F0;">
                    Modular Hardware Abstraction Layer (HAL) supports Browser Camera, USB/UVC Fundus Cameras,
                    Vendor Clinical SDKs, and Fundus Image Upload Fallback — with explicit safety controls preventing
                    misuse of ordinary laptop webcams.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 9:
        st.markdown(
            """
            <div class="rr-card">
                <h3 style="color:#2DD4BF;">Grad-CAM Explainable AI</h3>
                <p style="font-size:1.02rem;line-height:1.7;color:#E2E8F0;">
                    Computes gradient-weighted class activation maps on the final convolutional layer, displaying
                    Original, Heatmap, and Overlay views side-by-side. Presented strictly as an approximate research
                    visualization, not clinical proof of disease.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 10:
        st.markdown(
            """
            <div class="rr-card">
                <h3 style="color:#38BDF8;">Gemini Educational Healthcare Assistant</h3>
                <p style="font-size:1.02rem;line-height:1.7;color:#E2E8F0;">
                    Powered by the official <code>google-genai</code> SDK, providing English &amp; Hindi educational
                    explanations of DR stages and specialist appointment preparation while strictly separating AI
                    education from model predictions.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 11:
        st.markdown(
            """
            <div class="rr-card">
                <h3 style="color:#2DD4BF;">Camp Analytics &amp; Offline-Friendly Operations</h3>
                <p style="font-size:1.02rem;line-height:1.7;color:#E2E8F0;">
                    SQLite local persistence queues anonymous patient (OD/OS) screenings offline with CSV/Excel export,
                    Role-Based Access Control (Healthcare Worker / Administrator), and Audit Logs.
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 12:
        st.markdown(
            """
            <div class="rr-card" style="border-left:4px solid #EF4444;">
                <h3 style="color:#F87171;">Limitations &amp; Clinical Safety</h3>
                <ul style="font-size:1.02rem;line-height:1.8;color:#E2E8F0;">
                    <li>Research and educational prototype — NOT a clinically validated diagnostic device.</li>
                    <li>Model confidence is not diagnostic certainty; no single threshold guarantees medical safety.</li>
                    <li>Requires qualified ophthalmologist review and clinical governance before real patient deployment.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 13:
        st.markdown(
            """
            <div class="rr-card">
                <h3 style="color:#38BDF8;">Future Scope</h3>
                <ul style="font-size:1.02rem;line-height:1.8;color:#E2E8F0;">
                    <li>Full-dataset GPU fine-tuning with multi-center clinical validation trials.</li>
                    <li>Direct DICOM/PACS integration with portable rural fundus cameras.</li>
                    <li>Cloud PostgreSQL synchronization with ABHA/tele-ophthalmology referral networks.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    elif slide == 14:
        st.markdown(
            f"""
            <div class="rr-hero" style="text-align:center;">
                <h2 style="color:#2DD4BF;">Thank You!</h2>
                <p style="font-size:1.1rem;color:#F8FAFC;">
                    <strong>{DEVELOPER_NAME}</strong> — {DEVELOPER_COURSE} (Expected Graduation: {DEVELOPER_GRADUATION})<br/>
                    {INSTITUTION_NAME}, {INSTITUTION_LOCATION}
                </p>
            </div>
            """,
            unsafe_allow_html=True,
        )
