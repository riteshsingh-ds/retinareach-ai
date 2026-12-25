"""Page 6: Gemini AI Educational Healthcare Assistant (English & Hindi)."""
import streamlit as st
from src.config import MEDICAL_DISCLAIMER
from src.gemini_assistant import ask_gemini_assistant, is_gemini_configured


def render_gemini_page(lang: str = "en"):
    st.markdown("## 🤖 Gemini AI Educational Healthcare Assistant")
    st.markdown(
        """
        <div class="rr-card" style="border-left:4px solid #0EA5E9;">
            <strong style="color:#38BDF8;">Medical Safety Separation:</strong>
            <span style="color:#E2E8F0;font-size:0.9rem;">
            Gemini provides <strong>educational explanations only</strong> (DR severity levels, diabetes eye-care guidance,
            and appointment preparation in English &amp; Hindi). It does <strong>not</strong> diagnose patients or replace
            the trained CNN classification model or a qualified ophthalmologist.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    configured = is_gemini_configured()
    if configured:
        st.success("Gemini API Key detected (`google-genai` SDK ready).")
    else:
        st.warning(
            "GEMINI_API_KEY is not configured. Add it to `.streamlit/secrets.toml` or environment variables "
            "to enable live Gemini responses. Core AI retinal screening continues working normally."
        )

    c1, c2 = st.columns([1, 2])
    with c1:
        resp_lang = st.radio("Response Language", ["English", "Hindi"], horizontal=True)
    with c2:
        quick_topic = st.selectbox(
            "Quick Educational Topics",
            [
                "Custom Question",
                "Explain the 5 Diabetic Retinopathy severity levels simply",
                "How should a diabetic patient prepare for an eye specialist appointment?",
                "Why is annual retinal screening important even without vision symptoms?",
                "Explain Moderate Non-Proliferative DR in simple rural-friendly terms",
            ],
        )

    screening_ctx = st.text_area(
        "Optional: Paste Screening Output Summary for Educational Explanation",
        placeholder="e.g. Right Eye (OD): Moderate Non-Proliferative DR (Confidence: 79.5%) — Refer within 3-6 months.",
        height=80,
    )

    st.session_state.setdefault("gemini_chat", [])
    user_q = st.text_input(
        "Ask a diabetes & eye-health education question:",
        value="" if quick_topic == "Custom Question" else quick_topic,
    )

    if st.button("Ask Gemini Assistant", use_container_width=True):
        if not user_q.strip():
            st.warning("Please enter a question.")
        else:
            with st.spinner("Generating educational explanation..."):
                ok, reply = ask_gemini_assistant(
                    user_prompt=user_q,
                    language=resp_lang,
                    screening_context=screening_ctx.strip() or None,
                )
            st.session_state["gemini_chat"].append({"q": user_q, "lang": resp_lang, "ok": ok, "a": reply})

    for item in reversed(st.session_state["gemini_chat"]):
        st.markdown(
            f"""
            <div class="rr-card">
                <div style="font-size:0.8rem;color:#2DD4BF;font-weight:700;">QUESTION ({item['lang']})</div>
                <div style="color:#F8FAFC;margin-bottom:0.6rem;">{item['q']}</div>
                <div style="font-size:0.8rem;color:#38BDF8;font-weight:700;">AI EDUCATIONAL EXPLANATION</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        if item["ok"]:
            st.markdown(item["a"])
        else:
            st.error(item["a"])

    st.markdown(f'<div class="rr-disclaimer">{MEDICAL_DISCLAIMER}</div>', unsafe_allow_html=True)
