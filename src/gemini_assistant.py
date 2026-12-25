"""Gemini API educational assistant for RetinaReach using the official google-genai SDK."""
import os
import streamlit as st

try:
    from google import genai
    from google.genai import types
    GENAI_SDK_AVAILABLE = True
except Exception:
    GENAI_SDK_AVAILABLE = False


SYSTEM_INSTRUCTION = """You are the RetinaReach Educational Healthcare Assistant, built for rural health camps at Technocrats Institute of Technology (TIT), Bhopal.
STRICT MEDICAL SAFETY RULES:
1. You must NEVER independently diagnose patients, prescribe medications, or override a doctor.
2. You must NEVER invent patient information, clinical results, or treatment plans.
3. Always clarify that RetinaReach's CNN/EfficientNetB0 model provides screening support ONLY, not a clinical diagnosis.
4. Explain Diabetic Retinopathy (DR) severity categories (0: No DR, 1: Mild NPDR, 2: Moderate NPDR, 3: Severe NPDR, 4: Proliferative DR) in clear, compassionate, accessible language.
5. Support both English and simple Hindi when requested.
6. Encourage professional dilated eye examination by an ophthalmologist and explain how patients can prepare for their appointment (carry blood sugar records, previous prescriptions, arrange transport if pupil dilation drops are used)."""


def get_gemini_api_key() -> str | None:
    """Securely read GEMINI_API_KEY from Streamlit secrets or environment variables."""
    try:
        if "GEMINI_API_KEY" in st.secrets:
            val = str(st.secrets["GEMINI_API_KEY"]).strip()
            if val and "your-gemini-api-key" not in val:
                return val
    except Exception:
        pass
    env_val = os.environ.get("GEMINI_API_KEY", "").strip()
    return env_val if env_val else None


def is_gemini_configured() -> bool:
    return GENAI_SDK_AVAILABLE and (get_gemini_api_key() is not None)


def ask_gemini_assistant(
    user_prompt: str,
    language: str = "English",
    screening_context: str | None = None,
) -> tuple[bool, str]:
    """Send an educational query to Gemini using the official google-genai SDK."""
    if not GENAI_SDK_AVAILABLE:
        return False, "The `google-genai` SDK is not installed in this environment."

    api_key = get_gemini_api_key()
    if not api_key:
        return (
            False,
            "GEMINI_API_KEY is not configured. Add it to `.streamlit/secrets.toml` or environment variables. "
            "All core AI retinal screening features continue to work normally without Gemini.",
        )

    lang_note = (
        "Respond in simple, respectful Hindi (Devanagari script) suitable for rural healthcare workers and patients."
        if language == "Hindi"
        else "Respond in clear, accessible English."
    )
    context_block = f"\n[Model Screening Summary Context — Educational Explanation Only]:\n{screening_context}\n" if screening_context else ""
    full_prompt = f"{lang_note}{context_block}\nUser Question: {user_prompt}"

    try:
        client = genai.Client(api_key=api_key)
        response = client.models.generate_content(
            model="gemini-2.5-flash",
            contents=full_prompt,
            config=types.GenerateContentConfig(
                system_instruction=SYSTEM_INSTRUCTION,
                temperature=0.3,
                max_output_tokens=700,
            ),
        )
        text = getattr(response, "text", None) or "No response text returned by Gemini."
        return True, text
    except Exception as exc:
        return False, f"Gemini API request failed: {exc}"
