"""Multilingual support (English and Simple Hindi) for RetinaReach."""

TRANSLATIONS = {
    "en": {
        "app_subtitle": "Diabetic Retinopathy Screening Aid for Rural Camps",
        "nav_home": "Home",
        "nav_dashboard": "Screening Dashboard",
        "nav_ai_screening": "AI Screening (Bilateral)",
        "nav_live_camp": "Live Retinal Screening Center",
        "nav_patients": "Patient & Camp Management",
        "nav_gemini": "Gemini AI Assistant",
        "nav_analytics": "Camp Analytics",
        "nav_reports": "Report Center",
        "nav_presentation": "Presentation Mode",
        "nav_about": "About Project",
        "consent_label": "I confirm patient verbal/written consent has been obtained for retinal screening and temporary image processing.",
        "quality_pass": "Suitable for model processing",
        "quality_retake": "Retake recommended",
        "quality_manual": "Manual professional assessment required",
        "quality_fail_msg": "Image quality insufficient. Please capture another retinal image or request manual examination.",
        "right_eye": "Right Eye (OD)",
        "left_eye": "Left Eye (OS)",
        "run_screening": "Run AI Screening",
        "confidence_note": "Note: Model confidence is NOT diagnostic certainty. A single threshold cannot guarantee medical safety.",
        "disclaimer_short": "Research & educational prototype — NOT a clinically validated diagnostic device.",
        "offline_queue": "Offline-Friendly Local Queue",
    },
    "hi": {
        "app_subtitle": "ग्रामीण स्वास्थ्य शिविरों के लिए डायबिटिक रेटिनोपैथी स्क्रीनिंग सहायता",
        "nav_home": "मुख्य पृष्ठ",
        "nav_dashboard": "स्क्रीनिंग डैशबोर्ड",
        "nav_ai_screening": "AI जांच (दोनों आंखें)",
        "nav_live_camp": "लाइव रेटिनल स्क्रीनिंग केंद्र",
        "nav_patients": "रोगी और शिविर प्रबंधन",
        "nav_gemini": "Gemini AI सहायक",
        "nav_analytics": "शिविर विश्लेषण",
        "nav_reports": "रिपोर्ट केंद्र",
        "nav_presentation": "प्रस्तुति मोड",
        "nav_about": "परियोजना के बारे में",
        "consent_label": "मैं पुष्टि करता/करती हूं कि रेटिना जांच और अस्थायी इमेज प्रोसेसिंग के लिए रोगी की सहमति ले ली गई है।",
        "quality_pass": "मॉडल जांच के लिए उपयुक्त",
        "quality_retake": "दोबारा फोटो लेने की सलाह",
        "quality_manual": "विशेषज्ञ द्वारा मैनुअल जांच आवश्यक",
        "quality_fail_msg": "इमेज की गुणवत्ता पर्याप्त नहीं है। कृपया दूसरी रेटिना फोटो लें या डॉक्टर से मैनुअल जांच कराएं।",
        "right_eye": "दाहिनी आंख (OD)",
        "left_eye": "बायां आंख (OS)",
        "run_screening": "AI जांच शुरू करें",
        "confidence_note": "नोट: मॉडल का विश्वास (Confidence) चिकित्सा निश्चितता नहीं है। अंतिम निर्णय डॉक्टर द्वारा ही लिया जाना चाहिए।",
        "disclaimer_short": "शोध और शैक्षिक प्रोटोटाइप — यह प्रमाणित चिकित्सा निदान उपकरण नहीं है।",
        "offline_queue": "ऑफलाइन स्थानीय कतार (सिंक के लिए तैयार)",
    },
}


def t(key: str, lang: str = "en") -> str:
    """Translate key to 'en' or 'hi' with English fallback."""
    return TRANSLATIONS.get(lang, TRANSLATIONS["en"]).get(key, TRANSLATIONS["en"].get(key, key))
