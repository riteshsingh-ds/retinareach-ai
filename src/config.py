"""Central configuration, constants, class mappings, and path auto-discovery for RetinaReach."""
import os
from pathlib import Path

# Project & Institution Identity
PROJECT_NAME = "RetinaReach"
PROJECT_FULL_TITLE = "Diabetic Retinopathy Screening Aid for Rural Camps"
INSTITUTION_NAME = "TECHNOCRATS INSTITUTE OF TECHNOLOGY"
INSTITUTION_SHORT = "TIT, Bhopal"
INSTITUTION_LOCATION = "Bhopal, Madhya Pradesh, India"
DEVELOPER_NAME = "Ritesh Kumar Singh"
DEVELOPER_COURSE = "B.Tech CSE (Data Science)"
DEVELOPER_GRADUATION = "2029"

# Paths
BASE_DIR = Path(__file__).resolve().parent.parent
MODEL_DIR = BASE_DIR / "model"
ASSETS_DIR = BASE_DIR / "assets"
SAMPLE_IMAGES_DIR = ASSETS_DIR / "sample_retinal_images"
DATA_DIR = BASE_DIR / "data"
DB_PATH = DATA_DIR / "retinareach.db"

# Ensure runtime directories exist
for _d in (MODEL_DIR, ASSETS_DIR, SAMPLE_IMAGES_DIR, DATA_DIR):
    _d.mkdir(parents=True, exist_ok=True)

# Auto-discover Dataset Root (never hardcode a single assumption)
CANDIDATE_DATASET_PATHS = [
    os.environ.get("RETINAREACH_DATASET_DIR", ""),
    r"d:\Downloads\archive (3)",
    str(BASE_DIR / "dataset"),
    str(BASE_DIR / "data" / "aptos"),
]


def discover_dataset_paths() -> dict:
    """Locate the uploaded retinal dataset and trainLabels.csv if present."""
    for candidate in CANDIDATE_DATASET_PATHS:
        if not candidate:
            continue
        p = Path(candidate)
        if not p.exists():
            continue
        csv_path = p / "trainLabels.csv"
        nested_img = p / "colored_images" / "colored_images"
        flat_img = p / "colored_images"
        img_root = nested_img if nested_img.exists() else (flat_img if flat_img.exists() else p)
        if csv_path.exists() and img_root.exists():
            return {
                "found": True,
                "dataset_root": str(p),
                "csv_path": str(csv_path),
                "image_root": str(img_root),
            }
    return {"found": False, "dataset_root": None, "csv_path": None, "image_root": None}


# Five-Class Diabetic Retinopathy Definitions
DR_CLASSES = {
    0: {
        "name": "No DR",
        "short": "No DR",
        "folder": "No_DR",
        "severity_level": 0,
        "color": "#10B981",
        "badge": "Low Priority",
        "referral": "Routine annual retinal screening recommended. Maintain blood sugar, blood pressure, and lipid control.",
        "referral_hi": "नियमित वार्षिक आंखों की जांच की सलाह दी जाती है। शुगर और ब्लड प्रेशर नियंत्रित रखें।",
    },
    1: {
        "name": "Mild Non-Proliferative DR",
        "short": "Mild NPDR",
        "folder": "Mild",
        "severity_level": 1,
        "color": "#3B82F6",
        "badge": "Follow-Up (6-12 Mo)",
        "referral": "Schedule follow-up retinal examination within 6–12 months with an ophthalmologist or optometrist.",
        "referral_hi": "6 से 12 महीनों के भीतर नेत्र विशेषज्ञ से दोबारा जांच कराएं।",
    },
    2: {
        "name": "Moderate Non-Proliferative DR",
        "short": "Moderate NPDR",
        "folder": "Moderate",
        "severity_level": 2,
        "color": "#F59E0B",
        "badge": "Refer (3-6 Mo)",
        "referral": "Refer to an ophthalmologist within 3–6 months for dilated fundus examination and clinical grading.",
        "referral_hi": "3 से 6 महीनों के भीतर नेत्र रोग विशेषज्ञ (ऑप्थैल्मोलॉजिस्ट) को दिखाएं।",
    },
    3: {
        "name": "Severe Non-Proliferative DR",
        "short": "Severe NPDR",
        "folder": "Severe",
        "severity_level": 3,
        "color": "#F97316",
        "badge": "Urgent Referral",
        "referral": "Urgent ophthalmology referral recommended within 2–4 weeks. High risk of progression to proliferative DR.",
        "referral_hi": "2 से 4 सप्ताह के भीतर तुरंत नेत्र विशेषज्ञ से जांच कराएं। बीमारी बढ़ने का उच्च जोखिम है।",
    },
    4: {
        "name": "Proliferative DR",
        "short": "Proliferative DR",
        "folder": "Proliferate_DR",
        "severity_level": 4,
        "color": "#EF4444",
        "badge": "Immediate Referral",
        "referral": "Immediate specialist ophthalmology evaluation required. High risk of vision-threatening complications.",
        "referral_hi": "तत्काल नेत्र रोग विशेषज्ञ से मिलें। दृष्टि को गंभीर खतरा हो सकता है।",
    },
}

IMAGE_SIZE = (224, 224)
MAX_UPLOAD_MB = 20
ALLOWED_EXTENSIONS = {"png", "jpg", "jpeg", "bmp", "tif", "tiff"}

EFFICIENTNET_MODEL_PATH = MODEL_DIR / "efficientnet_b0_dr.keras"
TFLITE_MODEL_PATH = MODEL_DIR / "efficientnet_b0_dr_fp16.tflite"
BASELINE_MODEL_PATH = MODEL_DIR / "baseline_cnn_dr.keras"
MODEL_CONFIG_PATH = MODEL_DIR / "model_config.json"
EVALUATION_METRICS_PATH = MODEL_DIR / "evaluation_metrics.json"
COMPARISON_METRICS_PATH = MODEL_DIR / "comparison_metrics.json"

MEDICAL_DISCLAIMER = (
    "RESEARCH & EDUCATIONAL PROTOTYPE DISCLAIMER: RetinaReach is an AI-assisted screening "
    "support prototype developed at Technocrats Institute of Technology, Bhopal for rural health "
    "camp workflow demonstration. It is NOT a clinically validated diagnostic device. Model confidence "
    "is not diagnostic certainty. All screening results must be reviewed by a qualified ophthalmologist."
)

MEDICAL_DISCLAIMER_HI = (
    "अस्वीकरण: RetinaReach एक शोध और शैक्षिक प्रोटोटाइप है, यह कोई प्रमाणित चिकित्सा निदान उपकरण नहीं है। "
    "मॉडल का विश्वास (Confidence) चिकित्सा निश्चितता नहीं है। अंतिम जांच के लिए योग्य नेत्र रोग विशेषज्ञ से परामर्श अवश्य लें।"
)
