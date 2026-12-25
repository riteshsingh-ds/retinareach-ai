# RetinaReach — Diabetic Retinopathy Screening Aid for Rural Camps

**Institution:** Technocrats Institute of Technology (TIT), Bhopal, Madhya Pradesh, India  
**Developer:** Ritesh Kumar Singh (B.Tech CSE — Data Science, Expected Graduation: 2029)

> **Medical Disclaimer:** RetinaReach is a research and educational prototype, **NOT** a clinically validated diagnostic device. Model confidence is not diagnostic certainty. All screening outputs must be reviewed by a qualified ophthalmologist.

## Features
- **Five-Class DR Classification:** `0: No DR`, `1: Mild NPDR`, `2: Moderate NPDR`, `3: Severe NPDR`, `4: Proliferative DR` using **EfficientNetB0** (transfer learning) compared against a **Baseline 4-Block CNN**.
- **Bilateral Eye Screening (OD & OS):** Independent quality validation, prediction, Grad-CAM explainability, and combined bilateral PDF reports.
- **Live Retinal Screening Center:** Modular Hardware Abstraction Layer (`src/camera_adapter.py`) supporting Browser Camera, USB/UVC Fundus Cameras, Vendor SDK interface, and Sample Retinal Demo Mode. Standard laptop webcams are explicitly flagged as unsuitable for retinal imaging.
- **Advanced Image Quality Gate:** Checks readability, resolution, Laplacian blur, brightness, contrast, retinal field-of-view heuristics, and SHA-256 duplicate detection.
- **Gemini Educational Assistant:** Powered by `google-genai` SDK in English and simple Hindi, strictly separated from model predictions.
- **Rural Camp Operations & Privacy:** SQLite local persistence (PostgreSQL-ready), Role-Based Access Control (`Healthcare Worker`, `Administrator`), consent confirmation, audit logs, and CSV/Excel exports.
- **Presentation Mode:** 15-slide interactive project showcase for academic demonstrations.

## Project Structure
```
retinareach/
├── app.py                          # Main Streamlit application
├── requirements.txt                # Runtime dependencies
├── .streamlit/
│   ├── config.toml                 # Deep-navy / medical-teal theme
│   └── secrets.toml.example        # Template for GEMINI_API_KEY & passcodes
├── src/
│   ├── config.py                   # Paths, DR classes, branding, auto-discovery
│   ├── preprocessing.py            # OpenCV/Pillow cropping & CLAHE
│   ├── quality_check.py            # Blur, brightness, contrast, FOV, duplicate gate
│   ├── train.py                    # Patient-level split training & evaluation
│   ├── model_pipeline.py           # Independent inference loader
│   ├── gradcam.py                  # Grad-CAM explainable AI heatmaps
│   ├── camera_adapter.py           # Hardware Abstraction Layer for cameras
│   ├── database.py                 # Parameterized SQLite repository + exports
│   ├── auth.py                     # RBAC & audit logging
│   ├── gemini_assistant.py         # Google Gemini educational assistant
│   ├── pdf_report.py               # ReportLab bilateral PDF generator
│   ├── i18n.py                     # English & Hindi translations
│   ├── ui_styles.py                # Illuminated CSS design system & SVG logo
│   └── pages/                      # Modular Streamlit pages
├── model/                          # Saved .keras models, metrics JSON, plots
├── assets/sample_retinal_images/   # 10 genuine sample retinal images for demo
├── notebooks/                      # EDA & training notebook
└── tests/                          # Automated test suite
```

## Local Setup & Training
```bash
pip install -r requirements.txt
# Optional: train or re-evaluate models against local dataset
python -m src.train --epochs 6 --max-per-class 600
# Run Streamlit app
streamlit run app.py
```

## Streamlit Community Cloud Deployment
1. Push this repository to GitHub (`.gitignore` excludes the 10GB raw dataset, local `.db` files, and `secrets.toml`).
2. In Streamlit Community Cloud, create a new app pointing to `app.py`.
3. Add `GEMINI_API_KEY` (and optional `WORKER_PASSCODE` / `ADMIN_PASSCODE`) under **App Settings → Secrets**.
4. Ensure `model/*.keras` artifacts are included (or hosted externally via Git LFS / object storage if exceeding 100 MB; our saved `.keras` artifacts are compact enough for standard Git/GitHub).
5. The app starts cleanly without the 10GB training dataset using `assets/sample_retinal_images/` for demo mode.
