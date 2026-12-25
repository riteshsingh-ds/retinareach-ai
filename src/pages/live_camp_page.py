"""Page 4: LIVE RETINAL SCREENING CENTER — Top Priority Module.

Supports:
1. Browser Camera Input (with explicit warning: standard laptop webcams are NOT retinal cameras)
2. USB Fundus Camera Adapter (via modular HAL in src/camera_adapter.py)
3. Vendor Clinical SDK Adapter (documented hardware contract)
4. Uploaded Fundus Image / Sample Retinal Demonstration Mode
Features: Live preview, Start/Stop/Freeze/Retake, Quality Gate, Automatic Preprocessing,
One-click AI inference, Bilateral (OD/OS) session workflow, and Screening History.
"""
import streamlit as st
from src.camera_adapter import (
    USBFundusCameraAdapter,
    VendorSDKAdapter,
    get_sample_retinal_images,
)
from src.config import DR_CLASSES, MEDICAL_DISCLAIMER
from src.database import get_camps, get_screenings, log_audit, register_patient, save_screening_record
from src.i18n import t
from src.model_pipeline import RetinaReachPredictor
from src.preprocessing import load_image_rgb
from src.quality_check import assess_retinal_quality


@st.cache_resource(show_spinner="Loading RetinaReach AI model from Hugging Face...")
def _get_predictor() -> RetinaReachPredictor:
    return RetinaReachPredictor(model_type="hf_efficientnet")


def render_live_camp_page(lang: str = "en"):
    st.markdown("## Live Retinal Screening Center")
    st.markdown(
        """
        <div class="rr-card" style="border-left:4px solid #F59E0B;padding:0.9rem 1.2rem;">
            <strong style="color:#FBBF24;">Clinical Hardware Notice:</strong>
            <span style="color:#E2E8F0;font-size:0.9rem;">
            A normal laptop webcam <strong>cannot reliably photograph the retina</strong>. Do not use ordinary webcam
            selfies for retinal diagnosis. Connect a compatible USB/UVC fundus camera or vendor-SDK retinal camera,
            or use the Fundus Upload / Sample Demonstration Mode below.
            </span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    usb_adapter = USBFundusCameraAdapter()
    sdk_adapter = VendorSDKAdapter()

    # Session state for Live Camp workflow
    st.session_state.setdefault("live_cam_active", False)
    st.session_state.setdefault("live_frozen_frame", None)
    st.session_state.setdefault("live_eye_side", "OD")
    st.session_state.setdefault("live_session_records", [])

    # Camera Status & Acquisition Mode Bar
    s1, s2, s3 = st.columns([1.4, 1.2, 1.2])
    with s1:
        acq_mode = st.selectbox(
            "Acquisition Source",
            [
                "Browser Camera (Compatible Retinal Feed)",
                "USB Retinal Camera (OpenCV HAL)",
                "Sample Retinal Demo Mode (Genuine Fundus)",
                "Fundus Image Upload (Fallback)",
                "Vendor Clinical SDK Adapter",
            ],
        )
    with s2:
        camps_df = get_camps()
        camp_map = {f"{r['camp_name']}": r["camp_id"] for _, r in camps_df.iterrows()} if not camps_df.empty else {"Default Camp": None}
        camp_name = st.selectbox("Active Camp", list(camp_map.keys()), key="live_camp_select")
        camp_id = camp_map[camp_name]
    with s3:
        patient_ref = st.text_input("Patient Ref ID (Anonymous)", placeholder="e.g. CAMP-PT-042", key="live_pt_ref")

    e1, e2, e3 = st.columns([1, 1, 2])
    with e1:
        eye_side = st.radio("Target Eye", ["OD", "OS"], horizontal=True, format_func=lambda x: t("right_eye", lang) if x == "OD" else t("left_eye", lang))
    with e2:
        consent_ok = st.checkbox(t("consent_label", lang), key="live_consent")
    with e3:
        # Hardware connection status indicator
        if "USB" in acq_mode:
            ok, msg = usb_adapter.is_available()
            if ok:
                st.success(f"Status: Connected — {msg}")
            else:
                st.warning(f"Status: Hardware Unavailable — {msg}")
        elif "Vendor" in acq_mode:
            _, msg = sdk_adapter.is_available()
            st.info(f"Status: SDK Interface Ready — {msg}")
        elif "Sample" in acq_mode:
            st.info("Status: Demonstration Mode — Using genuine sample retinal fundus images (not a live camera).")
        elif "Browser" in acq_mode:
            st.info("Status: Browser Camera Ready — Use only with a connected compatible retinal camera feed.")
        else:
            st.info("Status: Fundus File Upload Fallback Ready.")

    st.markdown("---")
    left_col, right_col = st.columns([1.15, 1])

    captured_rgb = None
    with left_col:
        st.markdown("### 1. Live Preview & Capture")
        if "Browser" in acq_mode:
            b1, b2 = st.columns(2)
            if b1.button("▶ Start Camera", use_container_width=True):
                st.session_state["live_cam_active"] = True
            if b2.button("⏹ Stop Camera", use_container_width=True):
                st.session_state["live_cam_active"] = False
                st.session_state["live_frozen_frame"] = None

            if st.session_state["live_cam_active"]:
                cam_file = st.camera_input("Live Retinal Camera Preview (Freeze/Capture)")
                if cam_file is not None:
                    st.session_state["live_frozen_frame"] = load_image_rgb(cam_file.getvalue())
            else:
                st.caption("Camera stopped. Click **Start Camera** to activate browser camera input.")

        elif "USB" in acq_mode:
            devices = usb_adapter.list_devices(max_indices=3)
            if devices:
                dev_idx = st.selectbox("Select Camera Device Index", devices)
                c_cap, c_ret = st.columns(2)
                if c_cap.button("📸 Capture & Freeze Frame", use_container_width=True):
                    frame, msg = usb_adapter.capture_frame(device_index=dev_idx)
                    if frame is not None:
                        st.session_state["live_frozen_frame"] = frame
                        st.success(msg)
                    else:
                        st.error(msg)
                if c_ret.button("🔄 Retake", use_container_width=True):
                    st.session_state["live_frozen_frame"] = None
            else:
                st.error("No USB retinal camera detected. Switch to **Fundus Image Upload (Fallback)** or **Sample Retinal Demo Mode**.")

        elif "Vendor" in acq_mode:
            st.code(
                "class VendorSDKAdapter(RetinalCameraAdapter):\n"
                "    # Integrate manufacturer DLL / TWAIN / DICOM driver here\n"
                "    def capture_frame(self, **kwargs) -> tuple[np.ndarray | None, str]: ...",
                language="python",
            )

        elif "Sample" in acq_mode:
            samples = get_sample_retinal_images()
            if samples:
                chosen = st.selectbox("Select Sample Retinal Image", samples, format_func=lambda p: p.name)
                if st.button("📸 Load Sample Frame", use_container_width=True):
                    st.session_state["live_frozen_frame"] = load_image_rgb(chosen)
            else:
                st.warning("No sample retinal images found in assets/sample_retinal_images/.")

        else:
            up = st.file_uploader("Upload Fundus Image", type=["png", "jpg", "jpeg", "bmp", "tif", "tiff"], key="live_fallback_up")
            if up is not None:
                st.session_state["live_frozen_frame"] = load_image_rgb(up.getvalue())

        captured_rgb = st.session_state.get("live_frozen_frame")
        if captured_rgb is not None:
            st.image(captured_rgb, caption=f"Frozen Frame ({eye_side})", use_container_width=True)
            if st.button("🔄 Clear / Retake Image", use_container_width=True):
                st.session_state["live_frozen_frame"] = None
                st.rerun()

    with right_col:
        st.markdown("### 2. Quality Gate & One-Click Screening")
        if captured_rgb is None:
            st.info("Capture or load a retinal image on the left to begin quality validation and screening.")
        else:
            q_res = assess_retinal_quality(captured_rgb)
            state = q_res["acquisition_state"]
            if q_res["passed"]:
                st.success(f"Quality Check: **{state}**")
            else:
                st.error(f"Quality Check: **{state}**")
                st.warning(q_res["message"])
                for iss in q_res["issues"]:
                    st.write(f"- {iss}")

            st.json(q_res["metrics"])

            if q_res["passed"]:
                predictor = _get_predictor()
                if not predictor.is_ready:
                    st.warning(predictor.load_error)
                else:
                    if st.button("⚡ " + t("run_screening", lang), use_container_width=True):
                        pred = predictor.predict(captured_rgb)
                        st.session_state["live_last_pred"] = pred

                    pred = st.session_state.get("live_last_pred")
                    if pred:
                        c = pred["color"]
                        st.markdown(
                            f"""
                            <div class="rr-card" style="border-left:4px solid {c};">
                                <div style="font-size:0.78rem;color:#94A3B8;">{eye_side} SCREENING RESULT</div>
                                <div style="font-size:1.3rem;font-weight:800;color:#F8FAFC;">
                                    Class {pred['predicted_class']}: {pred['predicted_label']}
                                </div>
                                <div style="color:#CBD5E1;font-size:0.88rem;margin-top:0.3rem;">
                                    Confidence: <strong>{pred['confidence_pct']:.2f}%</strong> •
                                    Priority: <strong>{pred['severity_badge']}</strong> •
                                    {pred['inference_time_ms']} ms
                                </div>
                            </div>
                            """,
                            unsafe_allow_html=True,
                        )
                        st.info(pred["referral_guidance"] if lang == "en" else pred["referral_guidance_hi"])
                        st.caption(t("confidence_note", lang))

                        if st.button("💾 Confirm & Save Eye Record", use_container_width=True):
                            if not consent_ok:
                                st.error("Please confirm patient consent first.")
                            else:
                                pid = register_patient(patient_ref, "45-54", "M", 5, camp_id, consent_confirmed=True)
                                sid = save_screening_record(
                                    patient_ref_id=pid,
                                    camp_id=camp_id,
                                    eye_side=eye_side,
                                    quality_state=state,
                                    prediction=pred,
                                    source_mode=acq_mode,
                                )
                                log_audit(
                                    st.session_state.get("auth_role") or "Guest",
                                    st.session_state.get("auth_user") or "Guest",
                                    "LIVE_CAMP_SAVE",
                                    target_id=sid,
                                    details=f"Patient {pid}, Eye {eye_side}",
                                )
                                st.session_state["live_session_records"].append(
                                    {"screening_id": sid, "patient_ref": pid, "eye": eye_side, "result": pred["predicted_label"], "confidence": pred["confidence_pct"]}
                                )
                                st.success(f"Saved {eye_side} record ({sid}) for Patient **{pid}**.")

    if st.session_state["live_session_records"]:
        st.markdown("### Current Camp Session History")
        st.dataframe(st.session_state["live_session_records"], use_container_width=True)

    st.markdown(f'<div class="rr-disclaimer">{MEDICAL_DISCLAIMER}</div>', unsafe_allow_html=True)
