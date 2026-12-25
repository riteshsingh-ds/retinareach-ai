"""Automated end-to-end test suite for RetinaReach (using built-in unittest)."""
import os
import tempfile
import unittest
from pathlib import Path
import numpy as np

from src.config import DR_CLASSES, EFFICIENTNET_MODEL_PATH, SAMPLE_IMAGES_DIR
from src.database import (
    create_camp,
    delete_patient_record,
    export_dataframe_csv,
    get_camps,
    get_screenings,
    init_db,
    register_patient,
    save_screening_record,
)
from src.gemini_assistant import ask_gemini_assistant
from src.gradcam import generate_gradcam
from src.hf_model_loader import HF_MODEL_PATH, HFRetinaReachModel
from src.model_pipeline import RetinaReachPredictor
from src.pdf_report import generate_screening_pdf
from src.quality_check import STATE_SUITABLE, assess_retinal_quality, validate_uploaded_file
from src.tflite_model_loader import TFLiteRetinaReachModel


class TestRetinaReach(unittest.TestCase):
    def test_sample_retinal_images_pass_quality_and_inference(self):
        samples = sorted(SAMPLE_IMAGES_DIR.glob("*.png"))
        self.assertGreaterEqual(len(samples), 5, "Expected bundled sample retinal images.")
        q_res = assess_retinal_quality(samples[0])
        self.assertTrue(q_res["passed"])
        self.assertEqual(q_res["acquisition_state"], STATE_SUITABLE)

        if EFFICIENTNET_MODEL_PATH.exists():
            predictor = RetinaReachPredictor("efficientnet")
            self.assertTrue(predictor.is_ready)
            pred = predictor.predict(samples[0])
            self.assertIn(pred["predicted_class"], DR_CLASSES)
            self.assertLess(abs(sum(pred["probabilities_raw"]) - 1.0), 1e-3)

            gcam = generate_gradcam(
                predictor.model,
                samples[0],
                class_index=pred["predicted_class"],
                mode="efficientnet",
            )
            self.assertTrue(gcam["supported"])
            self.assertIsNotNone(gcam["overlay"])

    def test_invalid_and_blank_images_rejected(self):
        ok, _ = validate_uploaded_file("malware.exe", 1024)
        self.assertFalse(ok)

        black = np.zeros((224, 224, 3), dtype=np.uint8)
        q_black = assess_retinal_quality(black)
        self.assertFalse(q_black["passed"])
        self.assertIn("Image quality insufficient", q_black["message"])

        white = np.full((224, 224, 3), 255, dtype=np.uint8)
        q_white = assess_retinal_quality(white)
        self.assertFalse(q_white["passed"])

        # Simulated webcam portrait (warm indoor skin/wall, bright corners -> no circular fundus border)
        webcam_sim = np.full((224, 224, 3), [170, 145, 130], dtype=np.uint8)
        q_webcam = assess_retinal_quality(webcam_sim)
        self.assertFalse(q_webcam["passed"])
        self.assertIn("Image quality insufficient", q_webcam["message"])

    def test_database_and_pdf_pipeline(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            db_file = Path(tmpdir) / "test.db"
            init_db(db_file)
            cid = create_camp("Test Rural Camp", "Bhopal", "2026-12-25", "Tester", db_path=db_file)
            self.assertIn(cid, get_camps(db_path=db_file)["camp_id"].values)

            pid = register_patient("TEST-PT-1", "45-54", "M", 7, cid, db_path=db_file)
            pred_mock = {
                "predicted_class": 2,
                "predicted_label": "Moderate Non-Proliferative DR",
                "confidence_pct": 81.5,
                "probabilities_pct": {DR_CLASSES[i]["name"]: 20.0 for i in range(5)},
                "severity_badge": "Refer (3-6 Mo)",
                "referral_guidance": DR_CLASSES[2]["referral"],
                "model_version": "1.0.0",
                "inference_time_ms": 35.0,
            }
            sid_od = save_screening_record(pid, cid, "OD", STATE_SUITABLE, pred_mock, db_path=db_file)
            sid_os = save_screening_record(pid, cid, "OS", STATE_SUITABLE, pred_mock, db_path=db_file)
            df = get_screenings(camp_id=cid, db_path=db_file)
            self.assertEqual(len(df), 2)

            csv_bytes = export_dataframe_csv(df)
            self.assertIn(b"TEST-PT-1", csv_bytes)

            pdf_bytes = generate_screening_pdf(
                patient_ref_id=pid,
                camp_name="Test Rural Camp",
                screening_date="2026-12-25",
                eye_results=[
                    {"screening_id": sid_od, "eye_side": "OD", "quality_state": STATE_SUITABLE, "prediction": pred_mock, "image": None},
                    {"screening_id": sid_os, "eye_side": "OS", "quality_state": STATE_SUITABLE, "prediction": pred_mock, "image": None},
                ],
            )
            self.assertTrue(pdf_bytes.startswith(b"%PDF"))

            delete_patient_record(pid, db_path=db_file)
            self.assertEqual(len(get_screenings(camp_id=cid, db_path=db_file)), 0)

    def test_gemini_graceful_without_key(self):
        old_key = os.environ.pop("GEMINI_API_KEY", None)
        try:
            ok, msg = ask_gemini_assistant("What is DR?")
            self.assertIsInstance(ok, bool)
            self.assertIsInstance(msg, str)
            self.assertGreater(len(msg), 0)
        finally:
            if old_key is not None:
                os.environ["GEMINI_API_KEY"] = old_key

    def test_hf_model_loading_compatibility_and_all_five_classes(self):
        self.assertTrue(HF_MODEL_PATH.exists(), "Local FP16 TFLite model should be present.")
        tflite_model = TFLiteRetinaReachModel()
        self.assertTrue(tflite_model.is_ready, tflite_model.load_error)
        self.assertTrue(tflite_model.compatibility.get("compatible"))

        samples = sorted(SAMPLE_IMAGES_DIR.glob("*.png"))
        pred = tflite_model.predict(samples[0])
        self.assertEqual(len(pred["probabilities_pct"]), 5)
        self.assertEqual(len(pred["probabilities_raw"]), 5)
        self.assertIn(pred["predicted_class"], DR_CLASSES)
        self.assertLess(abs(sum(pred["probabilities_raw"]) - 1.0), 1e-3)

        # Verify integration through RetinaReachPredictor and Grad-CAM / Spatial Attribution
        predictor = RetinaReachPredictor("tflite_fp16")
        self.assertTrue(predictor.is_ready)
        pred2 = predictor.predict(samples[0])
        self.assertEqual(pred2["model_type"], "tflite_fp16")
        gcam = generate_gradcam(predictor.explain_target, samples[0], class_index=pred2["predicted_class"], mode="efficientnet")
        self.assertTrue(gcam["supported"])
        self.assertIsNotNone(gcam["overlay"])


if __name__ == "__main__":
    unittest.main()
