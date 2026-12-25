"""Independent inference pipeline for RetinaReach (never trains on Streamlit startup)."""
import json
import time
import numpy as np
import tensorflow as tf

from src.config import (
    BASELINE_MODEL_PATH,
    COMPARISON_METRICS_PATH,
    DR_CLASSES,
    EFFICIENTNET_MODEL_PATH,
    EVALUATION_METRICS_PATH,
    MODEL_CONFIG_PATH,
    TFLITE_MODEL_PATH,
)
from src.preprocessing import load_image_rgb, preprocess_for_model
from src.tflite_model_loader import TFLiteRetinaReachModel


def load_model_metadata() -> dict:
    """Load saved model configuration and evaluation metrics if present."""
    config = json.loads(MODEL_CONFIG_PATH.read_text()) if MODEL_CONFIG_PATH.exists() else {}
    eval_metrics = json.loads(EVALUATION_METRICS_PATH.read_text()) if EVALUATION_METRICS_PATH.exists() else {}
    comp_metrics = json.loads(COMPARISON_METRICS_PATH.read_text()) if COMPARISON_METRICS_PATH.exists() else {}
    return {
        "config": config,
        "evaluation": eval_metrics,
        "comparison": comp_metrics,
        "tflite_available": TFLITE_MODEL_PATH.exists(),
        "efficientnet_available": EFFICIENTNET_MODEL_PATH.exists(),
        "baseline_available": BASELINE_MODEL_PATH.exists(),
    }


class RetinaReachPredictor:
    """Loads local optimized TFLite or Keras model artifacts and runs inference on retinal images."""

    def __init__(self, model_type: str = "tflite_fp16"):
        self.model_type = model_type
        self.tflite_wrapper = None
        if model_type in ("tflite_fp16", "hf_efficientnet"):
            self.model_path = TFLITE_MODEL_PATH
        elif model_type == "efficientnet":
            self.model_path = EFFICIENTNET_MODEL_PATH if EFFICIENTNET_MODEL_PATH.exists() else TFLITE_MODEL_PATH
        else:
            self.model_path = BASELINE_MODEL_PATH
        self.model = None
        self.load_error = None
        self.metadata = load_model_metadata()
        self._load()

    def _load(self):
        if self.model_path == TFLITE_MODEL_PATH or self.model_type in ("tflite_fp16", "hf_efficientnet"):
            self.tflite_wrapper = TFLiteRetinaReachModel(model_path=TFLITE_MODEL_PATH)
            self.load_error = self.tflite_wrapper.load_error
            return

        if not self.model_path.exists():
            self.load_error = (
                f"Trained model artifact not found at '{self.model_path.name}'. "
                "Ensure `model/efficientnet_b0_dr_fp16.tflite` or `model/baseline_cnn_dr.keras` is present."
            )
            return
        try:
            self.model = tf.keras.models.load_model(str(self.model_path), compile=False)
        except Exception as exc:
            self.load_error = f"Failed to load model artifact: {exc}"

    @property
    def is_ready(self) -> bool:
        if self.tflite_wrapper is not None:
            return self.tflite_wrapper.is_ready
        return self.model is not None

    @property
    def explain_target(self):
        """Return the active Keras Model or TFLiteRetinaReachModel for Grad-CAM / Spatial Attribution."""
        return self.tflite_wrapper if self.tflite_wrapper is not None else self.model

    def predict(self, source) -> dict:
        """Run inference on a single retinal image (path, bytes, PIL, or ndarray)."""
        if self.tflite_wrapper is not None:
            return self.tflite_wrapper.predict(source)
        if not self.is_ready:
            raise RuntimeError(self.load_error or "Model is not loaded.")

        rgb = load_image_rgb(source)
        tensor = preprocess_for_model(rgb, mode=self.model_type)

        t0 = time.perf_counter()
        probs = self.model.predict(tensor, verbose=0)[0]
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probs = np.asarray(probs, dtype=np.float64)
        probs = np.clip(probs, 0.0, 1.0)
        total = float(np.sum(probs))
        if total > 0:
            probs = probs / total

        pred_idx = int(np.argmax(probs))
        cls_info = DR_CLASSES[pred_idx]
        confidence = float(probs[pred_idx])

        prob_dist = {
            DR_CLASSES[i]["name"]: round(float(probs[i]) * 100.0, 2)
            for i in range(5)
        }

        return {
            "predicted_class": pred_idx,
            "predicted_label": cls_info["name"],
            "short_label": cls_info["short"],
            "confidence_pct": round(confidence * 100.0, 2),
            "probabilities_pct": prob_dist,
            "probabilities_raw": [float(p) for p in probs],
            "severity_badge": cls_info["badge"],
            "color": cls_info["color"],
            "referral_guidance": cls_info["referral"],
            "referral_guidance_hi": cls_info["referral_hi"],
            "inference_time_ms": infer_ms,
            "model_type": self.model_type,
            "model_version": self.metadata.get("config", {}).get("model_version", "1.0.0"),
        }
