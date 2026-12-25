"""Local FP16 TFLite model loader and inference module for RetinaReach.

Loads the validated 8.37 MB FP16 quantized TFLite model (`efficientnet_b0_dr_fp16.tflite`)
directly from the local `model/` directory without any Hugging Face downloads or tokens.
"""
import time
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import DR_CLASSES, IMAGE_SIZE, TFLITE_MODEL_PATH
from src.preprocessing import load_image_rgb, preprocess_for_model


class TFLiteRetinaReachModel:
    """Standalone loader and inference wrapper for the local FP16 TFLite EfficientNetB0 model."""

    def __init__(self, model_path: Path = TFLITE_MODEL_PATH):
        self.model_path = Path(model_path)
        self.interpreter = None
        self.input_details = None
        self.output_details = None
        self.load_error = None
        self.compatibility = {}
        self._load()

    def _load(self):
        if not self.model_path.exists():
            self.load_error = (
                f"Optimized TFLite model not found at '{self.model_path}'. "
                "Ensure `model/efficientnet_b0_dr_fp16.tflite` is present in the repository."
            )
            return
        try:
            self.interpreter = tf.lite.Interpreter(model_path=str(self.model_path))
            self.interpreter.allocate_tensors()
            self.input_details = self.interpreter.get_input_details()[0]
            self.output_details = self.interpreter.get_output_details()[0]
            self.compatibility = self.validate_compatibility()
            if not self.compatibility.get("compatible", False):
                self.load_error = self.compatibility.get("reason", "Incompatible TFLite model.")
                self.interpreter = None
        except Exception as exc:
            self.load_error = f"Failed to load FP16 TFLite model: {exc}"
            self.interpreter = None

    @property
    def is_ready(self) -> bool:
        return self.interpreter is not None

    def validate_compatibility(self) -> dict:
        if self.interpreter is None:
            return {"compatible": False, "reason": "TFLite interpreter not initialized."}
        in_shape = tuple(int(x) for x in self.input_details["shape"])
        out_shape = tuple(int(x) for x in self.output_details["shape"])
        expected_in = (1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
        expected_out = (1, 5)
        ok = (in_shape == expected_in) and (out_shape == expected_out)
        return {
            "compatible": ok,
            "format": "TFLite FP16",
            "input_shape": in_shape,
            "output_shape": out_shape,
            "input_dtype": str(self.input_details["dtype"].__name__),
            "output_dtype": str(self.output_details["dtype"].__name__),
            "reason": "OK" if ok else f"Expected {expected_in}/{expected_out}, got {in_shape}/{out_shape}.",
        }

    def predict_tensor(self, tensor: np.ndarray) -> np.ndarray:
        """Run TFLite inference on an already-preprocessed (1, 224, 224, 3) float32 tensor."""
        if not self.is_ready:
            raise RuntimeError(self.load_error or "TFLite model is not loaded.")
        x = np.asarray(tensor, dtype=np.float32)
        self.interpreter.set_tensor(self.input_details["index"], x)
        self.interpreter.invoke()
        return self.interpreter.get_tensor(self.output_details["index"])[0]

    def predict(self, source) -> dict:
        """Run 5-class DR inference on a single retinal image."""
        if not self.is_ready:
            raise RuntimeError(self.load_error or "TFLite model is not loaded.")

        rgb = load_image_rgb(source)
        tensor = preprocess_for_model(rgb, mode="efficientnet")

        t0 = time.perf_counter()
        probs = self.predict_tensor(tensor)
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 2)

        probs = np.asarray(probs, dtype=np.float64)
        probs = np.clip(probs, 0.0, 1.0)
        total = float(np.sum(probs))
        if total > 0:
            probs = probs / total

        pred_idx = int(np.argmax(probs))
        cls_info = DR_CLASSES[pred_idx]
        confidence = float(probs[pred_idx])

        return {
            "predicted_class": pred_idx,
            "predicted_label": cls_info["name"],
            "short_label": cls_info["short"],
            "confidence_pct": round(confidence * 100.0, 2),
            "probabilities_pct": {DR_CLASSES[i]["name"]: round(float(probs[i]) * 100.0, 2) for i in range(5)},
            "probabilities_raw": [float(p) for p in probs],
            "severity_badge": cls_info["badge"],
            "color": cls_info["color"],
            "referral_guidance": cls_info["referral"],
            "referral_guidance_hi": cls_info["referral_hi"],
            "inference_time_ms": infer_ms,
            "model_type": "tflite_fp16",
            "model_version": "1.0.0-fp16",
            "model_source": "local:model/efficientnet_b0_dr_fp16.tflite",
        }
