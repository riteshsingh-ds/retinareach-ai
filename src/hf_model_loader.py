"""Backward-compatible alias module redirecting to local FP16 TFLite inference.

Hugging Face runtime downloads and tokens have been removed in favor of the
validated local 8.37 MB FP16 TFLite model (`model/efficientnet_b0_dr_fp16.tflite`).
"""
from src.config import TFLITE_MODEL_PATH
from src.tflite_model_loader import TFLiteRetinaReachModel

HF_MODEL_PATH = TFLITE_MODEL_PATH


class HFRetinaReachModel(TFLiteRetinaReachModel):
    """Compatibility wrapper using the local FP16 TFLite model without network calls."""

    def __init__(self, model_path=TFLITE_MODEL_PATH, auto_download: bool = False):
        super().__init__(model_path=model_path)
