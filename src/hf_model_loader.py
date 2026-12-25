"""Isolated Hugging Face model-loading and inference module for RetinaReach.

Integrates:
  https://huggingface.co/techbrowser/retinareach-efficientnetb0/resolve/main/efficientnet_b0_dr.keras
as a standalone, reusable component without altering existing training code,
local model files, database schemas, or page layouts.
"""
import os
import time
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf

from src.config import DR_CLASSES, IMAGE_SIZE, MODEL_DIR
from src.preprocessing import load_image_rgb, preprocess_for_model

HF_MODEL_REPO = "techbrowser/retinareach-efficientnetb0"
HF_MODEL_FILENAME = "efficientnet_b0_dr.keras"
HF_MODEL_URL = f"https://huggingface.co/{HF_MODEL_REPO}/resolve/main/{HF_MODEL_FILENAME}"
HF_MODEL_DIR = MODEL_DIR / "hf"
HF_MODEL_PATH = HF_MODEL_DIR / HF_MODEL_FILENAME


def ensure_hf_model_downloaded(
    url: str = HF_MODEL_URL,
    dest_path: Path = HF_MODEL_PATH,
    max_attempts: int = 10,
) -> Path:
    """Download the Hugging Face .keras model with HTTP Range-resume if not already cached."""
    dest_path = Path(dest_path)
    if dest_path.exists() and dest_path.stat().st_size > 1_000_000:
        return dest_path

    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = dest_path.with_suffix(".keras.part")

    req = urllib.request.Request(url, method="HEAD")
    with urllib.request.urlopen(req, timeout=30) as resp:
        total = int(resp.headers.get("Content-Length", 0))

    downloaded = tmp_path.stat().st_size if tmp_path.exists() else 0
    for attempt in range(max_attempts):
        if total and downloaded >= total:
            break
        headers = {"Range": f"bytes={downloaded}-"} if downloaded > 0 else {}
        r2 = urllib.request.Request(url, headers=headers)
        try:
            with urllib.request.urlopen(r2, timeout=30) as resp, open(tmp_path, "ab" if downloaded > 0 else "wb") as f:
                while True:
                    chunk = resp.read(262144)
                    if not chunk:
                        break
                    f.write(chunk)
                    downloaded += len(chunk)
        except Exception:
            if attempt == max_attempts - 1:
                raise
            time.sleep(1.5)

    if total and tmp_path.stat().st_size != total:
        raise IOError(f"Incomplete download: got {tmp_path.stat().st_size} of {total} bytes.")

    os.replace(tmp_path, dest_path)
    return dest_path


class HFRetinaReachModel:
    """Standalone loader and inference wrapper for the Hugging Face EfficientNetB0 DR model."""

    def __init__(self, model_path: Path = HF_MODEL_PATH, auto_download: bool = True):
        self.model_path = Path(model_path)
        self.auto_download = auto_download
        self.model = None
        self.load_error = None
        self.compatibility = {}
        self._load()

    def _load(self):
        try:
            if not self.model_path.exists() and self.auto_download:
                ensure_hf_model_downloaded(HF_MODEL_URL, self.model_path)
            if not self.model_path.exists():
                self.load_error = f"Hugging Face model not found at {self.model_path}."
                return
            self.model = tf.keras.models.load_model(str(self.model_path), compile=False)
            self.compatibility = self.validate_compatibility()
            if not self.compatibility.get("compatible", False):
                self.load_error = self.compatibility.get("reason", "Incompatible model architecture.")
                self.model = None
        except Exception as exc:
            self.load_error = f"Failed to load Hugging Face model: {exc}"
            self.model = None

    @property
    def is_ready(self) -> bool:
        return self.model is not None

    def validate_compatibility(self) -> dict:
        """Verify input/output shapes match RetinaReach's 224x224 RGB 5-class pipeline."""
        if self.model is None:
            return {"compatible": False, "reason": "Model not loaded."}
        in_shape = tuple(self.model.input_shape)
        out_shape = tuple(self.model.output_shape)
        expected_in = (None, IMAGE_SIZE[0], IMAGE_SIZE[1], 3)
        expected_out = (None, 5)
        ok = (in_shape == expected_in) and (out_shape == expected_out)
        return {
            "compatible": ok,
            "model_name": self.model.name,
            "input_shape": in_shape,
            "output_shape": out_shape,
            "preprocessing": "RGB [0, 255] float32 (internal EfficientNet Rescaling/Normalization)",
            "reason": "OK" if ok else f"Expected input {expected_in}/output {expected_out}, got {in_shape}/{out_shape}.",
        }

    def predict(self, source) -> dict:
        """Run 5-class DR inference on a single retinal image."""
        if not self.is_ready:
            raise RuntimeError(self.load_error or "Hugging Face model is not loaded.")

        rgb = load_image_rgb(source)
        tensor = preprocess_for_model(rgb, mode="efficientnet")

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
            "model_type": "hf_efficientnet",
            "model_version": "hf-1.0.0",
            "model_source": f"huggingface:{HF_MODEL_REPO}",
        }
