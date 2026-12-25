
"""Isolated Hugging Face model-loading and inference module for RetinaReach."""

import os
import time
import zipfile
import hashlib
import urllib.request
from pathlib import Path

import numpy as np
import tensorflow as tf
import keras

from src.config import DR_CLASSES, IMAGE_SIZE, MODEL_DIR
from src.preprocessing import load_image_rgb, preprocess_for_model


# ============================================================
# HUGGING FACE MODEL CONFIGURATION
# ============================================================

HF_MODEL_REPO = "techbrowser/retinareach-efficientnetb0"
HF_MODEL_FILENAME = "efficientnet_b0_dr.keras"

HF_MODEL_URL = (
    f"https://huggingface.co/{HF_MODEL_REPO}"
    f"/resolve/main/{HF_MODEL_FILENAME}"
)

HF_MODEL_DIR = MODEL_DIR / "hf"
HF_MODEL_PATH = HF_MODEL_DIR / HF_MODEL_FILENAME


# ============================================================
# MODEL DOWNLOAD AND VALIDATION
# ============================================================

def ensure_hf_model_downloaded(
    url: str = HF_MODEL_URL,
    dest_path: Path = HF_MODEL_PATH,
    force_download: bool = False,
) -> Path:
    """Download and validate the Hugging Face Keras model."""

    dest_path = Path(dest_path)
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    required_files = {
        "metadata.json",
        "config.json",
        "model.weights.h5",
    }

    # Reuse an existing valid model unless fresh download is requested.
    if dest_path.exists() and not force_download:
        try:
            with zipfile.ZipFile(dest_path, "r") as archive:
                names = set(archive.namelist())

                if (
                    archive.testzip() is None
                    and required_files.issubset(names)
                ):
                    return dest_path

        except (zipfile.BadZipFile, OSError):
            pass

    # Remove any previous incomplete download.
    tmp_path = dest_path.with_name(dest_path.name + ".download")

    if tmp_path.exists():
        tmp_path.unlink()

    request = urllib.request.Request(
        url,
        headers={"User-Agent": "RetinaReach/1.0"},
    )

    try:
        print("Downloading RetinaReach model from Hugging Face...")

        with urllib.request.urlopen(request, timeout=120) as response:

            expected_size = int(
                response.headers.get("Content-Length", 0)
            )

            with open(tmp_path, "wb") as file:

                while True:
                    chunk = response.read(1024 * 1024)

                    if not chunk:
                        break

                    file.write(chunk)

        actual_size = tmp_path.stat().st_size

        if actual_size < 1_000_000:
            raise IOError(
                f"Downloaded model is too small: {actual_size} bytes."
            )

        if expected_size and actual_size != expected_size:
            raise IOError(
                f"Incomplete download: {actual_size} of "
                f"{expected_size} bytes."
            )

        # Validate ZIP archive.
        with zipfile.ZipFile(tmp_path, "r") as archive:

            names = set(archive.namelist())
            bad_file = archive.testzip()

            if bad_file:
                raise IOError(
                    f"Corrupted model archive entry: {bad_file}"
                )

            missing = required_files - names

            if missing:
                raise IOError(
                    f"Missing model archive files: {missing}"
                )

        # Replace the old model only after successful validation.
        os.replace(tmp_path, dest_path)

        print("Model downloaded and validated successfully.")

        return dest_path

    except Exception:
        if tmp_path.exists():
            tmp_path.unlink()

        raise


# ============================================================
# HUGGING FACE MODEL CLASS
# ============================================================

class HFRetinaReachModel:
    """Standalone RetinaReach model loader and inference wrapper."""

    _fresh_download_done = False

    def __init__(
        self,
        model_path: Path = HF_MODEL_PATH,
        auto_download: bool = True,
    ):

        self.model_path = Path(model_path)
        self.auto_download = auto_download

        self.model = None
        self.load_error = None
        self.compatibility = {}

        self._load()

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    def _load(self):

        try:

            if not self.model_path.exists() and not self.auto_download:
                self.load_error = (
                    f"Hugging Face model not found at {self.model_path}."
                )
                return

            if self.auto_download:

                # Fresh download only once per Python process.
                force = not HFRetinaReachModel._fresh_download_done

                self.model_path = ensure_hf_model_downloaded(
                    HF_MODEL_URL,
                    self.model_path,
                    force_download=force,
                )

                HFRetinaReachModel._fresh_download_done = True

            if not self.model_path.exists():

                self.load_error = (
                    f"Model file not found: {self.model_path}"
                )
                return

            # Model diagnostics.
            file_size = self.model_path.stat().st_size

            file_hash = hashlib.sha256(
                self.model_path.read_bytes()
            ).hexdigest()

            print("\n========== RETINAREACH MODEL DIAGNOSTICS ==========")
            print("TensorFlow version:", tf.__version__)
            print("Keras version:", keras.__version__)
            print("Model path:", self.model_path)
            print("Model exists:", self.model_path.exists())
            print("Model size:", file_size)
            print("Model SHA256:", file_hash)
            print("===================================================\n")

            # Load without compiling training configuration.
            self.model = tf.keras.models.load_model(
                str(self.model_path),
                compile=False,
            )

            # Validate model architecture.
            self.compatibility = self.validate_compatibility()

            if not self.compatibility.get("compatible", False):

                self.load_error = self.compatibility.get(
                    "reason",
                    "Incompatible model architecture.",
                )

                self.model = None

                return

            print("RetinaReach Hugging Face model loaded successfully.")

        except Exception as exc:

            self.load_error = (
                f"Failed to load Hugging Face model: {exc}"
            )

            self.model = None

            print(self.load_error)

    # --------------------------------------------------------
    # MODEL STATUS
    # --------------------------------------------------------

    @property
    def is_ready(self) -> bool:

        return self.model is not None

    # --------------------------------------------------------
    # MODEL COMPATIBILITY
    # --------------------------------------------------------

    def validate_compatibility(self) -> dict:
        """Verify 224x224 RGB input and 5-class output."""

        if self.model is None:

            return {
                "compatible": False,
                "reason": "Model not loaded.",
            }

        in_shape = tuple(self.model.input_shape)
        out_shape = tuple(self.model.output_shape)

        expected_in = (
            None,
            IMAGE_SIZE[0],
            IMAGE_SIZE[1],
            3,
        )

        expected_out = (None, 5)

        compatible = (
            in_shape == expected_in
            and out_shape == expected_out
        )

        return {
            "compatible": compatible,
            "model_name": self.model.name,
            "input_shape": in_shape,
            "output_shape": out_shape,
            "preprocessing": (
                "RGB [0, 255] float32 "
                "(internal EfficientNet Rescaling/Normalization)"
            ),
            "reason": (
                "OK"
                if compatible
                else (
                    f"Expected input {expected_in} and output "
                    f"{expected_out}, got {in_shape} and {out_shape}."
                )
            ),
        }

    # --------------------------------------------------------
    # IMAGE PREDICTION
    # --------------------------------------------------------

    def predict(self, source) -> dict:
        """Run 5-class DR inference on one retinal image."""

        if not self.is_ready:

            raise RuntimeError(
                self.load_error or "Hugging Face model is not loaded."
            )

        rgb = load_image_rgb(source)

        tensor = preprocess_for_model(
            rgb,
            mode="efficientnet",
        )

        start_time = time.perf_counter()

        probs = self.model.predict(
            tensor,
            verbose=0,
        )[0]

        inference_ms = round(
            (time.perf_counter() - start_time) * 1000.0,
            2,
        )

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

            "probabilities_pct": {
                DR_CLASSES[i]["name"]: round(
                    float(probs[i]) * 100.0,
                    2,
                )
                for i in range(5)
            },

            "probabilities_raw": [
                float(p) for p in probs
            ],

            "severity_badge": cls_info["badge"],
            "color": cls_info["color"],
            "referral_guidance": cls_info["referral"],
            "referral_guidance_hi": cls_info["referral_hi"],

            "inference_time_ms": inference_ms,
            "model_type": "hf_efficientnet",
            "model_version": "hf-1.0.0",
            "model_source": f"huggingface:{HF_MODEL_REPO}",
        }
