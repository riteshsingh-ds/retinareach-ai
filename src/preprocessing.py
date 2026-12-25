"""Image preprocessing utilities for RetinaReach (OpenCV & Pillow)."""
import cv2
import numpy as np
from PIL import Image, ImageOps
from src.config import IMAGE_SIZE


def load_image_rgb(source) -> np.ndarray:
    """Load an image from file path, bytes, PIL Image, or numpy array into RGB uint8."""
    if isinstance(source, np.ndarray):
        if source.ndim == 2:
            return cv2.cvtColor(source, cv2.COLOR_GRAY2RGB)
        if source.shape[2] == 4:
            return cv2.cvtColor(source, cv2.COLOR_RGBA2RGB)
        return source.astype(np.uint8)

    if isinstance(source, Image.Image):
        img = ImageOps.exif_transpose(source).convert("RGB")
        return np.array(img, dtype=np.uint8)

    if isinstance(source, (bytes, bytearray)):
        arr = np.frombuffer(source, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            raise ValueError("Unable to decode image bytes.")
        return cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)

    # File path or file-like object
    if hasattr(source, "read"):
        data = source.read()
        if hasattr(source, "seek"):
            source.seek(0)
        return load_image_rgb(data)

    img = Image.open(str(source))
    img = ImageOps.exif_transpose(img).convert("RGB")
    return np.array(img, dtype=np.uint8)


def crop_black_borders(rgb_img: np.ndarray, tol: int = 7) -> np.ndarray:
    """Crop dark circular-fundus padding borders while preserving retinal disc."""
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    mask = gray > tol
    if not np.any(mask):
        return rgb_img
    coords = np.argwhere(mask)
    y0, x0 = coords.min(axis=0)
    y1, x1 = coords.max(axis=0) + 1
    cropped = rgb_img[y0:y1, x0:x1]
    if cropped.shape[0] < 32 or cropped.shape[1] < 32:
        return rgb_img
    return cropped


def enhance_fundus_clahe(rgb_img: np.ndarray) -> np.ndarray:
    """Apply subtle CLAHE on the L-channel in LAB space to normalize illumination."""
    lab = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2LAB)
    l_ch, a_ch, b_ch = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_eq = clahe.apply(l_ch)
    merged = cv2.merge((l_eq, a_ch, b_ch))
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def preprocess_for_model(
    rgb_img: np.ndarray,
    target_size: tuple = IMAGE_SIZE,
    apply_clahe: bool = True,
    mode: str = "efficientnet",
) -> np.ndarray:
    """Preprocess an RGB fundus image for EfficientNetB0 or Baseline CNN inference.

    Returns a float32 tensor of shape (1, H, W, 3).
    """
    cropped = crop_black_borders(rgb_img)
    if apply_clahe:
        cropped = enhance_fundus_clahe(cropped)
    resized = cv2.resize(cropped, target_size, interpolation=cv2.INTER_AREA)
    arr = resized.astype(np.float32)
    if mode == "baseline":
        arr = arr / 255.0
    # EfficientNetB0 in tf.keras.applications includes its own Rescaling(1./255) layer
    return np.expand_dims(arr, axis=0)
