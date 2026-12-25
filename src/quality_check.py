"""Advanced retinal image quality & safety validation for RetinaReach."""
import hashlib
import cv2
import numpy as np
from src.config import ALLOWED_EXTENSIONS, MAX_UPLOAD_MB
from src.preprocessing import load_image_rgb


STATE_SUITABLE = "Suitable for model processing"
STATE_RETAKE = "Retake recommended"
STATE_MANUAL = "Manual professional assessment required"

INSUFFICIENT_MSG = (
    "Image quality insufficient. Please capture another retinal image or request manual examination."
)


def compute_image_hash(raw_bytes: bytes) -> str:
    """Compute SHA-256 hash for duplicate image detection."""
    return hashlib.sha256(raw_bytes).hexdigest()


def validate_uploaded_file(filename: str, size_bytes: int) -> tuple[bool, str]:
    """Validate file extension and maximum upload size."""
    ext = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    if ext not in ALLOWED_EXTENSIONS:
        return False, f"Unsupported image format '.{ext}'. Allowed: {', '.join(sorted(ALLOWED_EXTENSIONS))}."
    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    if size_bytes <= 0:
        return False, "Uploaded file is empty."
    if size_bytes > max_bytes:
        return False, f"File exceeds {MAX_UPLOAD_MB} MB limit."
    return True, "OK"


def assess_retinal_quality(
    source,
    known_hashes: set[str] | None = None,
    raw_bytes: bytes | None = None,
) -> dict:
    """Run multi-factor quality & retinal-FOV checks on an image.

    Returns a structured dict with:
      - passed: bool
      - acquisition_state: one of STATE_SUITABLE, STATE_RETAKE, STATE_MANUAL
      - message: user-facing status message
      - is_duplicate: bool
      - image_hash: str | None
      - metrics: dict (resolution, blur_laplacian, brightness, contrast, retinal_fov_score)
      - issues: list[str]
    """
    img_hash = compute_image_hash(raw_bytes) if raw_bytes else None
    is_duplicate = bool(img_hash and known_hashes and img_hash in known_hashes)

    try:
        rgb = load_image_rgb(source)
    except Exception as exc:
        return {
            "passed": False,
            "acquisition_state": STATE_MANUAL,
            "message": INSUFFICIENT_MSG,
            "is_duplicate": is_duplicate,
            "image_hash": img_hash,
            "metrics": {},
            "issues": [f"Corrupted or unreadable image: {exc}"],
        }

    if rgb is None or rgb.ndim != 3 or rgb.shape[0] < 64 or rgb.shape[1] < 64:
        return {
            "passed": False,
            "acquisition_state": STATE_MANUAL,
            "message": INSUFFICIENT_MSG,
            "is_duplicate": is_duplicate,
            "image_hash": img_hash,
            "metrics": {"resolution": list(rgb.shape[:2]) if rgb is not None else []},
            "issues": ["Invalid or severely undersized image."],
        }

    h, w = rgb.shape[:2]
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)

    # 1. Resolution check
    issues = []
    severe = False
    if h < 128 or w < 128:
        issues.append(f"Resolution too low ({w}x{h}); minimum 128x128 required.")
        severe = True

    # 2. Blur check (Laplacian variance on central region)
    cy0, cy1 = int(h * 0.15), int(h * 0.85)
    cx0, cx1 = int(w * 0.15), int(w * 0.85)
    center_gray = gray[cy0:cy1, cx0:cx1]
    blur_var = float(cv2.Laplacian(center_gray, cv2.CV_64F).var())
    if blur_var < 12.0:
        issues.append(f"Severe blur detected (sharpness score {blur_var:.1f} < 12.0).")
        severe = True
    elif blur_var < 22.0:
        issues.append(f"Mild blur detected (sharpness score {blur_var:.1f}).")

    # 3. Brightness & Contrast on non-black retinal pixels
    fg_mask = gray > 12
    fg_ratio = float(np.mean(fg_mask))
    if fg_ratio < 0.10:
        issues.append("Image is predominantly dark/empty.")
        severe = True
        brightness = float(np.mean(gray))
        contrast = float(np.std(gray))
    else:
        fg_vals = gray[fg_mask]
        brightness = float(np.mean(fg_vals))
        contrast = float(np.std(fg_vals))

    if brightness < 28.0:
        issues.append(f"Underexposed / too dark (mean brightness {brightness:.1f}).")
        severe = True
    elif brightness > 235.0:
        issues.append(f"Overexposed / washed out (mean brightness {brightness:.1f}).")
        severe = True

    if contrast < 12.0:
        issues.append(f"Insufficient contrast (std {contrast:.1f}).")
        severe = True

    # 4. Retinal Field-of-View heuristic:
    # Fundus images typically exhibit warm R > B dominance in the foreground and/or dark corner borders
    center_rgb = rgb[cy0:cy1, cx0:cx1]
    r_mean = float(np.mean(center_rgb[:, :, 0]))
    g_mean = float(np.mean(center_rgb[:, :, 1]))
    b_mean = float(np.mean(center_rgb[:, :, 2]))
    corners = np.concatenate([
        gray[: max(4, h // 12), : max(4, w // 12)].ravel(),
        gray[: max(4, h // 12), -max(4, w // 12) :].ravel(),
        gray[-max(4, h // 12) :, : max(4, w // 12)].ravel(),
        gray[-max(4, h // 12) :, -max(4, w // 12) :].ravel(),
    ])
    corner_darkness = float(np.mean(corners < 35))
    warm_retinal_tone = (r_mean > b_mean + 8.0) and (r_mean > 30.0)
    fov_score = round(0.5 * float(warm_retinal_tone) + 0.5 * corner_darkness, 2)

    if corner_darkness < 0.35 or not warm_retinal_tone:
        issues.append(
            "Image does not match retinal fundus field-of-view (circular dark border and retinal tone required). "
            "Standard webcam portraits or unframed photos cannot be used for retinal screening."
        )
        severe = True

    if is_duplicate:
        issues.append("Duplicate image detected in current screening records.")

    if severe:
        state = STATE_MANUAL if (brightness < 20 or blur_var < 8 or not warm_retinal_tone) else STATE_RETAKE
        return {
            "passed": False,
            "acquisition_state": state,
            "message": INSUFFICIENT_MSG,
            "is_duplicate": is_duplicate,
            "image_hash": img_hash,
            "metrics": {
                "resolution": f"{w}x{h}",
                "blur_laplacian": round(blur_var, 2),
                "brightness": round(brightness, 2),
                "contrast": round(contrast, 2),
                "foreground_ratio": round(fg_ratio, 3),
                "retinal_fov_score": fov_score,
            },
            "issues": issues,
        }

    if issues:
        # Non-severe warnings (e.g. mild blur or duplicate)
        state = STATE_RETAKE if any("Mild blur" in i for i in issues) else STATE_SUITABLE
        return {
            "passed": state == STATE_SUITABLE,
            "acquisition_state": state,
            "message": INSUFFICIENT_MSG if state != STATE_SUITABLE else "Image quality suitable for model processing.",
            "is_duplicate": is_duplicate,
            "image_hash": img_hash,
            "metrics": {
                "resolution": f"{w}x{h}",
                "blur_laplacian": round(blur_var, 2),
                "brightness": round(brightness, 2),
                "contrast": round(contrast, 2),
                "foreground_ratio": round(fg_ratio, 3),
                "retinal_fov_score": fov_score,
            },
            "issues": issues,
        }

    return {
        "passed": True,
        "acquisition_state": STATE_SUITABLE,
        "message": "Image quality suitable for model processing.",
        "is_duplicate": is_duplicate,
        "image_hash": img_hash,
        "metrics": {
            "resolution": f"{w}x{h}",
            "blur_laplacian": round(blur_var, 2),
            "brightness": round(brightness, 2),
            "contrast": round(contrast, 2),
            "foreground_ratio": round(fg_ratio, 3),
            "retinal_fov_score": fov_score,
        },
        "issues": [],
    }
